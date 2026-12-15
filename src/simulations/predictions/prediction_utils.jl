export run!, generate_ground_truth, generate_ground_truth_prediction, apply_MB_mask!

"""
    run!(simulation::Prediction)

In-place run of the model.
"""
function run!(simulation::Prediction)
    @info "Running forward in-place PDE ice flow model"
    results_list = @showprogress pmap(
        (glacier_idx) -> batch_iceflow_PDE!(glacier_idx, simulation),
        1:length(simulation.glaciers))

    Sleipnir.save_results_file!(results_list, simulation)

    @everywhere GC.gc() # run garbage collector
end

"""
    batch_iceflow_PDE!(glacier_idx::I, simulation::Prediction) where {I <: Integer}

Solve the Shallow Ice Approximation iceflow PDE in-place for a given set of laws prescribed in the simulation object.
It creates the iceflow problem, the necessary callbacks and solve the PDE.

# Arguments:

  - `glacier_idx::I`: Integer ID of the glacier.
  - `simulation::Prediction`: Simulation object that contains all the necessary information to solve the iceflow.

# Returns

  - A `Results` instance that stores the iceflow solution.
"""
function batch_iceflow_PDE!(glacier_idx::I, simulation::Prediction) where {I <: Integer}
    model = simulation.model
    params = simulation.parameters
    glacier = simulation.glaciers[glacier_idx]
    step = params.solver.step

    glacier_id = isnothing(glacier.rgi_id) ? "unnamed" : glacier.rgi_id
    println("Processing glacier $(glacier_id) for PDE forward simulation")

    # Initialize iceflow and mb cache
    simulation.cache = init_cache(model, simulation, glacier_idx, nothing)

    # Define tstops
    tspan = glacier_tspan(simulation, glacier_idx)
    tstops = define_callback_steps(tspan, step)
    tstops = sort(unique(vcat(tstops, params.solver.tstops))) # Merge time steps controlled by `step` with the user provided time steps
    # The user time steps outside the window of the glacier are never reached by the solver
    tstops = filter(t -> tspan[1] <= t <= tspan[2], tstops)

    # Create iceflow law callback
    cb_iceflow = build_callback(
        model.iceflow,
        simulation.cache.iceflow,
        glacier_idx,
        tspan
    )

    # Mass balance is a source term of the ice flow RHS, so there is no callback for it
    cb = CallbackSet(cb_iceflow)

    # Run iceflow PDE for this glacier
    du = params.simulation.use_iceflow ? SIA2D_PDE! : noSIA2D!
    results = simulate_iceflow_PDE!(simulation, cb, du, tstops)

    return results
end

"""
    simulate_iceflow_PDE!(
        simulation::SIM,
        cb::SciMLBase.DECallback,
        du,
        tstops::Vector{F},
    ) where {SIM <: Simulation, F <: AbstractFloat}

Make forward simulation of the iceflow PDE determined in `du` in-place and create the results.

Results are sampled on `tstops`. When mass balance runs in the right hand side, the solver
is also forced to stop on the mass balance window edges — discontinuities of the right hand
side, not result time steps.
"""
function simulate_iceflow_PDE!(
        simulation::SIM,
        cb::SciMLBase.DECallback,
        du,
        tstops::Vector{F}
) where {SIM <: Simulation, F <: AbstractFloat}
    cache = simulation.cache
    params = simulation.parameters
    tspan = glacier_tspan(simulation, cache.iceflow.glacier_idx)

    solver_tstops, saveat = MB_solver_stops(simulation, tstops)
    # `dt` is passed only when stepping is fixed. In adaptive mode the solver picks its own
    # initial step, and supplying one overrides that choice; supplying zero aborts the solve
    # outright.
    step_kw = params.solver.adaptive ? NamedTuple() : (; dt = params.solver.dt)

    # Define problem to be solved
    iceflow_prob = ODEProblem{true, SciMLBase.FullSpecialize}(
        du, cache.iceflow.H, tspan, simulation; tstops = solver_tstops)

    iceflow_sol = solve(iceflow_prob,
        params.solver.supply_eigen_est ?
        with_eigen_est(params.solver.solver, simulation) : params.solver.solver;
        callback = cb,
        reltol = params.solver.reltol,
        abstol = params.solver.scale_abstol ?
                 effective_abstol(params.solver.abstol, tspan) :
                 params.solver.abstol,
        adaptive = params.solver.adaptive,
        saveat = saveat,
        save_everystep = params.solver.save_everystep,
        progress = params.solver.progress,
        progress_steps = params.solver.progress_steps,
        maxiters = params.solver.maxiters,
        step_kw...)
    @assert iceflow_sol.retcode==ReturnCode.Success "There was an error in the iceflow solver. Returned code is \"$(iceflow_sol.retcode)\""

    # @show iceflow_sol.destats
    # Compute average ice surface velocities for the simulated period
    cache.iceflow.H .= iceflow_sol.u[end]
    map!(x -> ifelse(x>0.0, x, 0.0), cache.iceflow.H, cache.iceflow.H)

    # Average surface velocity
    avg_surface_V!(simulation, iceflow_sol.t[end], nothing)

    glacier_idx = cache.iceflow.glacier_idx
    glacier::Sleipnir.Glacier2D = simulation.glaciers[glacier_idx]

    # Surface topography
    @. cache.iceflow.S = glacier.B + cache.iceflow.H

    MB, t_MB = MB_diagnostics(simulation, iceflow_sol)

    # Update simulation results
    results = Sleipnir.create_results(
        simulation,
        glacier_idx,
        iceflow_sol,
        tstops;
        processVelocity = V_from_H,
        MB = MB,
        t_MB = t_MB
    )

    return results
end

"""
    spectral_radius(simulation)

Estimate of the spectral radius of the ice flow right hand side, in yr⁻¹. It is not a
guaranteed upper bound, see the warning in [`with_eigen_est`](@ref).

Two terms contribute: the flux divergence, a diffusion estimated as `4 D (1/Δx² + 1/Δy²)`
with the largest `D`, and the mass balance source's diagonal Jacobian `∂ṁ/∂H`.

The mass balance term isn't a correction — where ice is thin the ramp makes `∂ṁ/∂H` large,
and where `A` is small `D` is negligible, so mass balance can be the only term. Dropping it
underestimates the spectral radius and the stabilised solver picks too few stages.

The mass balance term is a bound from the lookup table, not the exact maximum at the current
state: this runs inside the solver, where the adjoint hands back an augmented `[H; θ]`
vector that a state-dependent version couldn't read anyway.
"""
function spectral_radius(simulation)
    cache = simulation.cache
    glacier = simulation.glaciers[cache.iceflow.glacier_idx]
    λ = 4 * maximum(cache.iceflow.D) * (1 / glacier.Δx^2 + 1 / glacier.Δy^2)
    mb_cache = cache.mass_balance
    return mb_cache_active(mb_cache) ? λ + mb_cache.∂ṁ_max : λ
end

"""
    with_eigen_est(alg, simulation)

Give `ROCK2` and `ROCK4` our own estimate of the spectral radius, computed with
[`spectral_radius`](@ref), instead of letting them compute it. Other solvers are returned
unchanged. It is only used when `supply_eigen_est = true` in [`SolverParameters`](@ref).

By default, ROCK estimates the spectral radius with a power iteration. The result of this
iteration changes slightly between two close parameter values, and so can the number of
stages used by the solver. This doesn't matter for a forward run, but it adds noise to the
loss, which breaks finite difference gradient checks. Our estimate doesn't have this problem.

This is not a speed-up. On RGI60-11.03638 over 2010–2015, the solver needed 1130 RHS
evaluations with our estimate and 1157 without it. Multiplying our estimate by 2 or 5 to be
on the safe side costs 25% and 83% more evaluations.

!!! warning

    [`spectral_radius`](@ref) is not a guaranteed upper bound. It uses the `D` from the last
    RHS evaluation, but `D` also depends on `∇S`, so along the flow the true value can be up
    to about `n` times larger. If the estimate is too low, the solver uses too few stages and
    can become unstable. With `adaptive = true` such a step is usually rejected, but with
    `adaptive = false` nothing catches it.
"""
function with_eigen_est(alg::ROCK2, simulation)
    return ROCK2(min_stages = alg.min_stages, max_stages = alg.max_stages,
        eigen_est = (integrator) -> integrator.eigen_est = spectral_radius(simulation))
end
function with_eigen_est(alg::ROCK4, simulation)
    return ROCK4(min_stages = alg.min_stages, max_stages = alg.max_stages,
        eigen_est = (integrator) -> integrator.eigen_est = spectral_radius(simulation))
end
with_eigen_est(alg, simulation) = alg

"""
    ABSTOL_REFERENCE_YEARS

Length of the run, in years, for which `abstol` is given. See [`effective_abstol`](@ref).
"""
const ABSTOL_REFERENCE_YEARS = 5.0

"""
    effective_abstol(abstol, tspan; verbose = true)

Tighten `abstol` for long runs. `abstol` is given for a run of
`ABSTOL_REFERENCE_YEARS` (5 years), and it is divided by how many times longer the run is: a
30 year run uses `abstol / 6`. Shorter runs keep `abstol` as it is. We tried loosening it
for them too, but that made short inversions and gradient checks noticeably less accurate.

We do this because the solver error grows with the length of the run. On RGI60-11.03638,
with `abstol = 1e-3`, the RMS error in `H` was 0.016, 0.129 and 0.223 m after 5, 15 and 30
years, compared to a converged reference (`RDPK3Sp35`, `abstol = 1e-10`, fixed
`dt = 1/2400`). Between 5 and 30 years this is roughly `t^1.4`. Tightening `abstol` helps
less than one would expect, since the error only went down as `abstol^0.4`. This is
probably because the mass balance is not smooth in `H` (linear interpolation in the
elevation lookup table and accumulation ramp). With this rescaling, the error grows roughly
linearly with the length of the run. Keeping it constant would need a tolerance hundreds of
times smaller for 30 years, which would be too expensive.

These numbers come from a single glacier. If you need a given accuracy, set `abstol`
yourself and `scale_abstol = false` in [`SolverParameters`](@ref).

The adjustment is logged, use `verbose = false` to silence it.
"""
function effective_abstol(abstol::F, tspan; verbose::Bool = true) where {F}
    years = tspan[2] - tspan[1]
    # Only tighten: loosening short runs hurt short inversions and gradient checks
    scaled = abstol * F(ABSTOL_REFERENCE_YEARS / max(years, ABSTOL_REFERENCE_YEARS))
    verbose && scaled != abstol &&
        @info "Tightening abstol for a $(round(years; digits = 1)) year run" abstol scaled
    return scaled
end

"""
    MB_solver_stops(simulation, tstops::Vector{F}) where {F <: AbstractFloat}

Times the solver must stop at, and times it must save at, for a given result grid `tstops`.

No callback saves the solution on the result grid, so saving has to be asked for explicitly:
`create_results` reads the result grid out of the solution and fails on states that are
missing. This applies to every run, with or without mass balance.

With mass balance in the right hand side, the solver must also stop at every window edge
(`ṁ` is piecewise constant in time, so the right hand side jumps there), and those edge
states are saved for [`MB_diagnostics`](@ref) to read.
"""
function MB_solver_stops(simulation, tstops::Vector{F}) where {F <: AbstractFloat}
    mb_cache_active(simulation.cache.mass_balance) || return tstops, tstops
    params = simulation.parameters
    tspan = glacier_tspan(simulation, simulation.cache.iceflow.glacier_idx)
    edges = define_callback_steps(tspan, params.simulation.step_MB)
    solver_tstops = sort(unique(vcat(tstops, edges)))
    return solver_tstops, solver_tstops
end

"""
    MB_diagnostics(simulation, iceflow_sol)

Mass balance accumulated over each mass balance window, and the times it's reported at.

Populates the `MB` and `t_MB` fields of `Results`. With mass balance in the ice flow right
hand side, no snapshot is recorded during the solve, so it's rebuilt from the states saved on
window edges with a midpoint rule,

```math
MB_k ≈ ṁ\\left(\\frac{H_{k-1} + H_k}{2}, \\frac{t_{k-1} + t_k}{2}\\right) (t_k - t_{k-1})
```

on the window grid, not the result grid — `MB` and `t_MB` don't depend on `step`. Without mass
balance in the right hand side (`use_MB = false`) nothing is recorded, so both are empty.
If the time window of the glacier is not a whole number of steps, the last entry covers only
the part of the last window up to the end of the time window, and `t_MB[end]` is this end.
"""
function MB_diagnostics(simulation, iceflow_sol)
    cache = simulation.cache
    mb_cache = cache.mass_balance
    mb_cache_active(mb_cache) || return cache.iceflow.MB_history, cache.iceflow.MB_times

    glacier_idx = cache.iceflow.glacier_idx
    glacier = simulation.glaciers[glacier_idx]
    mb_model = get_mb_model(simulation.model.mass_balance, glacier_idx)

    params = simulation.parameters
    tspan = glacier_tspan(simulation, glacier_idx)
    edges = define_callback_steps(tspan, params.simulation.step_MB)
    H = iceflow_sol.u[Sleipnir.indFromT(tspan, edges, iceflow_sol.t)]

    F = eltype(edges)
    n = length(edges) - 1
    MB = Vector{Matrix{F}}(undef, max(n, 0))
    t_MB = Vector{F}(undef, max(n, 0))
    for k in 1:n
        MB_rate!(mb_cache.ṁ, 0.5 .* (H[k] .+ H[k + 1]), mb_cache, mb_model, glacier,
            0.5 * (edges[k] + edges[k + 1]))
        MB[k] = mb_cache.ṁ .* (edges[k + 1] - edges[k])
        t_MB[k] = edges[k + 1]
    end
    return MB, t_MB
end

function SIA2D_PDE!(_dH::Matrix{R}, _H::Matrix{R}, simulation::SIM,
        t::Real) where {R <: Real, SIM <: Simulation}
    SIA2D!(_dH, _H, simulation, t, nothing)
    return nothing
end

"""
    thickness_velocity_data(
        prediction::Prediction,
        tstops::Vector{F};
        store::Tuple=(:H, :V, :dhdt),
    ) where {F <: AbstractFloat}

Return a new vector of glaciers with the simulated thickness ice velocity and dhdt data for each of the glaciers.

# Arguments

  - `prediction::Prediction`: A `Prediction` object containing the simulation results and associated glaciers.
  - `tstops::Vector{F}`: A vector of time steps (of type `F <: AbstractFloat`) at which the simulation was evaluated.
  - `store::Tuple`: Which generated simulation products to store. It can include `:H`, `:V`, `:avgV` and/or `:dhdt`.

# Description

This function iterates over the glaciers in the `Prediction` object and generates the simulated data based on the
`store` argument at corresponding time steps (`t`).
If `store` includes `:H`, then the ice thickness is stored.
If `store` includes `:V` or `:avgV`, then it computes the surface ice velocity data and stores it. These two options are mutually exclusive. When `:avgV` is provided, only one snapshot of ice surface velocity is computed and it corresponds to the ice surface velocity at the closest time to (tspan[1]+tspan[2])/2.
If `store` includes `:dhdt`, then it computes the mean surface elevation change and stores it.
A new vector of glaciers is created and each glacier is a copy with an updated `thicknessData`, `velocityData` and `dhdtData` fields.

# Notes

  - The function asserts that the time steps (`ts`) in the simulation results match the provided `tstops`. If they do not match, an error is raised.

# Returns

A new vector of glaciers where each glacier is a copy of the original one with the updated `thicknessData`, `velocityData` and `dhdtData` based on the values provided in `store`.
"""
function thickness_velocity_data(
        prediction::Prediction,
        tstops::Vector{F};
        store::Tuple = (:H, :V, :dhdt)
) where {F <: AbstractFloat}
    # Store the thickness data in the glacier
    glaciers = map(1:length(prediction.glaciers)) do i
        prediction.cache = init_cache(prediction.model, prediction, i, nothing)
        ts = prediction.results[i].t
        Hs = prediction.results[i].H
        # The length is checked first because `≈` throws a DimensionMismatch on different lengths
        (length(ts) == length(tstops) && ts ≈ tstops) || throw(ArgumentError(
            "Timestops of simulated PDE solution and the provided tstops do not match. \
            The same tstops are used for all the glaciers, so the glaciers cannot have their own time window (`glacier_tspans`)."))
        if :V in store || :avgV in store
            @assert (:V in store) != (:avgV in store) "Cannot store :V and :avgV at the same time."
        end

        thicknessData = :H in store ? Sleipnir.ThicknessData(ts, Hs) : nothing

        velocityData = if :V in store
            Vx = Array{Matrix{F}, 1}()
            Vy = Array{Matrix{F}, 1}()
            Vabs = Array{Matrix{F}, 1}()
            for j in 1:length(ts)
                apply_all_callback_laws!(
                    prediction.model.iceflow, prediction.cache.iceflow,
                    prediction, i, ts[j], nothing)
                vx, vy, vabs = Huginn.V_from_H(prediction, Hs[j], ts[j], nothing)
                push!(Vx, vx)
                push!(Vy, vy)
                push!(Vabs, vabs)
            end
            if all(norm.(Vabs) .== 0)
                @warn "All velocities are null which is probably a bug."
            end
            SurfaceVelocityData(
                date = Sleipnir.Dates.DateTime.(Sleipnir.partial_year(Sleipnir.Dates.Day, ts)),
                vx = Vx,
                vy = Vy,
                vabs = Vabs
            )
        elseif :avgV in store
            Vx = Array{Matrix{F}, 1}()
            Vy = Array{Matrix{F}, 1}()
            Vabs = Array{Matrix{F}, 1}()

            tspan_velocity = glacier_tspan(prediction, i) # Use the whole simulation to compute average velocity
            step_velocity = prediction.parameters.solver.step # Use the `step` parameter for average velocity computation
            avg_Vx_pred, avg_Vy_pred,
            avg_V_pred = Huginn.averageV(
                nothing, prediction, tspan_velocity, step_velocity, ts, Hs)
            if norm(avg_Vx_pred) == 0 && norm(avg_Vy_pred) == 0
                @warn "Velocity is null which is probably a bug."
            end
            SurfaceVelocityData(
                date = Sleipnir.Dates.DateTime.(Sleipnir.partial_year(
                    Sleipnir.Dates.Day, [(minimum(ts)+maximum(ts))/2])),
                date1 = Sleipnir.Dates.DateTime.(Sleipnir.partial_year(Sleipnir.Dates.Day, [minimum(ts)])),
                date2 = Sleipnir.Dates.DateTime.(Sleipnir.partial_year(Sleipnir.Dates.Day, [maximum(ts)])),
                vx = [avg_Vx_pred],
                vy = [avg_Vy_pred],
                vabs = [avg_V_pred]
            )
        else
            nothing
        end

        dhdtData = if :dhdt in store
            tdhdt = (minimum(ts), maximum(ts))
            ind = Sleipnir.indFromT(glacier_tspan(prediction, i), tdhdt, ts)
            H0 = Hs[ind[1]]
            H1 = Hs[ind[2]]
            mask = H0 .> 1e-2
            dhdt = mean(H1[mask] .- H0[mask])/(tdhdt[2]-tdhdt[1])
            DhdtData(tdhdt, dhdt)
        else
            nothing
        end

        Glacier2D(
            prediction.glaciers[i],
            thicknessData = thicknessData,
            velocityData = velocityData,
            dhdtData = dhdtData
        ) # Rebuild glacier since we cannot change type of `glacier.thicknessData`, `glacier.velocityData` and `glacier.dhdtData`
    end
    return glaciers
end

"""
    generate_ground_truth(
        glaciers::Vector{G},
        params::Sleipnir.Parameters,
        model::Sleipnir.Model,
        tstops::Vector{F};
        store::Tuple=(:H, :V, :dhdt),
    ) where {G <: Sleipnir.AbstractGlacier, F <: AbstractFloat}

Generate ground truth data for a glacier simulation by using the laws specified in the model and running a forward model.
It returns a new vector of glaciers with updated `thicknessData`, `velocityData` and `dhdtData` fields based on the `store` argument.

# Arguments

  - `glaciers::Vector{G}`: A vector of glacier objects of type `G`, where `G` is a subtype of `Sleipnir.AbstractGlacier`.
  - `params::Sleipnir.Parameters`: Simulation parameters.
  - `model::Sleipnir.Model`: The model to use for the simulation.
  - `tstops::Vector{F}`: A vector of time steps at which the simulation will be evaluated.
  - `store::Tuple`: Which generated simulation products to store. It can include `:H`, `:V`, `:avgV` and/or `:dhdt`.

# Description

 1. Runs a forward model simulation for the glaciers using the provided laws, parameters, model, and time steps.
 2. Build a new vector of glaciers and store the simulation results as ground truth in the `glaciers` struct.
    For each glacier it populates
      + `thicknessData` field if `store` contains `:H`,
      + `velocityData` if `store` contains `:V` or `:avgV`,
      + `dhdtData` if `store` contains `:dhdt`.

# Example

```julia
glaciers = [glacier1, glacier2] # dummy example
params = Huginn.Parameters() # to be filled
model = Huginn.Model() # to be filled
tstops = 0.0:1.0:10.0

glaciers = generate_ground_truth(glaciers, params, model, tstops)
```
"""
function generate_ground_truth(
        glaciers::Vector{G},
        params::Sleipnir.Parameters,
        model::Sleipnir.Model,
        tstops::Vector{F};
        store::Tuple = (:H, :V, :dhdt)
) where {G <: Sleipnir.AbstractGlacier, F <: AbstractFloat}
    # The same tstops are used for all the glaciers
    isempty(params.simulation.glacier_tspans) || throw(ArgumentError(
        "generate_ground_truth does not support glacier_tspans. Set the time windows of the \
        glaciers after generating the ground truth."))
    t₀, t₁ = params.simulation.tspan
    @assert t₀ <= minimum(tstops)
    @assert t₁ >= maximum(tstops)

    prediction = Prediction(model, glaciers, params)
    run!(prediction)

    # Create new glaciers with the thickness and velocity data
    return thickness_velocity_data(prediction, tstops; store = store)
end

"""
    generate_ground_truth_prediction(
        glaciers::Vector{G},
        params::Sleipnir.Parameters,
        model::Sleipnir.Model,
        tstops::Vector{F},
    ) where {G <: Sleipnir.AbstractGlacier, F <: AbstractFloat}

Wrapper for `generate_ground_truth` that also updates the `glaciers` field of the `Prediction` object.

# Arguments

  - `glaciers::Vector{G}`: A vector of glacier objects of type `G`, where `G` is a subtype of `Sleipnir.AbstractGlacier`.
  - `params::Sleipnir.Parameters`: Simulation parameters.
  - `model::Sleipnir.Model`: The model to use for the simulation.
  - `tstops::Vector{F}`: A vector of time steps at which the simulation will be evaluated.

# Description

This function calls `generate_ground_truth` to generate ground truth data for the glaciers using the provided laws, parameters, model, and time steps. In addition, it updates the `glaciers` field of the `Prediction` object with the newly generated glaciers containing the ground truth data.

# Example

```julia
glaciers = [glacier1, glacier2] # dummy example
params = Huginn.Parameters() # to be filled
model = Huginn.Model() # to be filled
tstops = 0.0:1.0:10.0

prediction = generate_ground_truth_prediction(glaciers, params, model, tstops)
```
"""
function generate_ground_truth_prediction(
        glaciers::Vector{G},
        params::Sleipnir.Parameters,
        model::Sleipnir.Model,
        tstops::Vector{F}
) where {G <: Sleipnir.AbstractGlacier, F <: AbstractFloat}

    # We update the current prediction to include the newly generated glaciers
    glaciers = generate_ground_truth(glaciers, params, model, tstops)
    prediction = Prediction(model, glaciers, params)

    # We return the prediction object so that it can be used later
    return prediction
end

"""
    apply_MB_mask!(H, ifm::SIA2DCache)

Apply the mass balance (MB) mask to the iceflow model in-place.
This function ensures that no MB is applied on the borders of the glacier to prevent overflow.

# Arguments:

  - `H`: Ice thickness.
  - `ifm::SIA2DCache`: Iceflow cache of the SIA2D that provides the mass balance information and that is modified in-place.
"""
function apply_MB_mask!(H, ifm::SIA2DCache)
    # Appy MB only over ice, and avoid applying it to the borders in the accummulation area to avoid overflow
    MB, MB_mask, MB_total = ifm.MB, ifm.MB_mask, ifm.MB_total
    MB_mask .= ((H .> 0.0) .&& (MB .< 0.0)) .|| ((H .> 10.0) .&& (MB .>= 0.0))
    # Set MB to zero outside of MB_mask
    MB[.!MB_mask] .= 0
    # Get the linear indices where MB_mask is true
    mask_indices = findall(MB_mask)
    # Among those, find where ice would disappear after MB application
    mask_ice_disappear = (H[mask_indices] .+ MB[mask_indices]) .< 0.0
    # Get the actual indices to modify
    disappear_indices = mask_indices[mask_ice_disappear]
    # Clip MB in-place at those indices
    MB[disappear_indices] .= .-H[disappear_indices]
    H[MB_mask] .+= MB[MB_mask]
    MB_total[MB_mask] .+= MB[MB_mask]
    return nothing # For type stability
end
