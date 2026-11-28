# =============================================================================
# The half-quadratic loss lifts and the GNC ports — ONE code path over
# VisualGeometryToolkitCore's chart-rows contract (a problem's provider supplies the
# rows, their Jacobian, the re-anchor and the model; VisualGeometryToolkitEstimation
# implements it for its chart problems). Moved from VisualGeometryToolkitEstimation's
# problems/manifold_providers.jl and estimators/ransac/interface.jl.
# =============================================================================

# =============================================================================
# The lift methods' shared protocol — incumbent, stop rule, result
# =============================================================================
#
# Every lift method (the HQ and GNC drivers below; the
# mixture and ReGeMM arms, strategies/essential.jl) is configuration; its state (the cache's) holds the
# problem's provider `prov` (its rows, from the one reuse policy, re-acquired at every seed), the point count `n`,
# the current chart `θ`, its cost `cur_cost` and the incumbent `best` (`Attributed(θ, (; cost))`,
# VGC's `keep_best`). They share ONE best-tracking update, ONE step-norm stop rule and
# ONE result hook: the incumbent's model.

abstract type AbstractLiftMethod <: AbstractBlockCoordinateMethod end

# The joint-(θ,z) lifts — the loss lift and the tabulated mixture lift
# (strategies/essential.jl) — share ONE model block (`update_model!` below).
abstract type JointLiftMethod <: AbstractLiftMethod end

# Offer the current iterate to the incumbent; returns whether it improved.
@inline function _track_incumbent!(state)
    state.best, improved = keep_best(state.best, state.θ, state.cur_cost)
    return improved
end

# The lift's convergence floor: the last tangent increment's norm.
const _LIFT_INCREMENT_TOL = 1.0e-10
@inline _increment_stalled(state) = state.Δθnorm < _LIFT_INCREMENT_TOL

# =============================================================================
# The stopping criteria of RVG's block-coordinate states (VGC
# `StoppingCriterion`; each method's `stopping_criterion` composes them). Pure:
# they read the counters `post_iteration!` keeps in the state.
# =============================================================================

"""
    StopWhenIncrementSmall()

`(Success, IncrementSize)` once the last tangent increment's norm is below the lift's floor
(`_increment_stalled`, `_LIFT_INCREMENT_TOL`).
"""
struct StopWhenIncrementSmall <: StoppingCriterion end
@inline stop_reason(::StopWhenIncrementSmall, state, method, prob, θ, θ_old, iter) =
    _increment_stalled(state) ? (ReturnCode.Success, IncrementSize) : CONTINUE

post_iteration!(state, ::AbstractLiftMethod, prob, θ, iter) = (_track_incumbent!(state); nothing)

# The residuals block of every lift method: the provider's residuals at the
# current chart, then the method's tracked objective on them — `_lift_objective`
# (the loss lifts' `lift_cost`, below; the mixture NLL,
# essential.jl).
function update_residuals!(state, method::AbstractLiftMethod, prob, θ)
    lift_refresh!(state.prov, state.θ)
    state.cur_cost = _lift_objective(state, method, lift_residuals(state.prov))
    return nothing
end

block_coordinate_result(state, method::AbstractLiftMethod, prob, θ, code::ReturnCode.T, final_iter, rule) =
    lo_estimate(lift_model(state.prov, state.best.value), code, rule; iterations = final_iter)


# =============================================================================
# ManifoldLiftHQ — THE joint-(θ,z) half-quadratic loss lift (all providers)
# =============================================================================

# `zblock` (VGC `LiftZBlock`) selects the joint system — the Gauss–Newton one by
# default, the Welsch convexified Newton for `WelschHQNewton` — at every
# codimension. The width rides on the deployed loss; `init` is the z₀ start policy (`AbstractLiftStart`). The
# method is configuration: the lift's own state (z and the reduced system) is the run's state's.
struct ManifoldLiftHQ{L <: DeployedLoss, Z <: LiftZBlock} <: JointLiftMethod
    loss::L      # shape + (efficiency_constant, ŝ²) at the seed anchor; the width is `sq_loss_width(loss)`
    μ::Float64
    zblock::Z    # the joint system's z-block (`LiftZBlock`)
    init::Union{FlatStart, PosteriorStart, ConsensusStart}   # the z₀ start policy (one cache type for every policy)
end

"""
    provider_lift_state(prov) -> LiftState{D}

The lift state for a provider's chart dimension and point count (one per
(task, size), the one reuse policy).
"""
provider_lift_state(prov) = _lift_state_for(lift_rows(prov), lift_size(prov))
_lift_state_for(::RowsWorkspace{D}, n::Int) where {D} = lift_state(Val(D), n)

# `loss` is THE loss this iterate runs at. It starts as the method's and a
# fixed-scale arm never moves it (`FrozenNuisance`); a self-scaling policy
# (`WelschEcmScale`, strategies/essential.jl) replaces it between iterations, recording every visited chart in
# `traj` before it moves the width (`seed` is the seed's chart: both the ECM's D2 candidates).
mutable struct ManifoldLiftHQState{M, L <: DeployedLoss, P, S <: LiftState}
    θ::M
    cur_cost::Float64
    best::Attributed{M, @NamedTuple{cost::Float64}}
    Δθnorm::Float64
    loss::L
    prov::P
    n::Int
    ls::S
    seed::M
    traj::Vector{M}
end

# The state of a run: the problem's provider and lift state (the one reuse policy), the seed's chart, then the
# seed itself (`_seed_hq!`); a cache's re-seed re-acquires them in place.
function init_state!(m::ManifoldLiftHQ, problem, model, _stops)
    prov = rows_provider(problem)
    ls = provider_lift_state(prov)
    θ₀ = lift_init(prov, model)
    M = typeof(θ₀)
    state = ManifoldLiftHQState{M, typeof(m.loss), typeof(prov), typeof(ls)}(θ₀, NaN, Attributed(θ₀, (; cost = NaN)), Inf,
                                                                           m.loss, prov, lift_size(prov), ls, θ₀, M[])
    return _seed_hq!(state, m, θ₀)
end
function init_state!(state::ManifoldLiftHQState, m::ManifoldLiftHQ, problem, model, _stops)
    prov = rows_provider(problem)
    state.prov = prov; state.n = lift_size(prov); state.ls = provider_lift_state(prov)
    return _seed_hq!(state, m, lift_init(prov, model))
end
# z₀ (VGC `_seed_lift_z!`, in the provider's residual currency, read off THE
# DEPLOYED LOSS, by the method's start policy), then the seed cost — the incumbent's start.
function _seed_hq!(state::ManifoldLiftHQState, m::ManifoldLiftHQ, θ₀)
    prov = state.prov
    lift_refresh!(prov, θ₀)
    _seed_lift_z!(state.ls, m.loss, lift_residuals(prov), lift_size(prov), m.init)
    cur = lift_cost(m.loss, lift_residuals(prov), state.n)
    state.θ = θ₀; state.cur_cost = cur; state.best = Attributed(θ₀, (; cost = Float64(cur))); state.Δθnorm = Inf
    state.loss = m.loss; state.seed = θ₀; empty!(state.traj)
    return state
end

# THE joint-(θ,z) model block of every half-quadratic lift — this driver and
# the tabulated Student-t mixture lift (strategies/essential.jl): one joint
# Gauss-Newton move on θ with Δz Schur-eliminated, then the z back-substitution.
# `_lift_loss` names what the z-block reads (the deployed loss THIS iterate
# runs at, or the mixture's κ² table), `_lift_zblock` the joint system. Reads the
# residuals at the current iterate (filled by the prior refresh); returns the
# new model, or `nothing` on a singular/non-finite solve (the loop's `(Failure, NonFinite)` exit).
function update_model!(state, method::JointLiftMethod, prob, θ)
    prov = state.prov; n = state.n
    loss = _lift_loss(state, method); zblock = _lift_zblock(method)
    lift_jacobian!(prov, state.θ)
    Δθ = _lift_hq_increment!(lift_rows(prov), state.ls, loss, method.μ, n, lift_valid(prov); zblock)
    Δθ === nothing && return nothing
    θn = lift_retract(prov, state.θ, Δθ)      # the chart re-anchored at the step
    _update_lift_z!(lift_rows(prov), state.ls, Δθ, loss, n, lift_valid(prov); zblock)
    state.θ = θn; state.Δθnorm = norm(Δθ)
    return lift_model(prov, θn)
end
_lift_loss(state::ManifoldLiftHQState, ::ManifoldLiftHQ) = state.loss
_lift_zblock(method::ManifoldLiftHQ) = method.zblock

stopping_criterion(::ManifoldLiftHQ) = StopWhenIncrementSmall()
current_cost(state::ManifoldLiftHQState) = state.cur_cost

# THE ONE HQ{K} LO dispatch (every liftable problem, every closed-form loss):
# the loss from `lo_loss` (scoring_glue.jl: the shape at its width mode's
# width, VGC `loss_at`), the manifold from the provider.
function locally_optimize!(
        L::LoBuffers, lo::HQ, problem::MinimalSolveProblem, model,
        cs::ConsensusSet, buf::ScoreBuffers, scoring
    )
    loss = lo_loss(lo, cs, scoring, buf)
    return _manifold_hq!(L, problem, model, loss, lo.μ, lo.init, lo.max_iter)
end

# THE one run of the joint-(θ,z) half-quadratic lift: every HQ-family arm
# (HQ{K}, BarronHQ, GmHqEps) deploys its loss and hands it here, so they
# share the provider, the z₀ policy, the stop rule and the incumbent. The run is the workspace's kept cache
# (VisualGeometryToolkitEstimation's `lo_cache!`), its state re-seeded per call.
function _manifold_hq!(
        L::LoBuffers, problem, model, loss::DeployedLoss, μ::Float64, init::AbstractLiftStart, max_iter::Int;
        zblock::LiftZBlock = JointGaussNewton()
    )
    alg = BlockCoordinateDescent(ManifoldLiftHQ(loss, μ, zblock, init))
    return solve!(lo_cache!(L, RefineProblem(problem, model), alg; stops = StopAfterIteration(max_iter)))
end

# The fixed-shape arms (BarronHQ, GmHqEps and, on the essential matrix,
# WelschHQNewton): the arm's one shape (`_hq_shape`) at its width mode's width
# (VGC `loss_at`), flat z₀ as the arms always started, the arm's joint system
# (`_hq_zblock`).
#
# The α-dial lift (BarronHQ): fixed-CORE-WIDTH standardization — the facet-B
# Barron loss width efficiency_constant·ŝ holds the Gaussian-core curvature fixed
# across α (α → −∞ is then EXACTLY HQ{WelschShape} at √2·efficiency_constant: the
# Welsch-equivalent loss width is √2 times the Barron one), so the dial moves
# tail steepness only. The retired `m/√2` currency's values are migrated once
# (×1/√2).
#
# The loss-width-parameterized Geman–McClure lift (GmHqEps): loss width
# efficiency_constant·ŝ (the plain multiple), an absolute width,
# or the scorer's decision point (its GM half-weight radius at the scorer's
# threshold).
_hq_shape(lo::BarronHQ) = BarronShape(lo.α)
_hq_shape(::GmHqEps) = GemanMcclureShape()
_hq_shape(::WelschHQNewton) = WelschShape()
_hq_zblock(::Union{BarronHQ, GmHqEps}) = JointGaussNewton()
_hq_zblock(::WelschHQNewton) = WelschConvexNewton()
_fixed_shape_hq!(L::LoBuffers, lo, problem, model, cs::ConsensusSet, buf::ScoreBuffers, scoring) =
    _manifold_hq!(L, problem, model, loss_at(lo, _hq_shape(lo), cs, scoring, buf), lo.μ, FlatStart(), lo.max_iter;
                  zblock = _hq_zblock(lo))

locally_optimize!(L::LoBuffers, lo::Union{BarronHQ, GmHqEps}, problem::MinimalSolveProblem, model,
                  cs::ConsensusSet, buf::ScoreBuffers, scoring) =
    _fixed_shape_hq!(L, lo, problem, model, cs, buf, scoring)

# `BoundedProblem` is a VALIDATION decorator, not a different estimation
# problem: its extent is consumed by RANSAC's post-IRLS consensus hook
# (`_check_extent` — cheirality and quad-convexity over the board rectangle),
# never by the manifold lift, which only refines θ. The wrapper is not a
# `MinimalSolveProblem` (it wraps one), so it forwards to the inner problem to
# reach its lift provider; the extent guard still fires upstream on the
# wrapper. Every provider-backed arm forwards — the HQ family and GNC alike.
locally_optimize!(
    L::LoBuffers, lo::Union{HQ, BarronHQ, GmHqEps, Gnc{<:Irls}}, problem::BoundedProblem{<:MinimalSolveProblem},
    model, cs::ConsensusSet, buf::ScoreBuffers, scoring
) =
    locally_optimize!(L, lo, getfield(problem, :inner), model, cs, buf, scoring)

# =============================================================================
# ManifoldLiftGnc — THE canonical Yang–Carlone GNC port (all providers)
# =============================================================================
#
# Plain surrogate-weighted Gauss–Newton — no z block — driven by the SAME
# `BlockCoordinateDescent` loop. Per-iteration weights are the GNC surrogate at the
# current rung (`gnc_weight` on x = rᵢ² in the provider's residual currency;
# codim 2: one weight per correspondence scaling both rows), the μ-ladder is
# VGC `MuLadder`, the target loss width is frozen at c̄² = efficiency_constant²·ŝ² from the seed
# partition, best-tracking is on the TARGET loss at c̄ (`lift_cost`).
# Cheirality-masked points (PnP) are excluded from the θ accumulation and the
# μ₀ seed extreme; their target-cost entry saturates at the sentinel norm.

# The method is configuration: the target loss and the schedule's entry policy (`entry`), factor and rung budget. The
# rung lengths are laid out over the run's iteration budget, its stops' (Core's `iteration_budget(stops)`, read by the
# seed: the method holds no copy).
struct ManifoldLiftGnc{L <: DeployedLoss} <: AbstractLiftMethod
    loss::L      # c̄² = efficiency_constant²·ŝ² is `sq_loss_width(loss)`, frozen at the consensus anchor
    entry::Float64
    factor::Float64
    budget::Union{ParityBudget, ConvergedBudget}
end

mutable struct ManifoldLiftGncState{M, P, S <: LiftState}
    θ::M
    cur_cost::Float64
    best::Attributed{M, @NamedTuple{cost::Float64}}
    Δθnorm::Float64
    st::MuLadderState     # VGC μ-ladder state (rung bookkeeping)
    band::Int             # TLS middle-band count (0 < w < 1) of the last iteration
    converged::Bool       # the last iteration stalled on the terminal rung (set by post_iteration!)
    prov::P
    n::Int
    ls::S                 # the lift's own state (the reduced system)
end

# The seed. Seed residuals → r²_max (over the valid points — PnP's behind-camera sentinel would otherwise blow the
# entry rung to a vacuous breadth) → μ₀ (Yang–Carlone seed extreme / entry policy) → schedule state; the seed model
# enters best-tracking at the target loss.
function init_state!(m::ManifoldLiftGnc, problem, model, stops)
    prov = rows_provider(problem)
    ls = provider_lift_state(prov)
    θ₀ = lift_init(prov, model)
    st, cost0 = _seed_gnc(m, prov, θ₀, iteration_budget(stops))
    return ManifoldLiftGncState{typeof(θ₀), typeof(prov), typeof(ls)}(θ₀, cost0, Attributed(θ₀, (; cost = Float64(cost0))),
                                                                     Inf, st, 0, false, prov, lift_size(prov), ls)
end
function init_state!(state::ManifoldLiftGncState, m::ManifoldLiftGnc, problem, model, stops)
    prov = rows_provider(problem)
    state.prov = prov; state.n = lift_size(prov); state.ls = provider_lift_state(prov)
    θ₀ = lift_init(prov, model)
    st, cost0 = _seed_gnc(m, prov, θ₀, iteration_budget(stops))
    state.θ = θ₀; state.cur_cost = cost0; state.best = Attributed(θ₀, (; cost = Float64(cost0))); state.Δθnorm = Inf
    state.st = st; state.band = 0; state.converged = false
    return state
end
function _seed_gnc(m::ManifoldLiftGnc, prov, θ₀, max_iter::Int)
    n = lift_size(prov)
    lift_refresh!(prov, θ₀)
    res = lift_residuals(prov); valid = lift_valid(prov)
    r2max = 0.0
    @inbounds for i in 1:n
        valid !== nothing && !valid[i] && continue
        r2max = max(r2max, res[i]^2)
    end
    μ0 = gnc_entry_mu0(m.loss, r2max, m.entry)
    sched = with_converged_rung(gnc_schedule(m.loss, m.factor), m.budget isa ConvergedBudget)
    st = schedule_init(sched, μ0, max_iter)
    return st, lift_cost(m.loss, res, n)
end

function update_model!(state::ManifoldLiftGncState, method::ManifoldLiftGnc, prob, θ)
    prov = state.prov; n = state.n
    μ = scale_mult(state.st)
    lift_jacobian!(prov, state.θ)
    out = _lift_gnc_increment!(lift_rows(prov), state.ls, method.loss, μ, n, lift_valid(prov))
    out === nothing && return nothing
    Δθ, band = out
    state.band = band
    θn = lift_retract(prov, state.θ, Δθ)
    state.θ = θn; state.Δθnorm = norm(Δθ)
    return lift_model(prov, θn)
end

# The tracked objective of the loss lifts (the residuals block,
# `update_residuals!` on `AbstractLiftMethod`): VGC's `lift_cost` at the loss
# the iterate runs at, over the provider's residual currency. For GNC that is
# the TARGET loss at c̄ — never the surrogate — for every iteration and the seed
# (a shape with no graduation never gets here: `gnc_schedule` and `gnc_weight`
# refuse it).
_lift_loss(_state, method::ManifoldLiftGnc) = method.loss
_lift_objective(state, method::Union{ManifoldLiftHQ, ManifoldLiftGnc}, r) =
    lift_cost(_lift_loss(state, method), r, state.n)

# Best-tracking, then the terminal-only termination test + scheduled/stall-early
# rung advance (the VGC LoSchedule contract — one-to-one with the retired
# per-problem ports). The terminal test reads the rung this iteration ran on, BEFORE
# `advance!` moves it; the stopping criterion (`StopWhenLadderConverged`, read
# right after, with nothing in between) only reads the stored verdict.
function post_iteration!(state::ManifoldLiftGncState, method::ManifoldLiftGnc, prob, θ, iter)
    _track_incumbent!(state)
    small = _increment_stalled(state)
    open = state.band > 0
    state.converged = small && isterminal(state.st; open)
    state.converged || advance!(state.st, small; open)
    return nothing
end

"""
    StopWhenLadderConverged()

`(Success, LadderConverged)` once an iteration stalled on the terminal rung of the GNC μ-ladder
(the verdict `post_iteration!` stores in `state.converged`).
"""
struct StopWhenLadderConverged <: StoppingCriterion end
@inline stop_reason(::StopWhenLadderConverged, state, method, prob, θ, θ_old, iter) =
    state.converged ? (ReturnCode.Success, LadderConverged) : CONTINUE
stopping_criterion(::ManifoldLiftGnc) = StopWhenLadderConverged()
current_cost(state::ManifoldLiftGncState) = state.cur_cost

# THE ONE Gnc{<:Irls} LO dispatch: the target loss, the schedule from the strategy's entry, factor and budget (the
# seed is the method's `init_state!`), on the workspace's kept cache (VisualGeometryToolkitEstimation's `lo_cache!`).
function locally_optimize!(
        L::LoBuffers, lo::Gnc{<:Irls}, problem::MinimalSolveProblem, model,
        cs::ConsensusSet, buf::ScoreBuffers, scoring
    )
    # c̄² = efficiency_constant²·ŝ², deployed as a (efficiency_constant, ŝ²) pair.
    loss = lo_loss(lo, cs, scoring, buf)   # GNC: the target width multiple; ŝ² floored at eps() (VGC `loss_at`)
    alg = BlockCoordinateDescent(ManifoldLiftGnc(loss, lo.entry, lo.factor, lo.budget))
    return solve!(lo_cache!(L, RefineProblem(problem, model), alg; stops = StopAfterIteration(lo.max_iter)))
end
