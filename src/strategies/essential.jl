# =============================================================================
# The essential-matrix research local optimizations — the Welsch convexified
# Newton and ECM lifts, and the Student-t + uniform mixture lift and its ReGeMM
# baseline (moved from VisualGeometryToolkitEstimation's problems/essential.jl). They run
# on E's chart-rows provider.
# =============================================================================

# =============================================================================
# Scale policies of the joint-(θ,z) loss lift (ManifoldLiftHQ)
# =============================================================================
#
# HQ{K}, BarronHQ, GmHqEps and Gnc{Irls{K}} on E run on the generic provider
# (lift/lifts.jl) like every chart problem. The two Welsch
# research arms below differ from HQ{WelschShape} only in the z-block
# (WelschHQNewton) or in the SCALE MODEL — the likelihood type
# `update_nuisance!` dispatches on (WelschHQEcm).

# Fixed scale (all closed-form loss arms): VisualGeometryToolkitCore's
# `FrozenNuisance()`, the policy that holds nothing; the loss stays at the seed
# deployment.

# Welsch-CONSISTENT ECM (WelschHQEcm): the Welsch loss is not Gaussian and
# not Student-t (Gaussian core, redescending tails), so the scale is re-estimated
# from the loss's OWN weight ω(r) = e^{−r²/loss_width²} (VGC `lift_weight`) — NOT a
# Gaussian variance or the t latent precision: ŝ² = Σωᵢrᵢ²/Σωᵢ, the
# redescending-weighted second moment, as RSDR's scale estimate under the Jeffreys
# prior (rss = Σωr², dof = Σω); the loss width is then efficiency_constant·√ŝ² at the
# same `efficiency_constant`.
#
# INCUMBENT COMPARABILITY (D2 fix, 2026-07-14): under ECM the per-iteration
# tracked cost `lift_cost(state.loss, r, n)` is evaluated at a MOVING scale
# — Welsch lift_cost is monotone-increasing in the loss width at fixed residuals, so the
# `post_iteration!` comparison mixed values from different objectives (iterations
# after a scale shrink got an automatic discount, after a growth a penalty,
# independent of pose quality; the "best" was not the argmin of any single
# objective). Fix: the likelihood RECORDS every visited chart in its run's state (`traj`, pushed by
# update_nuisance! before it moves the width) and `locally_optimize!` re-scores seed +
# trajectory at the FINAL converged loss width, returning the argmin of that one
# fixed objective (`_ecm_final_scale_incumbent`). The moving-objective
# `post_iteration!` incumbent is DISCARDED for the ECM arm; the fixed-scale arms
# (FrozenNuisance) are untouched (their tracked objective never moves). Cost:
# ≤ max_iter extra residual evaluations at selection time.
# The policy is configuration: the loss it moves and the visited charts (the D2 candidate store) are the run's
# state's (`ManifoldLiftHQState`'s `loss` and `traj`).
struct WelschEcmScale <: AbstractWeightPolicy end
function update_nuisance!(s::ManifoldLiftHQState, ::WelschEcmScale)
    res = lift_residuals(s.prov); n = lift_size(s.prov)
    push!(s.traj, s.θ)                               # record the iterate BEFORE the scale moves
    sωr2 = 0.0; sω = 0.0
    @inbounds for i in 1:n
        ri = res[i]; ω = lift_weight(s.loss, ri * ri)    # the loss's own IRLS weight
        sωr2 += weighted_sq(ω, ri * ri); sω += ω         # RSDR's `weighted_rss` term: 0·Inf guarded
    end
    # A new noise VARIANCE at the same efficiency constant: `rescale` replaces the
    # one slot. No weight at all (every point beyond the loss) holds the scale.
    sω > 0 && (s.loss = rescale(s.loss, solve(EstimationProblem(SquaredScale, (; rss = sωr2, dof = sω)), ScaleMAP(JeffreysPrior())).u))
    return nothing
end
update_weights!(::ManifoldLiftHQState, ::WelschEcmScale) = nothing          # closed-form Welsch: no table
current_s2(::WelschEcmScale, s::ManifoldLiftHQState) = scale_s2(s.loss)   # the ECM scale (VGC `Recorded`)

# Convexified-Newton lift (Zach & Bourmaud 2018): same fixed-scale setup as the GN
# HQ{WelschShape}, but the joint system's z-block is the convexified Newton one
# (VGC `WelschConvexNewton`). A/B partner for the GN lift in the LO ablation.
locally_optimize!(L::LoBuffers, lo::WelschHQNewton, problem::EssentialProblem, model::EssentialMat,
                  cs::ConsensusSet, buf::ScoreBuffers, scoring) =
    _fixed_shape_hq!(L, lo, problem, model, cs, buf, scoring)   # the fixed-shape arms' body (lift/lifts.jl)

# D2 selector: re-score seed + every visited iterate under ONE fixed objective
# — the lift cost at the FINAL converged loss — and return its argmin.
# Reuses the provider's residual buffer; ≤ (max_iter + 1) residual evaluations.
function _ecm_final_scale_incumbent(prov, θ₀, traj::Vector, final_loss::DeployedLoss)
    cost(θ) = (lift_refresh!(prov, θ); lift_cost(final_loss, lift_residuals(prov), lift_size(prov)))
    inc = Attributed(θ₀, (; cost = Float64(cost(θ₀))))
    for θ in traj
        inc, _ = keep_best(inc, θ, cost(θ))
    end
    return inc.value
end

function locally_optimize!(
        L::LoBuffers, lo::WelschHQEcm, problem::EssentialProblem, model::EssentialMat,
        cs::ConsensusSet, buf::ScoreBuffers, scoring
    )
    # Self-scaling: the consensus scale is the ECM's initial ŝ² (floored at eps),
    # through VGC's `loss_at` at the arm's one width mode, `EfficiencyConstant`.
    loss = loss_at(lo, WelschShape(), cs, scoring, buf)
    alg = BlockCoordinateDescent(ManifoldLiftHQ(loss, lo.μ, JointGaussNewton(), FlatStart()); likelihood = WelschEcmScale())
    c = lo_cache!(L, RefineProblem(problem, model), alg; stops = StopAfterIteration(lo.max_iter))
    res = solve!(c)
    # D2: the ECM run's incumbent is selected at the FINAL converged scale —
    # one fixed objective for every candidate (see WelschEcmScale header): the seed (`seed`) and the visited charts
    # (`traj`), the run's state's.
    st = solver_state(c)
    best = _ecm_final_scale_incumbent(st.prov, st.seed, st.traj, st.loss)
    return lo_estimate(lift_model(st.prov, best), res.retcode, res.stop_rule; iterations = res.stats.nsteps)   # the inner lift's record
end

# =============================================================================
# The Student-t + uniform mixture — ECM, table and objective (shared by the
# joint lift StuTuHQTabulated and the ReGeMM baseline StuTuRegemm)
# =============================================================================
#
# The mixture is VisualGeometryToolkitCore's: `PosteriorWeightState` holds (ν, ŝ²,
# π) and the E-step buffers, `StudentTMixture` its scalar formulas. The ECM on
# (ŝ², π) at fixed ν is the toolkit's three M-step blocks in order — E-step
# (`update_weights!`), ŝ² (`update_scale!`, the latent-precision-weighted ECM
# scale under the Jeffreys prior), π (`update_inlier_prior!`). EM, so each update
# is monotone in the mixture NLL. The half-quadratic conjugate κ² of the mixture
# weight has no closed form; it is VGC's `TabulatedLift`, re-tabulated from the
# mixture's weight and slope after every ECM update.

# The state (`PosteriorWeightState(n; ν, s_hat_sq, log_two_outlier_halfwidth, codimension,
# inlier_prior, prior)` — the scoring's scale prior, π clamped by the toolkit's one clamp), the ECM cycle's four
# updates (`square_distances!`, `update_weights!`, `update_scale!`, `update_inlier_prior!`, in that order, called once
# inline at the seed and in the nuisance block), the NLL (`mixture_nll(pws, r, n)`) and the κ² table
# (`tabulate!(tab, StudentTMixture(pws))`) are all VisualGeometryToolkitCore's; nothing of the
# mixture's math is restated here.

# The setup both mixture arms' seed shares, on the run's data (a `ScoredProblem` of E): the ECM state at the
# consensus set's (ν, ŝ², π) on the state's own posterior `pws` (its buffers at the data size), from the one
# posterior seeding (VisualGeometryToolkitEstimation's `consensus_posterior!`), and E's lift provider.
function _mixture_lift_setup!(pws::PosteriorWeightState, prob::ScoredProblem{<:EssentialProblem})
    (; problem, cs, buf, scoring) = prob
    n = data_size(problem)
    a = required_outlier_halfwidth(scoring)
    resize!(robust_weight(pws), n); resize!(inlier_weight(pws), n); resize!(sq_distances(pws), n)
    rws = consensus_posterior!(pws, problem, cs, buf, scoring, a)
    prov = rows_provider(problem)
    # The ECM state at the seed's (ν, ŝ², π), on the state's posterior
    # itself: the seed's ν, ŝ², outlier support, codimension and scale
    # prior kept (VGC's `reset_posterior!` keeps every keyword left out), and
    # only the inlier prior re-seeded at the consensus set's fraction (clamped).
    reset_posterior!(rws; inlier_prior = inlier_count(cs) / n)
    return prov
end
# A posterior with empty buffers, the setup's to size and seed.
_empty_posterior() = PosteriorWeightState(Float64[], Float64[], Float64[], NaN, NaN, NaN, 1, JeffreysPrior())

# The seed both mixture arms' init shares: residuals at θ₀ and their mixture NLL
# (the returned seed level), then the first ECM from those residuals and the κ²
# table at its parameters — the table the first `update_model!` reads (the only
# consequence of `BlockCoordinateDescent`'s solve-before-scale ordering,
# absorbed here).
function _seed_mixture!(prov, pws::PosteriorWeightState, tab::TabulatedLift, θ₀, n::Int)
    lift_refresh!(prov, θ₀)
    seed_nll = mixture_nll(pws, lift_residuals(prov), n)
    # one ECM cycle at fixed ν from the residuals: Core's four updates in order, each an exact conditional maximisation
    square_distances!(sq_distances(pws), lift_residuals(prov), n)
    update_weights!(pws, n); update_scale!(pws, n); update_inlier_prior!(pws, n)
    tabulate!(tab, StudentTMixture(pws))
    return seed_nll
end

# =============================================================================
# StuTuHQTabulated — half-quadratic lifted LO for the t+uniform mixture loss
# =============================================================================
#
# Refines E by minimizing the Student-t + uniform mixture negative log-likelihood
#   L(θ, ŝ², π) = −Σᵢ log[ π·t_ν(rᵢ; ŝ²) + (1−π)·(2a)^{−d} ]
# over the relative pose θ (rᵢ = signed Sampson residual). This is block-
# coordinate descent on the ONE objective L:
#
#   • (ŝ², π) block — ECM (RSDR, above).
#   • θ block — the genuine joint-(θ,z) half-quadratic LIFT: each residual gets a
#     free lifting weight zᵢ (z̄² = w̄ ∈ (0,1], LARGE-init = all-inlier) evolved
#     *jointly* with θ by an **undamped** Gauss-Newton step, Schur-eliminating Δz
#     — VGC's codim-1 lift core with the tabulated conjugate as its loss, on
#     E's lift provider. The Schur coupling broadens the basin of attraction so
#     the step crosses from a poor RANSAC seed into the global basin — the part
#     that escapes where the basic IRLS is trapped.
#
# Globalization is on the TRUE objective L (not the per-slice half-quadratic
# surrogate, which moves as ECM re-estimates ŝ²/π): we **best-track** the lowest-L
# iterate and **cap at the seed L** — if a joint-GN step pushes L above its value
# at the seed pose, the iteration has left the basin, so we stop and return the
# incumbent. Empirically the cap fires on ≈0 of trajectories; the undamped step is
# essential (any LM damping monotonically degrades the result — it shrinks the
# very basin-crossing step toward local descent).
#
# `γ` is the lifting-regularizer strength (the table's) — a GNC-style continuation
# hyperparameter that scales the down-weighting penalty κ². γ>1 makes the lift more
# reluctant to switch points off (softer z-block Hessian, hreg ∝ 1/γ), keeping it in
# a smoother, wider-basin regime → better escape from a poor seed. Best-tracking is
# always on the TRUE (γ=1) objective, so γ shapes only the exploration, never the
# returned model — which is why a constant (validated) γ beats an anneal-to-1
# schedule.
#
# As an `AbstractBlockCoordinateMethod`: the joint step is `update_model!`; the ECM
# (ŝ²,π) is the likelihood's `update_nuisance!`; the κ² re-tabulation is
# `update_weights!` (the regularizer the next solve consumes); best-tracking is
# `post_iteration!`; the non-monotone, patience-tolerant stop is its
# `stopping_criterion`.
# The z's are solver-internal state, co-optimized inside `update_model!`. The method is configuration (μ, the
# patience, the table's size and γ); the run's state holds the provider, the lift's own state (z and the reduced
# system), the ECM state and the κ² table.
struct LiftedMixtureMethod <: JointLiftMethod
    μ::Float64; patience::Int
    lut_points::Int; γ::Float64     # the κ² table's size and lifting-regularizer strength
end

# `cur_cost` is the TRUE mixture NLL at `θ`; `seed_nll` the leave-basin cap.
mutable struct LiftedMixtureState{M, P, S <: LiftState}
    θ::M
    seed_nll::Float64; cur_cost::Float64
    best::Attributed{M, @NamedTuple{cost::Float64}}
    no_improve::Int; built::Bool; Δθnorm::Float64
    prov::P
    n::Int
    ls::S                           # the lift's own state (z and the reduced system)
    pws::PosteriorWeightState       # the ECM state: ν (fixed), ŝ², π and E-step buffers
    table::TabulatedLift            # the κ² table (γ inside; the one reuse policy's)
end

# The policy is configuration: the ECM state and the table it moves are the run's state's.
struct LiftedMixtureLikelihood <: NormalizedWeightPolicy end

# The table at the current ECM parameters, warm-started off the previous one
# once one exists.
function _mixture_tabulate!(state::LiftedMixtureState)
    tabulate!(state.table, StudentTMixture(state.pws); warm = state.built)
    state.built = true
    return nothing
end

# The seed state: the ECM state at the consensus set (`_mixture_lift_setup!`), the table and the lift state, the
# flat z₀ (VGC's), then the shared mixture seed — the seed-NLL cap level and the FIRST ECM + table from the seed
# residuals.
function init_state!(m::LiftedMixtureMethod, prob::ScoredProblem{<:EssentialProblem}, model, _stops)
    pws = _empty_posterior()
    prov = _mixture_lift_setup!(pws, prob)
    θ₀ = lift_init(prov, model)
    ls = provider_lift_state(prov)
    state = LiftedMixtureState{typeof(θ₀), typeof(prov), typeof(ls)}(θ₀, NaN, NaN, Attributed(θ₀, (; cost = NaN)), 0, true,
                                                                     Inf, prov, lift_size(prov), ls, pws,
                                                                     tabulated_lift(m.lut_points; γ = m.γ))
    return _seed_lifted_mixture!(state, θ₀)
end
function init_state!(state::LiftedMixtureState, m::LiftedMixtureMethod, prob::ScoredProblem{<:EssentialProblem}, model, _stops)
    prov = _mixture_lift_setup!(state.pws, prob)
    state.prov = prov; state.n = lift_size(prov)
    state.table = tabulated_lift(m.lut_points; γ = m.γ); state.ls = provider_lift_state(prov)
    return _seed_lifted_mixture!(state, lift_init(prov, model))
end
function _seed_lifted_mixture!(state::LiftedMixtureState, θ₀)
    prov = state.prov; n = state.n
    _seed_lift_z!(state.ls, state.table, lift_residuals(prov), n, FlatStart())
    seed_nll = _seed_mixture!(prov, state.pws, state.table, θ₀, n)
    state.θ = θ₀; state.seed_nll = seed_nll; state.cur_cost = seed_nll
    state.best = Attributed(θ₀, (; cost = Float64(seed_nll))); state.no_improve = 0; state.built = true; state.Δθnorm = Inf
    return state
end

# The model block is THE joint-(θ,z) lift update (`update_model!` on
# `JointLiftMethod`, lift/lifts.jl): one undamped joint
# Gauss-Newton move, Δz Schur-eliminated, with the κ² table as the loss (its
# z-block and its w̄ window) under the plain Gauss-Newton z-block.
_lift_loss(state::LiftedMixtureState, ::LiftedMixtureMethod) = state.table
_lift_zblock(::LiftedMixtureMethod) = JointGaussNewton()

# Likelihood (scale/weight model): ECM scale (`update_nuisance!`, shared with
# ReGeMM below), then the κ² regularizer table.
update_weights!(state::LiftedMixtureState, ::LiftedMixtureLikelihood) = _mixture_tabulate!(state)

# Best-track the incumbent on ANY drop in the true objective; count flat iters.
function post_iteration!(state::LiftedMixtureState, method::LiftedMixtureMethod, prob, θ, iter)
    state.no_improve = _track_incumbent!(state) ? 0 : state.no_improve + 1
    return nothing
end

# Non-monotone, patience-tolerant termination (the lift's stopping criterion):
# leave-basin cap, then stop once the objective stops improving for `patience`
# iters (patience=1 ⇒ the monotone rule), then the step-norm floor.
"""
    StopWhenLeftBasin()

`(Terminated, LeftBasin)` once the true objective at the current iterate exceeds the seed's
(`state.cur_cost > state.seed_nll`): the step left the seed basin, and the arm returns its INCUMBENT (a success, the
owner's rulings of 2026-11-11).
"""
struct StopWhenLeftBasin <: StoppingCriterion end
@inline stop_reason(::StopWhenLeftBasin, state, method, prob, θ, θ_old, iter) =
    state.cur_cost > state.seed_nll ? (ReturnCode.Terminated, LeftBasin) : CONTINUE
@inline VgtkEstimation.iterations_without_improvement(state::LiftedMixtureState) = state.no_improve
stopping_criterion(method::LiftedMixtureMethod) =
    StopWhenLeftBasin() | StopWhenNoImprovement(method.patience, 2) | StopWhenIncrementSmall()
current_cost(state::LiftedMixtureState) = state.cur_cost

# RANSAC LO dispatch — EssentialProblem specialization (VisualGeometryToolkitCore's
# contract refuses other problem types). Builds the seed partition's posterior
# state for the data-driven scale ŝ² and ν, then runs `BlockCoordinateDescent`.
function locally_optimize!(
        L::LoBuffers, lo::StuTuHQTabulated, problem::EssentialProblem,
        model::EssentialMat, cs::ConsensusSet, buf::ScoreBuffers, scoring
    )
    alg = BlockCoordinateDescent(LiftedMixtureMethod(lo.μ, lo.patience, lo.lut_points, lo.γ); likelihood = LiftedMixtureLikelihood())
    return solve!(lo_cache!(L, RefineProblem(ScoredProblem(problem, cs, buf, scoring, L.refine), model), alg;
                            stops = StopAfterIteration(lo.max_iter)))
end

# =============================================================================
# StuTuRegemm — ReGeMM (Zach & Le, ECCV 2020, §6.1) for the mixture loss
# =============================================================================
#
# The monotone, convergent counterpart of the joint lift, following the
# robust-estimation scheme of Zach & Le §6.1. Same mixture objective `L` and `κ²`
# table, but instead of one coupled (θ,z) Newton step it ALTERNATES, inferring the
# latent weights only inexactly via graduated non-convexity from the smooth init:
#   • initialize the weights all-inlier (u≡1, the smooth/convex end);
#   • each round set u_i = ω(r_i/σ) — the touching weight at an INFLATED scale σ≥1
#     (σ large ⇒ smooth/high weights, σ=1 ⇒ exact touching), with σ chosen by
#     bisection as the largest value still meeting the diminishing-gap criterion
#     J(θ,uⁿᵉʷ) ≤ η·J(θ) + (1−η)·J(θ,uᵒˡᵈ),  with J(θ)=minₚ J(θ,u)=lifted@touching;
#   • then minimize the lifted bound over the pose for the graduated weights —
#     the weighted-Sampson refit `refine!` (Alg. 1, line 3's argmin).
# σ anneals toward 1 as the gap tightens, so this is weight-space GNC run from the
# *smooth* init — the inflated-scale weights keep the early θ-updates from fitting
# outliers, which is why no residual/touching init is needed. `EssentialProblem`
# only. (Zach & Le report this favorable vs the joint HQ lift on bundle adjustment
# with a truncated-quadratic loss; on 2-view essential the joint lift is better.)

# One point's lifted upper-bound term ½(w·r² + κ²(w)) — the summand of every
# ReGeMM cost below.
@inline _mix_lifted_term(tab::TabulatedLift, w, r2) = 0.5 * (w * r2 + lift_conjugate(tab, w))

# The touching weight at the inflated scale σ (σ² = 1: exact touching), clamped
# to the table's raw-weight window.
@inline _touching_weight(m::StudentTMixture, r2, σ2, wlo, whi) =
    clamp(posterior_weight(m, r2 / σ2), wlo, whi)

# Lifted upper-bound cost ½Σ(wᵢrᵢ² + κ²(wᵢ)) — the ReGeMM `J(θ,w)`.
function _mix_lifted_cost(r, w, tab::TabulatedLift, n::Int)
    c = 0.0
    @inbounds for i in 1:n
        c += _mix_lifted_term(tab, w[i], r[i]^2)
    end
    return c
end

# The same cost at the touching weights of scale σ² — `J(θ) = min_w J(θ, w)`
# at σ² = 1, the graduated bound above it.
function _mix_touching_cost(r, m::StudentTMixture, tab::TabulatedLift, n::Int, σ2, wlo, whi)
    c = 0.0
    @inbounds for i in 1:n
        c += _mix_lifted_term(tab, _touching_weight(m, r[i]^2, σ2, wlo, whi), r[i]^2)
    end
    return c
end

# ReGeMM as an `AbstractBlockCoordinateMethod` — the monotone, alternating
# baseline: `update_model!` is one σ-graduation (bisection to the diminishing-gap σ)
# + the pose refit for the graduated weights; the ECM (ŝ²,π) is the likelihood's
# `update_nuisance!`, the κ² re-tabulation its `update_weights!`. Weights `w`
# persist across rounds (u⁽⁰⁾=1 smooth init). Runs the full round budget
# (no stopping criterion of its own: VGC's default `StopNever`), best-tracking
# the true mixture NLL. The method is configuration (η, the table's size); the run's state holds the provider, the
# ECM state, the κ² table and the graduated weights.
struct LiftedReGeMMMethod <: AbstractLiftMethod
    η::Float64
    lut_points::Int
end

# `cur_cost` is the TRUE mixture NLL at `θ`, the best-tracked objective.
mutable struct LiftedReGeMMState{M, P}
    θ::M
    cur_cost::Float64
    best::Attributed{M, @NamedTuple{cost::Float64}}
    prov::P
    n::Int
    pws::PosteriorWeightState       # the ECM state: ν (fixed), ŝ², π and E-step buffers
    table::TabulatedLift
    w::Vector{Float64}              # the graduated weights (length n)
end

# The policy is configuration: its scale interface (SelfScaling: the ECM (ŝ², π) per round; ConsensusAnchored:
# held at the consensus set's); the ECM state and the table it moves are the run's state's.
struct LiftedReGeMMLikelihood <: NormalizedWeightPolicy
    scale_interface::Union{SelfScaling, ConsensusAnchored}
end

# Both mixture arms: the TRUE mixture NLL is the tracked objective (the
# residuals block, `update_residuals!` on `AbstractLiftMethod`), and the ECM on
# (ŝ², π) from the current residuals is the nuisance block — unless the ReGeMM
# arm freezes the scale (the fixed-scale consistent refiner).
const _MixtureLiftMethod = Union{LiftedMixtureMethod, LiftedReGeMMMethod}
const _MixtureLiftState = Union{LiftedMixtureState, LiftedReGeMMState}
_lift_objective(state, ::_MixtureLiftMethod, r) = mixture_nll(state.pws, r, state.n)
_adapts_scale(::LiftedMixtureLikelihood) = true
_adapts_scale(lh::LiftedReGeMMLikelihood) = lh.scale_interface isa SelfScaling
function update_nuisance!(s::_MixtureLiftState, lh::Union{LiftedMixtureLikelihood, LiftedReGeMMLikelihood})
    if _adapts_scale(lh)   # one ECM cycle at fixed ν: Core's four updates in order
        square_distances!(sq_distances(s.pws), lift_residuals(s.prov), s.n)
        update_weights!(s.pws, s.n); update_scale!(s.pws, s.n); update_inlier_prior!(s.pws, s.n)
    end
    return nothing
end
update_weights!(s::LiftedReGeMMState, ::LiftedReGeMMLikelihood) = (tabulate!(s.table, StudentTMixture(s.pws)); nothing)
current_s2(::Union{LiftedMixtureLikelihood, LiftedReGeMMLikelihood}, s::_MixtureLiftState) = s_hat_sq(s.pws)   # the ECM ŝ² (VGC `Recorded`)

# The seed state: the ECM state at the consensus set (`_mixture_lift_setup!`), the table, then u⁽⁰⁾ and the shared
# mixture seed.
function init_state!(m::LiftedReGeMMMethod, prob::ScoredProblem{<:EssentialProblem}, model, _stops)
    pws = _empty_posterior()
    prov = _mixture_lift_setup!(pws, prob)
    θ₀ = lift_init(prov, model)
    state = LiftedReGeMMState{typeof(θ₀), typeof(prov)}(θ₀, NaN, Attributed(θ₀, (; cost = NaN)), prov, lift_size(prov), pws,
                                                        tabulated_lift(m.lut_points), Float64[])
    return _seed_lifted_regemm!(state, θ₀)
end
function init_state!(state::LiftedReGeMMState, m::LiftedReGeMMMethod, prob::ScoredProblem{<:EssentialProblem}, model, _stops)
    prov = _mixture_lift_setup!(state.pws, prob)
    state.prov = prov; state.n = lift_size(prov); state.table = tabulated_lift(m.lut_points)
    return _seed_lifted_regemm!(state, lift_init(prov, model))
end
function _seed_lifted_regemm!(state::LiftedReGeMMState, θ₀)
    prov = state.prov; n = state.n; pws = state.pws; tab = state.table
    w = resize!(state.w, n)
    # u⁽⁰⁾ = 1 (smooth/all-inlier): the top of the seed-parameter table.
    tabulate!(tab, StudentTMixture(pws))
    whi = last(lift_raw_window(tab))
    @inbounds for i in 1:n
        w[i] = whi
    end
    # The shared mixture seed (faithful to the standalone round-1 ordering).
    seed_nll = _seed_mixture!(prov, pws, tab, θ₀, n)
    state.θ = θ₀; state.cur_cost = seed_nll; state.best = Attributed(θ₀, (; cost = Float64(seed_nll)))
    return state
end

function update_model!(state::LiftedReGeMMState, method::LiftedReGeMMMethod, prob::ScoredProblem, θ)
    prov = state.prov; n = state.n; η = method.η; tab = state.table
    r = lift_residuals(prov); w = state.w
    m = StudentTMixture(state.pws)
    wlo, whi = lift_raw_window(tab)
    @inbounds for i in 1:n
        w[i] = clamp(w[i], wlo, whi)
    end
    # Gap targets: J(θ) = lifted@touching (σ=1), J(θ,wᵒˡᵈ) = current upper bound.
    Lo = _mix_touching_cost(r, m, tab, n, 1.0, wlo, whi)
    Uprev = _mix_lifted_cost(r, w, tab, n)
    target = η * Lo + (1 - η) * Uprev
    σlo, σhi = 1.0, 1.0e8                              # bisect the largest σ meeting the gap
    for _ in 1:40
        σm = sqrt(σlo * σhi)
        (_mix_touching_cost(r, m, tab, n, σm * σm, wlo, whi) <= target) ? (σlo = σm) : (σhi = σm)
    end
    σ2 = σlo * σlo
    @inbounds for i in 1:n
        w[i] = _touching_weight(m, r[i]^2, σ2, wlo, whi)
    end
    # Pose update: the weighted-Sampson refit minimizes the new bound J̄(·, u⁽ᵗ⁾)
    # over the pose — Alg. 1's line-3 argmin (Prop. 1's telescoping needs
    # J̄(θₜ,uₜ) ≤ J̄(θₜ₋₁,uₜ)). DESCENT acceptance is still checked, and a refit
    # that does not descend (or fails) leaves the pose; the weights still advance
    # the graduation. `r` is scratch after this point — the driver's
    # update_residuals! recomputes it from the accepted state.
    Jw_before = _mix_lifted_cost(r, w, tab, n)
    E = refine!(nothing, prob.problem, lift_model(prov, state.θ), w)   # the chart-LM refit's own workspace policy
    if E !== nothing
        θn = lift_init(prov, E)
        lift_refresh!(prov, θn)
        _mix_lifted_cost(r, w, tab, n) <= Jw_before + 1.0e-12 * abs(Jw_before) && (state.θ = θn)
    end
    return lift_model(prov, state.θ)
end

current_cost(state::LiftedReGeMMState) = state.cur_cost

# RANSAC LO dispatch — ReGeMM baseline.
function locally_optimize!(
        L::LoBuffers, lo::StuTuRegemm, problem::EssentialProblem,
        model::EssentialMat, cs::ConsensusSet, buf::ScoreBuffers, scoring
    )
    alg = BlockCoordinateDescent(LiftedReGeMMMethod(lo.η, lo.lut_points); likelihood = LiftedReGeMMLikelihood(lo.scale_interface))
    return solve!(lo_cache!(L, RefineProblem(ScoredProblem(problem, cs, buf, scoring, L.refine), model), alg;
                            stops = StopAfterIteration(lo.max_iter)))
end
