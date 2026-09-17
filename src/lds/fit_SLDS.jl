#=============================================================================
Switching LDS (SLDS)

Optional control inputs `ux` (dynamics, `Bₖ u`) and `uy` (observation, `Dₖ v`)
are shared across regimes; the active regime `zₜ` selects which per-regime
`Bₖ` / `Dₖ` multiplies them. `nothing` / zero-row matrices skip the terms.

    Sample:         rand(rng, slds, tsteps; ux, uy)

    Log-Likelihood: joint_loglikelihood!(ws, slds, x, y, w[, ux, uy])

    Gradient:       gradient!(ws, slds, x, y, w[, ux, uy])

    Hessian:        hessian!(ws, slds, x, y, w[, uy])

    Smooth:         smooth!(slds, fs, y, w; x_sample, rng, ux, uy)  # optional joint draw

    E-Step:         estep!(slds, tfs, fb_storage, dl, y, x_samples, slds_ws; ux, uy)

    M-Step:         mstep!(slds, tfs, fb_storage, dl, data, suf, sws; obs_seq, seq_ends)

    Fit:            fit!(slds, y; ux, uy, smoothing_iters, num_samples)

    Infer:          smooth(slds, y; ux, uy, smoothing_iters, tol)  # -> (; x, γ, elbo, p)

    ELBO:           elbo(slds, y; ux, uy) == loglikelihood(slds, y; ux, uy)
=============================================================================#

"""
    _make_slds_fb_storage(dl, seq_ends)

Allocate a single `HMMs.ForwardBackwardStorage` covering all trials. `seq_ends` is the
cumulative timestep index at which each trial ends (HMMs.jl convention). The fb_storage
buffers are sized at `K × sum(T_i)` and `dl.logL` is sized to match.
"""
function _make_slds_fb_storage(
    dl::SLDSDiscreteLayer{T}, seq_ends::AbstractVector{Int}
) where {T}
    total_T = last(seq_ends)
    #=
    HMMs.jl "observations" are just timestep indices into dl.logL; there is no
    control sequence. These are unrelated to the LDS ux / uy
    control-input kwargs.
    =#
    obs_seq = 1:total_T
    control_seq = fill(nothing, total_T)
    return HMMs.initialize_forward_backward(
        dl, obs_seq, control_seq; seq_ends=seq_ends, transition_marginals=true
    )
end

"""
    rand([rng,] slds, tsteps::Integer; ux=nothing, uy=nothing)
    rand([rng,] slds, tsteps_per_trial::AbstractVector{<:Integer}; ux=nothing, uy=nothing)

Sample from a Switching Linear Dynamical System.

- Scalar `tsteps`: returns one trial as `(z::Vector{Int}, x::Matrix, y::Matrix)`.
- Vector of per-trial lengths: returns `(z::Vector{Vector{Int}}, x::Vector{Matrix},
  y::Vector{Matrix})`. Trial lengths may differ.

Optional control inputs (shared across models; the active mode `zₜ` selects
which per-regime `Bₖ` / `Dₖ` multiplies them):
- `ux`: dynamics input consumed by `Bₖ` (`xₜ ~ N(Aₖ xₜ₋₁ + bₖ + Bₖ uₜ₋₁, Qₖ)`).
  Scalar form is an `(ux_dim, tsteps)` matrix; multi-trial is a vector of
  per-trial matrices.
- `uy`: observation input consumed by `Dₖ`. Same shape family as `ux`; required
  when the LDS carry a nonzero-column `D`. Supported for both Gaussian and
  Poisson emissions.
"""
function Random.rand(
    rng::AbstractRNG,
    slds::SLDS{T,S,O},
    tsteps::Integer;
    ux::Union{Nothing,AbstractMatrix{T}}=nothing,
    uy::Union{Nothing,AbstractMatrix{T}}=nothing,
) where {T<:Real,S<:AbstractStateModel,O<:AbstractObservationModel}
    lds1 = slds.LDSs[1]
    latent_dim = lds1.latent_dim
    obs_dim = lds1.obs_dim
    Ti = Int(tsteps)

    ux_trial = _check_ux(ux, lds1.ux_dim, Ti, "ux", T)
    uy_trial = _check_uy(uy, lds1.uy_dim, Ti, lds1.obs_model)

    z = Vector{Int}(undef, Ti)
    x = Matrix{T}(undef, latent_dim, Ti)
    y = Matrix{T}(undef, obs_dim, Ti)

    state_params = [_extract_state_params(lds.state_model) for lds in slds.LDSs]
    obs_params = [_extract_obs_params(lds.obs_model) for lds in slds.LDSs]

    _sample_slds_trial!(
        rng,
        z,
        x,
        y,
        slds.A,
        slds.πₖ,
        state_params,
        obs_params,
        lds1.obs_model,
        ux_trial,
        uy_trial,
    )

    return z, x, y
end

function Random.rand(
    rng::AbstractRNG,
    slds::SLDS{T,S,O},
    tsteps_per_trial::AbstractVector{<:Integer};
    ux::Union{Nothing,AbstractVector{<:AbstractMatrix{T}}}=nothing,
    uy::Union{Nothing,AbstractVector{<:AbstractMatrix{T}}}=nothing,
) where {T<:Real,S<:AbstractStateModel,O<:AbstractObservationModel}
    lds1 = slds.LDSs[1]
    latent_dim = lds1.latent_dim
    obs_dim = lds1.obs_dim
    ntrials = length(tsteps_per_trial)

    ux_seq = _normalize_multitrial_ux(ux, lds1.ux_dim, tsteps_per_trial, T, "ux")
    uy_seq = _normalize_multitrial_uy(uy, lds1.uy_dim, tsteps_per_trial, T, lds1.obs_model)

    z = Vector{Vector{Int}}(undef, ntrials)
    x = Vector{Matrix{T}}(undef, ntrials)
    y = Vector{Matrix{T}}(undef, ntrials)

    state_params = [_extract_state_params(lds.state_model) for lds in slds.LDSs]
    obs_params = [_extract_obs_params(lds.obs_model) for lds in slds.LDSs]

    for trial in 1:ntrials
        Ti = Int(tsteps_per_trial[trial])
        z[trial] = Vector{Int}(undef, Ti)
        x[trial] = Matrix{T}(undef, latent_dim, Ti)
        y[trial] = Matrix{T}(undef, obs_dim, Ti)
        _sample_slds_trial!(
            rng,
            z[trial],
            x[trial],
            y[trial],
            slds.A,
            slds.πₖ,
            state_params,
            obs_params,
            lds1.obs_model,
            ux_seq[trial],
            uy_seq[trial],
        )
    end

    return z, x, y
end

function Random.rand(slds::SLDS, tsteps::Integer; kwargs...)
    return rand(Random.default_rng(), slds, tsteps; kwargs...)
end

function Random.rand(slds::SLDS, tsteps_per_trial::AbstractVector{<:Integer}; kwargs...)
    return rand(Random.default_rng(), slds, tsteps_per_trial; kwargs...)
end

function _sample_slds_trial!(
    rng,
    z_trial,
    x_trial,
    y_trial,
    A,
    πₖ,
    state_params,
    obs_params,
    obs_model_type,
    ux_trial::AbstractMatrix,
    uy_trial::AbstractMatrix,
)
    tsteps = length(z_trial)
    K = size(A, 1)

    # Sample the discrete state sequence.
    z_trial[1] = rand(rng, Categorical(πₖ))
    for t in 2:tsteps
        z_trial[t] = rand(rng, Categorical(A[z_trial[t - 1], :]))
    end

    # Sample continuous states and observations given the discrete sequence.
    return _sample_continuous_given_discrete!(
        rng,
        x_trial,
        y_trial,
        z_trial,
        state_params,
        obs_params,
        obs_model_type,
        ux_trial,
        uy_trial,
    )
end

function _sample_continuous_given_discrete!(
    rng,
    x_trial,
    y_trial,
    z_trial,
    state_params,
    obs_params,
    obs_model_type::GaussianObservationModel,
    ux_trial::AbstractMatrix,
    uy_trial::AbstractMatrix,
)
    tsteps = length(z_trial)

    # Initial state and observation use the first regime.
    k1 = z_trial[1]
    x_trial[:, 1] = rand(rng, MvNormal(state_params[k1].x0, state_params[k1].P0))
    y_trial[:, 1] = rand(
        rng,
        MvNormal(
            obs_params[k1].C * x_trial[:, 1] +
            obs_params[k1].d +
            obs_params[k1].D * uy_trial[:, 1],
            obs_params[k1].R,
        ),
    )

    for t in 2:tsteps
        k_curr = z_trial[t]

        # x_t | x_{t-1}, z_t=k ~ N(A_k x_{t-1} + b_k + B_k u_{t-1}, Q_k)
        x_trial[:, t] = rand(
            rng,
            MvNormal(
                state_params[k_curr].A * x_trial[:, t - 1] +
                state_params[k_curr].b +
                state_params[k_curr].B * ux_trial[:, t - 1],
                state_params[k_curr].Q,
            ),
        )

        y_trial[:, t] = rand(
            rng,
            MvNormal(
                obs_params[k_curr].C * x_trial[:, t] +
                obs_params[k_curr].d +
                obs_params[k_curr].D * uy_trial[:, t],
                obs_params[k_curr].R,
            ),
        )
    end
end

function _sample_continuous_given_discrete!(
    rng,
    x_trial,
    y_trial,
    z_trial,
    state_params,
    obs_params,
    obs_model_type::PoissonObservationModel,
    ux_trial::AbstractMatrix,
    uy_trial::AbstractMatrix,
)
    tsteps = length(z_trial)

    # Initial state and observation use the first regime.
    k1 = z_trial[1]
    x_trial[:, 1] = rand(rng, MvNormal(state_params[k1].x0, state_params[k1].P0))
    y_trial[:, 1] =
        rand.(
            rng,
            Poisson.(
                exp.(
                    obs_params[k1].C * x_trial[:, 1] +
                    obs_params[k1].d +
                    obs_params[k1].D * uy_trial[:, 1],
                ),
            ),
        )

    for t in 2:tsteps
        k_curr = z_trial[t]

        x_trial[:, t] = rand(
            rng,
            MvNormal(
                state_params[k_curr].A * x_trial[:, t - 1] +
                state_params[k_curr].b +
                state_params[k_curr].B * ux_trial[:, t - 1],
                state_params[k_curr].Q,
            ),
        )

        y_trial[:, t] =
            rand.(
                rng,
                Poisson.(
                    exp.(
                        obs_params[k_curr].C * x_trial[:, t] +
                        obs_params[k_curr].d +
                        obs_params[k_curr].D * uy_trial[:, t],
                    ),
                ),
            )
    end
end

"""
    StatsAPI.fit!(dl::SLDSDiscreteLayer, fb_storage, obs_seq; seq_ends)

Update the discrete transition matrix `dl.A` and initial-state distribution `dl.πₖ`
in place from forward-backward statistics. Mirrors HiddenMarkovModels.jl's
`fit!(::HMM, ...)` pattern using the `ξ[t2]` scratch trick: for each sequence,
`ξ[t2]` is zero by FB convention so it doubles as an accumulator for `sum(ξ[t1:t2-1])`.

Skips fitting observation distributions because the SLDS discrete layer doesn't have
parametric obs distributions; per-state log-likelihoods are filled into `dl.logL`
upstream by the SLDS E-step.
"""
function StatsAPI.fit!(
    dl::SLDSDiscreteLayer{T},
    fb_storage::HMMs.ForwardBackwardStorage,
    obs_seq::AbstractVector;
    seq_ends::AbstractVector{Int},
) where {T<:Real}
    γ = fb_storage.γ
    ξ = fb_storage.ξ

    # Accumulate ξ[t1:t2-1] into ξ[t2] (zero by FB convention) for each trial.
    tforeach(eachindex(seq_ends)) do k
        # `local`: `t1`/`t2` are also assigned in the sequential loops below,
        # so sharing the bindings would box them (OhMyThreads rejects that).
        local t1, t2
        t1, t2 = HMMs.seq_limits(seq_ends, k)
        scratch = ξ[t2]
        fill!(scratch, zero(eltype(scratch)))
        for t in t1:(t2 - 1)
            scratch .+= ξ[t]
        end
    end

    fill!(dl.πₖ, zero(eltype(dl.πₖ)))
    fill!(dl.A, zero(eltype(dl.A)))
    for k in eachindex(seq_ends)
        t1, t2 = HMMs.seq_limits(seq_ends, k)
        dl.πₖ .+= view(γ, :, t1)
        dl.A .+= ξ[t2]
    end

    dl.πₖ ./= sum(dl.πₖ)
    for i in axes(dl.A, 1)
        s = sum(view(dl.A, i, :))
        if s > zero(T)
            dl.A[i, :] ./= s
        end
    end

    return nothing
end

"""
    joint_loglikelihood!(ws, slds, x, y, w[, ux, uy])

Weighted complete-data log-likelihood for the SLDS. Returns a vector of
per-timestep log-likelihoods.
"""
function joint_loglikelihood!(
    ws::SLDSSmoothWorkspace{T},
    slds::SLDS{T},
    x::AbstractMatrix{T},
    y::AbstractMatrix{T},
    w::AbstractMatrix{T},   # K × T responsibilities/weights
    ux::Union{Nothing,AbstractMatrix}=nothing,
    uy::Union{Nothing,AbstractMatrix}=nothing,
) where {T<:Real}
    Tsteps = size(y, 2)

    # Workspace ll_vec may be sized for a longer trial; only touch the active prefix.
    ll_vec = ws.opt.ll_vec
    @views fill!(ll_vec[1:Tsteps], zero(T))

    K = length(slds.LDSs)
    for k in 1:K
        joint_loglikelihood!(
            view(ws.ll_tmp, 1:Tsteps), ws, ws.consts[k], slds.LDSs[k], x, y, ux, uy
        )
        for t in 1:Tsteps
            ll_vec[t] += w[k, t] * ws.ll_tmp[t]
        end
    end

    return view(ll_vec, 1:Tsteps)
end

"""
    gradient!(ws, slds, x, y, w[, ux, uy])

In-place SLDS gradient: each component's complete-data gradient is scaled
per-timestep by the responsibility `w[k, t]` and accumulated. Writes into
`ws.opt.grad_buf` and returns it.
"""
function gradient!(
    ws::SLDSSmoothWorkspace{T},
    slds::SLDS{T},
    x::AbstractMatrix{T},
    y::AbstractMatrix{T},
    w::AbstractMatrix{T},
    ux::Union{Nothing,AbstractMatrix}=nothing,
    uy::Union{Nothing,AbstractMatrix}=nothing,
) where {T<:Real}
    latent_dim, Tsteps = size(x)
    K = length(slds.LDSs)

    grad = ws.opt.grad_buf
    fill!(grad, zero(T))

    dxt = ws.opt.dxt
    dxt_next = ws.opt.dxt_next
    obs_buf = ws.opt.dyt
    tmp1 = ws.opt.tmp1
    tmp2 = ws.opt.tmp2
    tmp3 = ws.opt.tmp3

    @views for k in 1:K
        lds_k = slds.LDSs[k]
        cc = ws.consts[k]

        x0 = lds_k.state_model.x0

        A_inv_Q = cc.A_inv_Q          # A'Q^{-1}
        neg_Q_inv = cc.xt_given_xt_1  # -Q^{-1}
        neg_P0_inv = cc.x_t           # -P0^{-1}

        # t = 1: emission + prior, both weighted by w[k,1]
        observation_gradient!(tmp1, cc, obs_buf, lds_k, x, y, 1, uy)
        @. dxt = x[:, 1] - x0
        mul!(tmp3, neg_P0_inv, dxt)
        α = w[k, 1]
        @. grad[:, 1] += α * (tmp1 + tmp3)

        Tsteps == 1 && continue

        # Outgoing dynamics term comes from the factor at time 2, weighted by w[k,2]
        _transition_residual!(dxt_next, lds_k, x, 2, ux)
        mul!(tmp2, A_inv_Q, dxt_next)
        @. grad[:, 1] += w[k, 2] * tmp2

        # 2 .. T-1: emission + incoming factor at t (w[k,t]),
        # outgoing factor at t+1 (w[k,t+1])
        for t in 2:(Tsteps - 1)
            observation_gradient!(tmp1, cc, obs_buf, lds_k, x, y, t, uy)
            _transition_residual!(dxt, lds_k, x, t, ux)
            mul!(tmp3, neg_Q_inv, dxt)
            α = w[k, t]
            @. grad[:, t] += α * (tmp1 + tmp3)

            _transition_residual!(dxt_next, lds_k, x, t + 1, ux)
            mul!(tmp2, A_inv_Q, dxt_next)
            @. grad[:, t] += w[k, t + 1] * tmp2
        end

        # t = T: emission + incoming factor at T, weighted by w[k,T]
        observation_gradient!(tmp1, cc, obs_buf, lds_k, x, y, Tsteps, uy)
        _transition_residual!(dxt, lds_k, x, Tsteps, ux)
        mul!(tmp3, neg_Q_inv, dxt)
        α = w[k, Tsteps]
        @. grad[:, Tsteps] += α * (tmp1 + tmp3)
    end

    return grad
end

"""
    hessian!(ws, slds, x, y, w)

Fill the weighted Hessian blocks for the Laplace/Newton step over `x₁:T`.
The factor coupling `(x[t-1], x[t])` is weighted by `w[k, t]`. Observation
inputs affect the Poisson curvature through its rate but not the state blocks.
"""
function hessian!(
    ws::SLDSSmoothWorkspace{T},
    slds::SLDS{T},
    x::AbstractMatrix{T},
    y::AbstractMatrix{T},
    w::AbstractMatrix{T},
    uy::Union{Nothing,AbstractMatrix}=nothing,
) where {T<:Real}
    Tsteps = size(x, 2)
    K = length(slds.LDSs)

    H_diag = ws.btd.H_diag
    H_sub = ws.btd.H_sub
    H_super = ws.btd.H_super

    for t in 1:Tsteps
        fill!(H_diag[t], zero(T))
    end
    for t in 1:(Tsteps - 1)
        fill!(H_sub[t], zero(T))
        fill!(H_super[t], zero(T))
    end

    # Poisson Hessians use both scratch vectors; Gaussian Hessians ignore them.
    z = ws.opt.dyt
    λ = ws.opt.temp_dy

    @views for k in 1:K
        lds_k = slds.LDSs[k]
        cc = ws.consts[k]

        # Cached state-model templates for regime k
        neg_Q_inv = cc.xt_given_xt_1    # -Q^{-1}
        neg_AtQinvA = cc.xt1_given_xt     # -A'Q^{-1}A
        neg_P0_inv = cc.x_t              # -P0^{-1}
        sub_entry = cc.H_sub_entry      #  Q^{-1}A
        super_entry = cc.H_super_entry    # (Q^{-1}A)'

        if Tsteps == 1
            α = w[k, 1]
            @. H_diag[1] += α * neg_P0_inv
            observation_hessian!(H_diag[1], cc, z, λ, lds_k, x, y, 1, α, uy)
            continue
        end

        # Dynamics factor at time t couples (x_{t-1}, x_t), weighted by w[k,t].
        # Off-diagonal blocks between t-1 and t therefore use w[k,t].
        for t in 2:Tsteps
            α = w[k, t]
            @. H_sub[t - 1] += α * sub_entry
            @. H_super[t - 1] += α * super_entry
        end

        # Diagonal state-model contributions:
        # - At t=1: prior term weighted by w[k,1], plus "previous-role" from factor at t=2 weighted by w[k,2]
        @. H_diag[1] += w[k, 1] * neg_P0_inv
        @. H_diag[1] += w[k, 2] * neg_AtQinvA

        # - For 2..T-1: current-role from factor at t (neg_Q_inv) weighted by w[k,t]
        #               previous-role from factor at t+1 (neg_AtQinvA) weighted by w[k,t+1]
        for t in 2:(Tsteps - 1)
            @. H_diag[t] += w[k, t] * neg_Q_inv
            @. H_diag[t] += w[k, t + 1] * neg_AtQinvA
        end

        # - At t=T: current-role from factor at T weighted by w[k,T]
        @. H_diag[Tsteps] += w[k, Tsteps] * neg_Q_inv

        #=
        Emission curvature contributions, weighted by w[k,t]. Shared kernel;
        dispatches on the observation model (Gaussian: cached -C'R⁻¹C,
        Poisson: -C' diag(λ_t) C with λ_t = exp(C x_t + d)).
        =#
        for t in 1:Tsteps
            observation_hessian!(H_diag[t], cc, z, λ, lds_k, x, y, t, w[k, t], uy)
        end
    end

    for t in 1:Tsteps
        Symmetrize!(H_diag[t])
    end

    return nothing
end

function smooth!(
    slds::SLDS{T},
    fs::FilterSmooth{T},
    y::AbstractMatrix{T},
    w::AbstractMatrix{T};
    ws::Union{Nothing,SLDSSmoothWorkspace{T}}=nothing,
    max_iter::Int=20,
    tol::T=T(1e-6),
    linesearch::Union{Nothing,AbstractLineSearch}=BackTrackingLS{T}(),
    x_sample::Union{Nothing,AbstractArray{T,3}}=nothing,
    rng::AbstractRNG=Random.default_rng(),
    ux::Union{Nothing,AbstractMatrix{T}}=nothing,
    uy::Union{Nothing,AbstractMatrix{T}}=nothing,
) where {T<:Real}
    latent_dim = slds.LDSs[1].latent_dim
    tsteps = size(y, 2)
    n_active = latent_dim * tsteps

    ws === nothing && (ws = SLDSSmoothWorkspace(T, slds, tsteps))
    btd = ws.btd

    x = fs.x_smooth

    #=
    Warm-start the Newton iteration from the previous EM iteration's smoothed
    mean. If the smoothed mean is all zeros, use the first LDS's prior mean.
    =#
    if all(iszero, x)
        x .= slds.LDSs[1].state_model.x0
    end

    # Active-length views into (possibly) oversized workspace buffers.
    g = view(ws.opt.grad_buf, :, 1:tsteps)
    p = reshape(view(ws.opt.X0, 1:n_active), latent_dim, tsteps)
    neg_diag_v = view(btd.neg_diag, 1:tsteps)
    neg_sub_v = view(btd.neg_sub, 1:(tsteps - 1))
    neg_super_v = view(btd.neg_super, 1:(tsteps - 1))

    ϕ!() = begin
        ll = joint_loglikelihood!(ws, slds, x, y, w, ux, uy)
        return sum(ll)
    end

    compute_grad! = (gcur, xcur) -> begin
        gradient!(ws, slds, xcur, y, w, ux, uy)
        copyto!(gcur, view(ws.opt.grad_buf, :, 1:tsteps))
        return nothing
    end

    build_hess! = (xcur) -> begin
        hessian!(ws, slds, xcur, y, w, uy)
        _negate_blocks!(btd, tsteps)
        return nothing
    end

    solve_dir! =
        (pcur, gcur) -> begin
            gvec = vec(gcur)
            pvec = vec(pcur)
            copyto!(pvec, gvec)
            # SPD path (negated Hessian at MAP).
            block_tridiagonal_solve_spd!(
                pvec, neg_sub_v, neg_diag_v, neg_super_v, gvec, btd
            )
            return nothing
        end

    newton_smooth!(
        Val(:max),
        x,
        g,
        p,
        compute_grad!,
        build_hess!,
        solve_dir!,
        ϕ!,
        linesearch;
        max_iter=max_iter,
        tol=tol,
    )

    # Posterior covariance at the MAP under the Laplace approximation.
    hessian!(ws, slds, x, y, w, uy)
    _negate_blocks!(btd, tsteps)

    logdet_precision = block_tridiagonal_inverse_logdet!(
        fs.p_smooth, fs.p_smooth_tt1, neg_sub_v, neg_diag_v, neg_super_v, btd
    )

    fs.entropy = gaussian_entropy_from_logdet(logdet_precision, n_active)

    # Draw before `btd` loses the precision factorization. Reusing `X0`
    # preserves the previous RNG stream for one sample.
    if x_sample !== nothing
        z = view(ws.opt.X0, 1:n_active)
        for s in axes(x_sample, 3)
            randn!(rng, z)
            block_tridiagonal_sample!(z, btd, tsteps)
            @views x_sample[:, :, s] .= fs.x_smooth .+ reshape(z, latent_dim, tsteps)
        end
    end

    @views for t in 1:tsteps
        Symmetrize!(fs.p_smooth[:, :, t])
    end

    return fs
end

"""
    smooth(slds, y, w; ux=nothing, uy=nothing)

Smooth a single trial under **given** discrete responsibilities `w` (`K × T`), without
inferring them. Returns `(x_smooth, p_smooth)`. To infer the responsibilities as well,
call [`smooth(slds, y)`](@ref) with no `w`.
"""
function smooth(
    slds::SLDS,
    y::AbstractMatrix{T},
    w::AbstractMatrix{T};
    ux::Union{Nothing,AbstractMatrix{T}}=nothing,
    uy::Union{Nothing,AbstractMatrix{T}}=nothing,
) where {T<:Real}
    lds1 = slds.LDSs[1]
    tsteps = size(y, 2)
    K = length(slds.LDSs)

    # Check `w` once before the repeated smoothing calls.
    size(w) == (K, tsteps) ||
        throw(DimensionMismatchError("w (responsibilities)", (K, tsteps), size(w)))
    for t in 1:tsteps
        col_sum = sum(view(w, :, t))
        isapprox(col_sum, one(T); atol=sqrt(eps(T))) || throw(
            ArgumentError(
                "responsibilities `w` must sum to 1 over the K regimes; " *
                "column $t sums to $col_sum",
            ),
        )
    end

    ux_m = _check_ux(ux, lds1.ux_dim, tsteps, "ux", T)
    uy_m = _check_uy(uy, lds1.uy_dim, tsteps, lds1.obs_model)
    fs = initialize_FilterSmooth(lds1, tsteps)::FilterSmooth{T}
    smooth!(slds, fs, y, w; ux=ux_m, uy=uy_m)
    return fs.x_smooth, fs.p_smooth
end

"""
    smooth(slds, y; ux=nothing, uy=nothing, smoothing_iters=1, tol=1e-6,
           return_cov=false, progress=false)

Infer the continuous states, discrete responsibilities `γₜ(k) = q(zₜ = k)`,
and ELBO of a fitted `SLDS` with its parameters held fixed.

One discrete↔continuous alternation runs by default. Raise `smoothing_iters` to
alternate until `γ` converges.

Unlike [`fit!`](@ref)'s E-step, the discrete update takes no draws from `q(x)`:
it expands `E_q(x)[log p]` about the smoothed mean and adds the second-order
term `½ tr(H Σ)`, so repeated calls are deterministic. For Gaussian emissions
that expansion is exact and both updates ascend the same bound, so the returned
ELBO increases monotonically in `smoothing_iters` up to roundoff; for Poisson
emissions it is second-order and small excursions remain.

# Keywords
- `smoothing_iters::Int=1`: maximum discrete↔continuous alternations.
- `tol::Real=1e-6`: stop once `max|Δγ| < tol`; ignored when `smoothing_iters == 1`.
  `tol=0` runs exactly `smoothing_iters` alternations with no stopping test.
- `return_cov::Bool=false`: include the smoothed covariances.
- `progress::Bool=false`: show a progress bar.

# Returns
A `NamedTuple` `(; x, γ, elbo, p)`. For a single-trial matrix `y`, `x` is
`latent_dim × T`, `γ` is `K × T`, and `p` is `latent_dim × latent_dim × T`; for a 3-D
array or a vector of matrices, each is a `Vector` with one entry per trial. `elbo` is
always a scalar, and `p` is `nothing` unless `return_cov=true`.
"""
function smooth(
    slds::SLDS{T,S,O},
    y::Observations{T};
    ux=nothing,
    uy=nothing,
    smoothing_iters::Int=1,
    tol::Real=1e-6,
    return_cov::Bool=false,
    progress::Bool=false,
) where {T<:Real,S<:AbstractStateModel,O<:AbstractObservationModel}
    # `Data` validates shapes and canonicalizes the observation/input forms.
    # Regime dimensions are uniform, so checking against LDSs[1] covers all regimes.
    data = Data(slds.LDSs[1], y; ux=ux, uy=uy)
    y_seq, ux_seq, uy_seq = data.y, data.ux, data.uy

    K = length(slds.LDSs)
    ntrials = length(y_seq)
    seq_ends = cumsum(data.tsteps)

    tfs = initialize_FilterSmooth(slds.LDSs[1], data.tsteps)::TrialFilterSmooth{T}
    dl = SLDSDiscreteLayer(slds.A, slds.πₖ, zeros(T, K, last(seq_ends)))
    fb_storage = _make_slds_fb_storage(dl, seq_ends)
    obs_seq = collect(1:last(seq_ends))
    control_seq = fill(nothing, last(seq_ends))
    slds_ws = SLDSSmoothWorkspace(T, slds, maximum(data.tsteps))

    # No M-step runs, so the cached per-regime constants remain valid.
    _vem_warmstart!(slds, tfs, y_seq, slds_ws; ux_seq=ux_seq, uy_seq=uy_seq)

    prog = if progress
        Progress(smoothing_iters; desc="Smoothing SLDS...", barlen=50, showspeed=true)
    else
        nothing
    end

    _, converged = _vem_alternate!(
        slds,
        tfs,
        fb_storage,
        dl,
        y_seq,
        slds_ws;
        obs_seq=obs_seq,
        control_seq=control_seq,
        seq_ends=seq_ends,
        ux_seq=ux_seq,
        uy_seq=uy_seq,
        smoothing_iters=smoothing_iters,
        tol=T(tol),
        prog=prog,
    )
    prog !== nothing && finish!(prog)

    # A single requested alternation cannot converge because `γ_prev` starts at `Inf`.
    if tol > 0 && !converged && smoothing_iters > 1
        @warn "SLDS smoothing did not converge" smoothing_iters tol
    end

    total_elbo = elbo!(
        slds, tfs, fb_storage, y_seq, slds_ws; seq_ends=seq_ends, ux=ux_seq, uy=uy_seq
    )

    γ_trials = Vector{Matrix{T}}(undef, ntrials)
    x_trials = Vector{Matrix{T}}(undef, ntrials)
    p_trials = return_cov ? Vector{Array{T,3}}(undef, ntrials) : nothing
    for trial in 1:ntrials
        t1, t2 = HMMs.seq_limits(seq_ends, trial)
        γ_trials[trial] = copy(view(fb_storage.γ, :, t1:t2))
        x_trials[trial] = copy(tfs[trial].x_smooth)
        return_cov && (p_trials[trial] = copy(tfs[trial].p_smooth))
    end

    return _collect_slds_smooth_output(x_trials, γ_trials, p_trials, total_elbo, y)
end

# Match the return shape to the observation container, as `smooth(::LDS, ...)` does.
function _collect_slds_smooth_output(x, γ, p, total_elbo, ::AbstractMatrix)
    return (; x=x[1], γ=γ[1], elbo=total_elbo, p=(p === nothing ? nothing : p[1]))
end

function _collect_slds_smooth_output(x, γ, p, total_elbo, _)
    return (; x=x, γ=γ, elbo=total_elbo, p=p)
end

# Smooth once at `γ ≡ 1/K` to initialize the continuous trajectory.
function _vem_warmstart!(
    slds::SLDS{T},
    tfs::TrialFilterSmooth{T},
    y_seq::AbstractVector{<:AbstractMatrix{T}},
    slds_ws::SLDSSmoothWorkspace{T};
    ux_seq,
    uy_seq,
    x_samples::Union{Nothing,AbstractVector{<:AbstractArray{T,3}}}=nothing,
    rng::AbstractRNG=Random.default_rng(),
) where {T<:Real}
    K = length(slds.LDSs)
    for trial in eachindex(y_seq)
        w_uniform = fill(one(T) / K, K, size(y_seq[trial], 2))
        smooth!(
            slds,
            tfs[trial],
            y_seq[trial],
            w_uniform;
            ws=slds_ws,
            x_sample=(x_samples === nothing ? nothing : x_samples[trial]),
            rng=rng,
            ux=ux_seq[trial],
            uy=uy_seq[trial],
        )
    end
    return nothing
end

"""
    _add_cov_correction!(ll, ws, cc, lds_k, x, y, fs[, uy])

Add the second-order term that turns a plug-in per-timestep log-likelihood into
`E_q(x)[log p_k(y_t, x_t | x_{t-1})]`, in place on `ll`.

For a factor Hessian `H^{(k,t)}` and smoothed covariance `Σ`, the correction is
`½ tr(H^{(k,t)} Σ)`. Summing it against `γ` reproduces the covariance term
in [`elbo!`](@ref). The expansion is exact for Gaussian emissions and
second-order for Poisson emissions.

Uses the same factor-at-`t` convention as `joint_loglikelihood!` and `hessian!`:
`ll[t]` covers the emission at `t` plus the dynamics factor coupling
`(x_{t-1}, x_t)`, or the prior at `t == 1`. The covariances in `fs` must
correspond to `x`.

Overwrites `ws.H_obs` and the emission scratch in `ws.opt`.
"""
function _add_cov_correction!(
    ll::AbstractVector{T},
    ws::SLDSSmoothWorkspace{T},
    cc::SmoothConstants{T},
    lds_k::LinearDynamicalSystem{T},
    x::AbstractMatrix{T},
    y::AbstractMatrix{T},
    fs::FilterSmooth{T},
    uy::Union{Nothing,AbstractMatrix}=nothing,
) where {T<:Real}
    Tsteps = size(y, 2)

    # Cached state-model templates for regime k, matching `hessian!`.
    neg_Q_inv = cc.xt_given_xt_1     # -Q⁻¹
    neg_AtQinvA = cc.xt1_given_xt    # -A'Q⁻¹A
    neg_P0_inv = cc.x_t              # -P0⁻¹
    sub_entry = cc.H_sub_entry       #  Q⁻¹A
    super_entry = cc.H_super_entry   # (Q⁻¹A)'

    H_obs = ws.H_obs
    # Poisson curvature uses both scratch vectors; Gaussian ignores them.
    z = ws.opt.dyt
    λ = ws.opt.temp_dy

    @views for t in 1:Tsteps
        Σ_tt = fs.p_smooth[:, :, t]

        # Use unit weight to get this regime's emission curvature alone.
        fill!(H_obs, zero(T))
        observation_hessian!(H_obs, cc, z, λ, lds_k, x, y, t, one(T), uy)
        corr = _tr_prod(H_obs, Σ_tt)

        if t == 1
            corr += _tr_prod(neg_P0_inv, Σ_tt)
        else
            # Sum both cross-covariance traces; do not assume exact block symmetry.
            Σ_ttm1 = fs.p_smooth_tt1[:, :, t]  # Cov(x_t, x_{t-1})
            corr += _tr_prod(neg_Q_inv, Σ_tt)
            corr += _tr_prod(neg_AtQinvA, fs.p_smooth[:, :, t - 1])
            corr += _tr_prod(super_entry, Σ_ttm1)
            corr += _tr_prod(sub_entry, transpose(Σ_ttm1))
        end

        ll[t] += T(0.5) * corr
    end

    return ll
end

"""
    _vem_alternate!(slds, tfs, fb_storage, dl, y_seq, slds_ws; smoothing_iters, tol, x_samples, ...)

Run `smoothing_iters` structured-variational E-step alternations:

1. score the current continuous trajectory under each regime,
2. update q(z) by forward-backward, and
3. update q(x) with the Laplace/Newton smoother.

When `x_samples` is `nothing`, scoring expands about the smoothed mean and adds
the covariance correction from `_add_cov_correction!`. Otherwise it averages
over stored draws and replaces them during step 3, as in [`fit!`](@ref); adding
the correction there would count the covariance twice.

The stored draws precede the latest M-step. This one-step lag disappears as the
parameter updates converge.

`tol == 0` runs exactly `smoothing_iters`; otherwise the loop stops when
`max|Δγ| < tol`.

Returns `(iters, converged)`.
"""
function _vem_alternate!(
    slds::SLDS{T},
    tfs::TrialFilterSmooth{T},
    fb_storage::HMMs.ForwardBackwardStorage,
    dl::SLDSDiscreteLayer{T},
    y_seq::AbstractVector{<:AbstractMatrix{T}},
    slds_ws::SLDSSmoothWorkspace{T};
    obs_seq::AbstractVector,
    control_seq::AbstractVector,
    seq_ends::AbstractVector{Int},
    ux_seq,
    uy_seq,
    smoothing_iters::Int,
    tol::T=zero(T),
    x_samples::Union{Nothing,AbstractVector{<:AbstractArray{T,3}}}=nothing,
    rng::AbstractRNG=Random.default_rng(),
    prog=nothing,
) where {T<:Real}
    smoothing_iters >= 1 ||
        throw(ArgumentError("smoothing_iters must be ≥ 1, got $smoothing_iters"))

    K = length(slds.LDSs)
    ntrials = length(y_seq)

    # Only allocate a snapshot when convergence is checked.
    γ_prev = tol > 0 ? fill(T(Inf), K, last(seq_ends)) : nothing
    converged = false
    iters = 0

    for iter in 1:smoothing_iters
        iters = iter

        # (1) Score the current continuous trajectory under each regime.
        for trial in 1:ntrials
            t1, t2 = HMMs.seq_limits(seq_ends, trial)
            Ts = t2 - t1 + 1
            y_t, ux_t, uy_t = y_seq[trial], ux_seq[trial], uy_seq[trial]

            #=
            The two paths are split rather than sharing an `x_src` variable so
            each stays type-stable: a `Matrix`/`SubArray` union at this call
            site would make every kernel call a dynamic dispatch.
            =#
            if x_samples === nothing
                fs = tfs[trial]
                x_mean = fs.x_smooth
                for k in 1:K
                    llv = view(dl.logL, k, t1:t2)
                    joint_loglikelihood!(
                        llv,
                        slds_ws,
                        slds_ws.consts[k],
                        slds.LDSs[k],
                        x_mean,
                        y_t,
                        ux_t,
                        uy_t,
                    )
                    _add_cov_correction!(
                        llv, slds_ws, slds_ws.consts[k], slds.LDSs[k], x_mean, y_t, fs, uy_t
                    )
                end
            else
                # Write the first draw to `dl.logL`, then use `ll_tmp` to
                # accumulate the rest.
                draws = x_samples[trial]
                nsamp = size(draws, 3)
                for k in 1:K
                    llv = view(dl.logL, k, t1:t2)
                    cc = slds_ws.consts[k]
                    lds_k = slds.LDSs[k]
                    joint_loglikelihood!(
                        llv, slds_ws, cc, lds_k, view(draws, :, :, 1), y_t, ux_t, uy_t
                    )
                    if nsamp > 1
                        acc = view(slds_ws.ll_tmp, 1:Ts)
                        for smp in 2:nsamp
                            joint_loglikelihood!(
                                acc,
                                slds_ws,
                                cc,
                                lds_k,
                                view(draws, :, :, smp),
                                y_t,
                                ux_t,
                                uy_t,
                            )
                            llv .+= acc
                        end
                        llv ./= nsamp
                    end
                end
            end
        end

        # (2) Update q(z).
        HMMs.forward_backward!(
            fb_storage,
            dl,
            obs_seq,
            control_seq;
            seq_ends=seq_ends,
            transition_marginals=true,
        )

        # (3) Update q(x) under the fresh γ, drawing the next sample on the way out.
        for trial in 1:ntrials
            t1, t2 = HMMs.seq_limits(seq_ends, trial)
            smooth!(
                slds,
                tfs[trial],
                y_seq[trial],
                view(fb_storage.γ, :, t1:t2);
                ws=slds_ws,
                x_sample=(x_samples === nothing ? nothing : x_samples[trial]),
                rng=rng,
                ux=ux_seq[trial],
                uy=uy_seq[trial],
            )
        end

        prog !== nothing && next!(prog)

        if γ_prev !== nothing
            # `γ_prev` starts at `Inf`, so the first pass cannot converge.
            Δγ = zero(T)
            for i in eachindex(fb_storage.γ)
                d = abs(fb_storage.γ[i] - γ_prev[i])
                d > Δγ && (Δγ = d)
            end
            if Δγ < tol
                converged = true
                break
            end
            copyto!(γ_prev, fb_storage.γ)
        end
    end

    return iters, converged
end

"""
    estep!(slds, tfs, fb_storage, dl, y, x_samples, slds_ws; rng, obs_seq, control_seq, seq_ends, smoothing_iters=1)

Monte-Carlo E-step for an SLDS. `x_samples[trial]` has shape
`latent_dim × T_trial × num_samples`.

`obs_seq`/`control_seq` are the HMMs.jl placeholder sequences built in `fit!` (timestep
indices / `nothing`s) — unrelated to the LDS control-input kwargs `ux`/`uy`, which are
per-trial vectors of input matrices.
"""
function estep!(
    slds::SLDS{T,S,O},
    tfs::TrialFilterSmooth{T},
    fb_storage::HMMs.ForwardBackwardStorage,
    dl::SLDSDiscreteLayer{T},
    y::AbstractVector{<:AbstractMatrix{T}},
    x_samples::AbstractVector{<:AbstractArray{T,3}},
    slds_ws::SLDSSmoothWorkspace{T};
    rng::AbstractRNG=Random.default_rng(),
    obs_seq::AbstractVector,
    control_seq::AbstractVector,
    seq_ends::AbstractVector{Int},
    ux::Union{Nothing,AbstractVector{<:AbstractMatrix{T}}}=nothing,
    uy::Union{Nothing,AbstractVector{<:AbstractMatrix{T}}}=nothing,
    smoothing_iters::Int=1,
) where {T<:Real,S<:AbstractStateModel,O<:AbstractObservationModel}
    _vem_alternate!(
        slds,
        tfs,
        fb_storage,
        dl,
        y,
        slds_ws;
        obs_seq=obs_seq,
        control_seq=control_seq,
        seq_ends=seq_ends,
        ux_seq=_input_seq(ux, y),
        uy_seq=_input_seq(uy, y),
        smoothing_iters=smoothing_iters,
        x_samples=x_samples,
        rng=rng,
    )
    return nothing
end

# `estep!` accepts `nothing` for absent inputs; `_vem_alternate!` indexes per trial.
_input_seq(::Nothing, y) = fill(nothing, length(y))
_input_seq(u, y) = u

# tr(A·B) without forming the product: Σ_ij A[i,j]·B[j,i].
@inline function _tr_prod(A::AbstractMatrix, B::AbstractMatrix)
    acc = zero(promote_type(eltype(A), eltype(B)))
    for j in axes(A, 2), i in axes(A, 1)
        acc += A[i, j] * B[j, i]
    end
    return acc
end

"""
    _slds_prior_logdensity(slds)

Sum the per-regime prior contributions included in the M-step objective. This
keeps the reported ELBO consistent with MAP fitting.
"""
function _slds_prior_logdensity(slds::SLDS{T}) where {T<:Real}
    prior_term = zero(T)
    for lds in slds.LDSs
        sm = lds.state_model
        om = lds.obs_model
        D = lds.latent_dim

        #=
        Via the `_*_prior` accessors rather than the fields directly: regimes may be
        structured state models (`Somata.OscillatorStateModel` and friends), which
        declare no IW/MN priors at all and would throw a `FieldError` here. Those
        models carry their own scalar priors, contributed by `_state_logprior`.
        =#
        q_prior = _q_prior(sm)
        if q_prior !== nothing
            prior_term += iw_logprior_term(sm.Q, q_prior)
        end
        p0_prior = _p0_prior(sm)
        if p0_prior !== nothing
            prior_term += iw_logprior_term(sm.P0, p0_prior)
        end
        x0_prior = _x0_prior(sm)
        if x0_prior !== nothing
            prior_term += mn_logprior_term(reshape(sm.x0, :, 1), sm.P0, x0_prior)
        end
        ab_prior = _ab_prior(sm)
        if ab_prior !== nothing
            ux_dim = lds.ux_dim
            W_ab = Matrix{T}(undef, D, D + 1 + ux_dim)
            @views W_ab[:, 1:D] .= sm.A
            @views W_ab[:, D + 1] .= sm.b
            ux_dim > 0 && (@views W_ab[:, (D + 2):end] .= sm.B)
            prior_term += mn_logprior_term(W_ab, sm.Q, ab_prior)
        end

        if om isa GaussianObservationModel{T}
            if om.R_prior !== nothing
                prior_term += iw_logprior_term(om.R, om.R_prior)
            end
            if om.CD_prior !== nothing
                uy_dim = lds.uy_dim
                W_cd = Matrix{T}(undef, lds.obs_dim, D + 1 + uy_dim)
                @views W_cd[:, 1:D] .= om.C
                @views W_cd[:, D + 1] .= om.d
                uy_dim > 0 && (@views W_cd[:, (D + 2):end] .= om.D)
                prior_term += mn_logprior_term(W_cd, om.R, om.CD_prior)
            end
        elseif om isa PoissonObservationModel{T}
            if om.CD_prior !== nothing
                W_cd = Matrix{T}(undef, lds.obs_dim, D + 1)
                @views W_cd[:, 1:D] .= om.C
                @views W_cd[:, D + 1] .= om.d
                Wm = W_cd .- om.CD_prior.M₀
                prior_term -= T(0.5) * sum(Wm .* (Wm * om.CD_prior.Λ))
            end
        end
    end
    return prior_term
end

"""
    elbo!(slds, tfs, fb_storage, y, slds_ws; seq_ends)

Evidence lower bound for the SLDS at the current variational posteriors —
q(x) the per-trial joint Gaussian from the Laplace smoother, q(z) the
forward-backward chain posterior:

    ELBO = E_q[log p(y, x | z)] + E_q[log p(z)] + H[q(x)] + H[q(z)] + log p(θ)

- `E_q[log p(y, x | z)]` is the responsibility-weighted log-density at the
  posterior mean plus the covariance correction `½ tr(H Σ)`, where `H` is the
  weighted Hessian over `x₁:T` and `Σ` the block-tridiagonal posterior
  covariance. Exact for Gaussian emissions (the weighted log-density is
  quadratic in `x`); the standard second-order/Laplace approximation for
  Poisson. `_add_cov_correction!` applies the same term per regime and timestep
  during the deterministic discrete update.
- `E_q[log p(z)]` uses the FB marginals `γ` (initial) and pairwise `ξ`
  (transitions).
- `H[q(z)]` is the Markov-chain entropy of the FB posterior,
  `−Σ γ₁ log γ₁ − Σ_t Σ_ij ξ_t(i,j) log(ξ_t(i,j)/γ_t(i))` — not the
  factorized `−Σ γ log γ`, which would overstate the entropy of a chain.
- `log p(θ)` collects per-regime IW/MN prior log-densities so the ELBO tracks
  the MAP objective the M-step optimizes (zero when no priors are set).

The continuous term is evaluated at the smoothed mean (deterministic given the
current posteriors), not at the E-step's posterior sample. For K = 1 with
Gaussian emissions and no priors this equals the exact marginal log-likelihood.

Returns a scalar. Overwrites `slds_ws.btd`'s Hessian blocks and `ll_tmp`.
"""
function elbo!(
    slds::SLDS{T,S,O},
    tfs::TrialFilterSmooth{T},
    fb_storage::HMMs.ForwardBackwardStorage,
    y::AbstractVector{<:AbstractMatrix{T}},
    slds_ws::SLDSSmoothWorkspace{T};
    seq_ends::AbstractVector{Int},
    ux::Union{Nothing,AbstractVector{<:AbstractMatrix{T}}}=nothing,
    uy::Union{Nothing,AbstractVector{<:AbstractMatrix{T}}}=nothing,
) where {T<:Real,S<:AbstractStateModel,O<:AbstractObservationModel}
    total_elbo = zero(T)
    ntrials = length(y)
    K = length(slds.LDSs)

    for trial in 1:ntrials
        t1, t2 = HMMs.seq_limits(seq_ends, trial)
        Tsteps = t2 - t1 + 1
        y_trial = y[trial]
        ux_trial = ux === nothing ? nothing : ux[trial]
        uy_trial = uy === nothing ? nothing : uy[trial]
        w = view(fb_storage.γ, :, t1:t2)  # K × Tsteps

        trial_elbo = zero(T)
        fs = tfs[trial]
        x_smooth_trial = fs.x_smooth

        # E_q[log p(y, x | z)], plug-in at the posterior mean, weighted by γ.
        for k in 1:K
            ll = view(slds_ws.ll_tmp, 1:Tsteps)
            joint_loglikelihood!(
                ll,
                slds_ws,
                slds_ws.consts[k],
                slds.LDSs[k],
                x_smooth_trial,
                y_trial,
                ux_trial,
                uy_trial,
            )
            for t in 1:Tsteps
                trial_elbo += w[k, t] * ll[t]
            end
        end

        #=
        ½ tr(H Σ) covariance correction. H = weighted Hessian (hessian! writes
        it un-negated into slds_ws.btd); Σ = p_smooth on the diagonal,
        p_smooth_tt1[:,:,t] = Cov(x_t, x_{t-1}) off it. Sum both off-diagonal
        traces rather than doubling one — don't assume exact block symmetry.
        =#
        hessian!(slds_ws, slds, x_smooth_trial, y_trial, w, uy_trial)
        H_diag = slds_ws.btd.H_diag
        H_sub = slds_ws.btd.H_sub
        H_super = slds_ws.btd.H_super
        for t in 1:Tsteps
            trial_elbo += T(0.5) * _tr_prod(H_diag[t], view(fs.p_smooth, :, :, t))
        end
        for t in 2:Tsteps
            Σ_ttm1 = view(fs.p_smooth_tt1, :, :, t)  # Cov(x_t, x_{t-1})
            trial_elbo += T(0.5) * _tr_prod(H_super[t - 1], Σ_ttm1)
            trial_elbo += T(0.5) * _tr_prod(H_sub[t - 1], transpose(Σ_ttm1))
        end

        #=
        E_q[log p(z_1)] = Σ_k γ₁(k) log πₖ. A zero-probability regime cannot
        carry posterior mass at t=1, so γ₁(k) > 0 ⇒ πₖ[k] > 0 and the log is
        safe; the k-th term is exactly zero otherwise. Same reasoning as the
        H[q(z)] block below.
        =#
        for k in 1:K
            wk1 = w[k, 1]
            wk1 > 0 && (trial_elbo += wk1 * log(slds.πₖ[k]))
        end

        #=
        E_q[log p(z_t | z_{t-1})] = Σ_t Σ_ij ξ_t[i,j] log A[i,j]. ξ is global-
        indexed; ξ[t2] is zero by FB convention, so iterate t1..t2-1.
        ξ_t[i,j] > 0 ⇒ A[i,j] > 0 (forward-backward cannot put mass on a
        forbidden transition), so the log is safe under the guard.
        =#
        for t in t1:(t2 - 1)
            ξt = fb_storage.ξ[t]
            for i in 1:K, j in 1:K
                ξij = ξt[i, j]
                ξij > 0 && (trial_elbo += ξij * log(slds.A[i, j]))
            end
        end

        # + H[q(x)] (filled by `smooth!` from the BT log-determinant).
        trial_elbo += fs.entropy

        #=
        + H[q(z)], the FB chain entropy
        −Σ_k γ₁ log γ₁ − Σ_t Σ_ij ξ_t[i,j] (log ξ_t[i,j] − log γ_t[i]).
        ξ_t[i,j] > 0 ⇒ γ_t[i] > 0, so both logs are safe.
        =#
        for k in 1:K
            wk1 = w[k, 1]
            wk1 > 0 && (trial_elbo -= wk1 * log(wk1))
        end
        for t in t1:(t2 - 1)
            ξt = fb_storage.ξ[t]
            tloc = t - t1 + 1
            for i in 1:K, j in 1:K
                ξij = ξt[i, j]
                ξij > 0 && (trial_elbo -= ξij * (log(ξij) - log(w[i, tloc])))
            end
        end

        total_elbo += trial_elbo
    end

    return total_elbo + _slds_prior_logdensity(slds)
end

"""
    elbo(slds, y; ux=nothing, uy=nothing, smoothing_iters=1, tol=1e-6, progress=false)

Evidence lower bound of an `SLDS` at the current parameters. This is the `elbo`
field returned by [`smooth`](@ref)`(slds, y)`.

Accepts the same observation and input forms as [`smooth`](@ref), and the same
`smoothing_iters` / `tol` controls. For Gaussian emissions the bound is
monotone in `smoothing_iters` up to roundoff; Poisson emissions may have small
non-monotone changes. Returns a scalar.

Call [`smooth`](@ref) directly when the posteriors are also needed.
"""
function elbo(
    slds::SLDS{T,S,O},
    y::Observations{T};
    ux=nothing,
    uy=nothing,
    smoothing_iters::Int=1,
    tol::Real=1e-6,
    progress::Bool=false,
) where {T<:Real,S<:AbstractStateModel,O<:AbstractObservationModel}
    return smooth(
        slds,
        y;
        ux=ux,
        uy=uy,
        smoothing_iters=smoothing_iters,
        tol=tol,
        return_cov=false,
        progress=progress,
    ).elbo
end

"""
    loglikelihood(slds, y; kwargs...)

Variational lower bound on the marginal log-likelihood of an `SLDS`, i.e.
[`elbo`](@ref)`(slds, y)`.

The exact marginal `log p(y)` is intractable for a switching model — it requires
summing over all `K^T` discrete regime sequences — so this returns the ELBO instead.
Values are comparable across models fit to the same data, but are lower bounds, not
likelihoods. Accepts the same keywords as [`elbo`](@ref).
"""
function StatsAPI.loglikelihood(slds::SLDS, y; kwargs...)
    return elbo(slds, y; kwargs...)
end

"""
    mstep!(slds, tfs, fb_storage, dl, data, suf, sws; obs_seq, seq_ends)

Update the transition probabilities and each regime's parameters from
γ-weighted sufficient statistics. Poisson emissions use their LBFGS update.
"""
function mstep!(
    slds::SLDS{T,S,O},
    tfs::TrialFilterSmooth{T},
    fb_storage::HMMs.ForwardBackwardStorage,
    dl::SLDSDiscreteLayer{T},
    data::Data{T},
    suf::SufficientStatistics{T},
    sws::SmoothWorkspace{T};
    obs_seq::AbstractVector,
    seq_ends::AbstractVector{Int},
) where {T<:Real,S<:AbstractStateModel,O<:AbstractObservationModel}
    K = length(slds.LDSs)
    y = data.y
    ntrials = length(y)

    # Update the discrete transition and initial probabilities.
    StatsAPI.fit!(dl, fb_storage, obs_seq; seq_ends=seq_ends)

    #=
    x0/P0 are tied across modes. Since the smoother gives one q(x) per trial
    and Σₖ γₖ(t=1) = 1, the pooled unit-weight init stats are exactly the sum
    over modes of the per-mode init stats the aggregator already computes —
    so accumulate them across the loop instead of recomputing.
    =#
    D = slds.LDSs[1].latent_dim
    init_xy = zeros(T, 1, D)
    init_yy = zeros(T, D, D)

    #=
    Per-trial views onto regime k's responsibility row, repointed each k. Built
    by `map` so the eltype is the concrete `SubArray`: an abstract eltype here
    turns every access inside the aggregator into a dynamic dispatch.
    =#
    γ = fb_storage.γ
    weights = map(1:ntrials) do trial
        t1, t2 = HMMs.seq_limits(seq_ends, trial)
        return view(γ, 1, t1:t2)
    end

    # `update_observation_model!` takes a workspace pool; wrap our single `sws`
    # once rather than re-allocating the one-element vector per regime.
    sws_pool = [sws]

    for k in 1:K
        lds_k = slds.LDSs[k]
        for trial in 1:ntrials
            t1, t2 = HMMs.seq_limits(seq_ends, trial)
            weights[trial] = view(γ, k, t1:t2)
        end

        _aggregate_td_suff_stats_weighted!(suf, tfs, lds_k, data, weights, sws)
        init_xy .+= suf.init_xy
        init_yy .+= suf.init_yy[]

        # Per-regime updates cover only dynamics + emissions (init is tied).
        if lds_k.obs_model isa GaussianObservationModel{T}
            update_A_b!(lds_k, suf, sws)
            update_Q!(lds_k, suf, sws)
            update_C_d!(lds_k, suf, sws)
            update_R!(lds_k, suf, sws)
        elseif lds_k.obs_model isa PoissonObservationModel{T}
            update_A_b!(lds_k, suf, sws)
            update_Q!(lds_k, suf, sws)
            update_observation_model!(lds_k, tfs, y, sws_pool, weights; uy=data.uy)
        else
            throw(ArgumentError("Unsupported observation model $(typeof(lds_k.obs_model))"))
        end
    end

    # Fit the single shared x0/P0 from the pooled stats, then broadcast.
    copyto!(suf.init_xy, init_xy)
    copyto!(suf.init_yy[], init_yy)
    suf.init_n = T(ntrials)
    _update_shared_initial_state!(slds, suf, sws)

    return nothing
end

"""
    _update_shared_initial_state!(slds, suf, sws)

Fit the single initial-state distribution `N(x0, P0)` shared by all SLDS modes
from the pooled init stats in `suf` (see `mstep!`) and copy it into every
`state_model`.
"""
function _update_shared_initial_state!(
    slds::SLDS{T}, suf::SufficientStatistics{T}, sws::SmoothWorkspace{T}
) where {T<:Real}
    #=
    Fit regime 1 in place and broadcast to the rest. Both updates already
    no-op on their `fit_bool` flag, so an unfitted x0/P0 is left untouched
    everywhere — the same guard the copy loop applies.
    =#
    lds1 = slds.LDSs[1]
    update_initial_state_mean!(lds1, suf)
    update_initial_state_covariance!(lds1, suf, sws)
    fit_x0, fit_P0 = lds1.fit_bool[1], lds1.fit_bool[2]
    for k in 2:length(slds.LDSs)
        fit_x0 && copyto!(slds.LDSs[k].state_model.x0, lds1.state_model.x0)
        fit_P0 && copyto!(slds.LDSs[k].state_model.P0, lds1.state_model.P0)
    end
    return nothing
end

"""
    fit!(slds::SLDS, y; ux=nothing, uy=nothing, max_iter=50, smoothing_iters=1,
         num_samples=1, progress=true)

Fit an SLDS using variational Laplace EM and return the per-iteration ELBO.
Fitting always runs `max_iter` iterations because posterior sampling makes the
trace noisy.

`smoothing_iters` controls the discrete↔continuous updates per E-step.
`num_samples` controls how many draws from q(x) are averaged in each discrete
update; increasing it reduces Monte-Carlo variance.

`y` accepts a matrix, a 3-D array, or a vector of matrices with possibly
different trial lengths.

`ux` and `uy` use the same trial containers as `y`. Input dimensions must agree
across regimes.
"""
function fit!(
    slds::SLDS{T,S,O},
    y::Observations{T};
    ux=nothing,
    uy=nothing,
    max_iter::Int=50,
    smoothing_iters::Int=1,
    num_samples::Int=1,
    progress::Bool=true,
    rng::AbstractRNG=Random.default_rng(),
) where {T<:Real,S<:AbstractStateModel,O<:AbstractObservationModel}
    data = Data(slds.LDSs[1], y; ux=ux, uy=uy)
    y_seq = data.y
    ux_seq = data.ux
    uy_seq = data.uy

    K = length(slds.LDSs)
    latent_dim = slds.LDSs[1].latent_dim
    obs_dim = slds.LDSs[1].obs_dim

    tsteps_per_trial = data.tsteps
    seq_ends = cumsum(tsteps_per_trial)
    total_T = last(seq_ends)
    T_max = maximum(tsteps_per_trial)

    tfs = initialize_FilterSmooth(slds.LDSs[1], tsteps_per_trial)::TrialFilterSmooth{T}

    dl = SLDSDiscreteLayer(slds.A, slds.πₖ, zeros(T, K, total_T))

    fb_storage = _make_slds_fb_storage(dl, seq_ends)

    obs_seq = collect(1:total_T)
    control_seq = fill(nothing, total_T)

    sws = SmoothWorkspace(
        T,
        latent_dim,
        obs_dim,
        T_max;
        ux_dim=slds.LDSs[1].ux_dim,
        uy_dim=slds.LDSs[1].uy_dim,
    )
    slds_ws = SLDSSmoothWorkspace(T, slds, T_max)
    num_samples >= 1 || throw(ArgumentError("num_samples must be ≥ 1, got $num_samples"))
    x_samples = [Array{T,3}(undef, latent_dim, Ti, num_samples) for Ti in tsteps_per_trial]

    suf = _initialize_td_sufficient_statistics(T, slds.LDSs[1], data.tsteps)

    prog = if progress
        Progress(max_iter; desc="Fitting SLDS via EM...", barlen=50, showspeed=true)
    else
        nothing
    end
    elbos = Vector{T}(undef, max_iter)

    _vem_warmstart!(
        slds,
        tfs,
        y_seq,
        slds_ws;
        ux_seq=ux_seq,
        uy_seq=uy_seq,
        x_samples=x_samples,
        rng=rng,
    )

    for iter in 1:max_iter
        estep!(
            slds,
            tfs,
            fb_storage,
            dl,
            y_seq,
            x_samples,
            slds_ws;
            rng=rng,
            obs_seq=obs_seq,
            control_seq=control_seq,
            seq_ends=seq_ends,
            ux=ux_seq,
            uy=uy_seq,
            smoothing_iters=smoothing_iters,
        )

        elbos[iter] = elbo!(
            slds, tfs, fb_storage, y_seq, slds_ws; seq_ends=seq_ends, ux=ux_seq, uy=uy_seq
        )

        mstep!(
            slds, tfs, fb_storage, dl, data, suf, sws; obs_seq=obs_seq, seq_ends=seq_ends
        )
        refresh_slds_constants!(slds_ws, slds)

        prog !== nothing && next!(prog)
    end

    if prog !== nothing
        finish!(prog)
    end
    return elbos
end
