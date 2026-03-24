struct WpfilterdPompObject{
    T,P,A,X0,X,Y,F,U,
    Z <: NamedTuple,
    W <: AbstractFloat
    } <: AbstractPompObject{T,P,A,X0,X,Y,F,U}
    pompobj::PompObject{T,P,A,X0,X,Y,F,U}
    Np::Integer
    trigger::W
    target::W
    filt::Array{Z,2}
    pred::Array{Z,2}
    traj::Vector{Z}
    weights::Array{W,2}
    eff_sample_size::Array{W,1}
    cond_logLik::Array{W,1}
    logLik::W
    resampled::Vector{Bool}
end

pomp(object::WpfilterdPompObject) = object.pompobj

"""
    wpfilter(object; Np, trigger=1.0, target=0.5, params, args...)

Weighted particle filter with adaptive resampling.

Resamples only when `ESS/Np < trigger`. When resampling occurs,
particles are resampled to achieve `ESS/Np ≈ target`.

When `trigger=1.0` (default), resampling occurs at every step (equivalent to `pfilter`).
When `trigger < 1.0`, resampling is adaptive.

## Arguments
- `Np`: number of particles
- `trigger`: resampling threshold (resample when ESS/Np < trigger)
- `target`: target ESS/Np ratio after resampling
- `params`: parameters
"""
wpfilter(
    object::ValidPompData;
    Np::Integer = 1,
    trigger::Float64 = 1.0,
    target::Float64 = 0.5,
    params::P = coef(object),
    rinit::Union{Function,Nothing,Missing} = missing,
    rprocess::Union{PompPlugin,Nothing,Missing} = missing,
    logdmeasure::Union{Function,Nothing,Missing} = missing,
    args...,
) where {P<:NamedTuple} = begin
    object = pomp(
        object;
        params=params,
        rinit=rinit,
        rprocess=rprocess,
        logdmeasure=logdmeasure,
        args...,
    )
    wpfilter_internal(object, Np, trigger, target)
end

"""
    wpfilter(object::WpfilterdPompObject; Np, args...)

Re-run weighted particle filter from a previous result.
"""
wpfilter(
    object::WpfilterdPompObject;
    Np::Integer = object.Np,
    trigger::Float64 = object.trigger,
    target::Float64 = object.target,
    args...,
) =
    wpfilter(pomp(object; args...); Np=Np, trigger=trigger, target=target)

wpfilter(_...) = error("Incorrect call to `wpfilter`.")

function wpfilter_internal(
    object::PompObject,
    Np::Integer,
    trigger::Float64,
    target::Float64,
)
    params = coef(object)
    t = POMP.times(object)
    t0 = timezero(object)
    y = obs(object)
    ntimes = length(t)
    ldm = object.logdmeasure
    ud = object.userdata

    # Initialize particles
    x0 = POMP.rinit(object; t0=t0, params=params, nsim=Np)
    x = [x0[1, j] for j in 1:Np]

    xf = Matrix{eltype(x)}(undef, ntimes, Np)
    xp = Matrix{eltype(x)}(undef, ntimes, Np)
    w = Matrix{Float64}(undef, ntimes, Np)
    eff_sample_size = Vector{Float64}(undef, ntimes)
    cond_logLik = Vector{Float64}(undef, ntimes)
    resampled = Vector{Bool}(undef, ntimes)

    # Accumulated log-weights W[j] (R: W in wpfilter.c)
    W = zeros(Float64, Np)

    tprev = t0

    for k in eachindex(t)
        # Advance particles
        for j in 1:Np
            x0_arr = reshape([x[j]], 1, 1)
            xnew = POMP.rprocess(object;
                x0=x0_arr,
                t0=tprev,
                times=[t[k]],
                params=params
            )
            x[j] = xnew[1, 1, 1]
        end
        xp[k, :] .= x

        # Compute incremental log-weights from dmeasure
        incr_w = Vector{Float64}(undef, Np)
        for j in 1:Np
            incr_w[j] = ldm(; t=t[k], x[j]..., y[k]..., params..., ud...)
        end
        w[k, :] .= incr_w

        # Sum of old (pre-update) weights for log-likelihood computation
        # R: oldw += exp(W[k])  for each k, before updating W
        wmax_old = maximum(W)
        if isfinite(wmax_old)
            oldw = sum(exp.(W .- wmax_old)) * exp(wmax_old)
        else
            oldw = 0.0
        end

        # Accumulate: W_new = W_old + incr_w
        W .+= incr_w

        # Compute ESS and conditional log-likelihood
        # R formula: loglik = maxlogw + log(w) - log(oldw)
        # where w = sum(exp(W - maxlogw)) after centering
        maxlogw = maximum(W)
        ess_val = 0.0
        if isfinite(maxlogw)
            ws = exp.(W .- maxlogw)
            s = sum(ws)
            ss = sum(ws .^ 2)
            ess_val = s^2 / ss
            eff_sample_size[k] = ess_val

            # R formula: loglik = log(sum(exp(W_new))) - log(sum(exp(W_old)))
            # = maxlogw + log(s) - log(oldw)
            if oldw > 0
                cond_logLik[k] = maxlogw + log(s) - log(oldw)
            else
                # First step or all-fail: oldw = Np (since W was all zeros initially, or just resampled)
                # When W was zeros: sum(exp(W_old)) = Np, so log(oldw) = log(Np)
                cond_logLik[k] = maxlogw + log(s) - log(Float64(Np))
            end
        else
            eff_sample_size[k] = 0.0
            cond_logLik[k] = -Inf
        end

        # Decide whether to resample
        if !isfinite(maxlogw) || ess_val < Np * trigger
            resampled[k] = true

            if isfinite(maxlogw)
                # Target power resampling (R: wpfilter.c lines 163-189)
                # Resampling weight = exp((1-target) * W[j])
                # Post-resample weight = target * W[parent(j)]
                resamp_logw = (1.0 - target) .* W
                resamp_max = maximum(resamp_logw)
                resamp_w = exp.(resamp_logw .- resamp_max)

                # Systematic resampling
                cumw = cumsum(resamp_w)
                s_r = cumw[end]
                du = s_r / Np
                u = -du * rand()
                idx = Vector{Int}(undef, Np)
                i = 1
                for j in 1:Np
                    u += du
                    while u > cumw[i] && i < Np
                        i += 1
                    end
                    idx[j] = i
                end

                # Resample particles and assign post-resample weights
                x = x[idx]
                for j in 1:Np
                    W[j] = target * W[idx[j]]  # post-resample weight
                end
            end
        else
            resampled[k] = false
        end

        xf[k, :] .= x
        tprev = t[k]
    end

    # Reconstruct trajectory (pick a random particle at the end)
    traj = xf[:, rand(1:Np)]

    # Total log-likelihood
    logLik = sum(cond_logLik)

    WpfilterdPompObject(
        object,
        Np,
        trigger,
        target,
        xf,
        xp,
        vec(traj),
        w,
        eff_sample_size,
        cond_logLik,
        logLik,
        resampled
    )
end
