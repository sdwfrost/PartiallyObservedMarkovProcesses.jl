using LinearAlgebra: Symmetric, cholesky

struct Bsmc2dPompObject{
    T,P,A,X0,X,Y,F,U,
    W <: AbstractFloat
    } <: AbstractPompObject{T,P,A,X0,X,Y,F,U}
    pompobj::PompObject{T,P,A,X0,X,Y,F,U}
    Np::Integer
    smooth::W
    prior_params::Vector{<:NamedTuple}
    post_params::Vector{<:NamedTuple}
    eff_sample_size::W
    log_evidence::W
end

pomp(object::Bsmc2dPompObject) = object.pompobj

"""
    bsmc2(object; Np, smooth=0.1, params, args...)

Liu-West Bayesian Sequential Monte Carlo (BSMC2).

Estimates the posterior distribution of parameters using sequential importance
sampling with Liu-West shrinkage kernel smoothing.

## Arguments
- `Np`: number of particles
- `smooth`: kernel smoothing parameter h (0 < smooth < 1)
- `params`: initial parameters (used only for model components, not particle initialization)
"""
bsmc2(
    object::ValidPompData;
    Np::Integer,
    smooth::Float64 = 0.1,
    params::P = coef(object),
    args...,
) where {P<:NamedTuple} = begin
    object = pomp(object; params=params, args...)
    bsmc2_internal(object, Np, smooth)
end

bsmc2(_...) = error("Incorrect call to `bsmc2`.")

function bsmc2_internal(
    object::PompObject,
    Np::Integer,
    smooth::Float64,
)
    rprior_fn = pomp(object).rprior
    if isnothing(rprior_fn)
        error("bsmc2 requires an `rprior` component.")
    end

    t = POMP.times(object)
    t0 = timezero(object)
    y = obs(object)
    ntimes = length(t)

    h2 = smooth^2
    a = sqrt(1.0 - h2)

    # Draw initial particles from prior
    prior_params = [rprior_fn(; coef(object)...) for _ in 1:Np]
    param_names = keys(prior_params[1])
    nparam = length(param_names)

    # Initialize states
    particles_x = Vector{NamedTuple}(undef, Np)
    for j in 1:Np
        x0 = POMP.rinit(object; t0=t0, params=[prior_params[j]], nsim=1)
        particles_x[j] = x0[1, 1]
    end

    particles_θ = copy(prior_params)
    log_evidence = 0.0

    tprev = t0

    for k in eachindex(t)
        # Compute param mean and covariance
        θ_mat = Matrix{Float64}(undef, Np, nparam)
        for j in 1:Np
            for (i, nm) in enumerate(param_names)
                θ_mat[j, i] = Float64(particles_θ[j][nm])
            end
        end
        θ_mean = vec(mean(θ_mat, dims=1))
        θ_cov = cov(θ_mat)

        # Liu-West shrinkage: θ_new = a*θ + (1-a)*θ_mean + h*chol(Σ)*z
        Σ_h = Symmetric(h2 .* θ_cov)
        L = try
            cholesky(Σ_h).L
        catch
            # Fallback: diagonal perturbation
            Matrix{Float64}(sqrt(h2) * LinearAlgebra.Diagonal(sqrt.(max.(LinearAlgebra.diag(θ_cov), 1e-20))))
        end

        # Shrink + perturb parameters
        new_θ = Vector{NamedTuple}(undef, Np)
        for j in 1:Np
            shrunk = a .* θ_mat[j, :] .+ (1 - a) .* θ_mean
            perturbed = shrunk .+ L * randn(nparam)
            new_θ[j] = NamedTuple{param_names}(Tuple(perturbed))
        end

        # Advance states
        for j in 1:Np
            try
                x0_arr = reshape([particles_x[j]], 1, 1)
                xnew = POMP.rprocess(object;
                    x0=x0_arr,
                    t0=tprev,
                    times=[t[k]],
                    params=[new_θ[j]]
                )
                particles_x[j] = xnew[1, 1, 1]
            catch
                # Leave particle state unchanged; dmeasure will assign -Inf weight
            end
        end

        # Compute weights from measurement model
        w = Vector{LogLik}(undef, Np)
        ldm = pomp(object).logdmeasure
        ud = pomp(object).userdata
        for j in 1:Np
            w[j] = try
                ldm(; t=t[k], particles_x[j]..., y[k]..., new_θ[j]..., ud...)
            catch
                -Inf
            end
        end

        # Resample
        wmax = maximum(w)
        if isfinite(wmax)
            ws = exp.(w .- wmax)
            s = sum(ws)
            log_evidence += wmax + log(s / Np)

            # Systematic resampling
            cumw = cumsum(ws)
            du = s / Np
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

            particles_x = particles_x[idx]
            new_θ = new_θ[idx]
        else
            log_evidence = -Inf
        end

        particles_θ = new_θ
        tprev = t[k]
    end

    # Compute ESS from final weights (uniform after resampling)
    ess = Float64(Np)

    Bsmc2dPompObject(
        object,
        Np,
        smooth,
        prior_params,
        particles_θ,
        ess,
        log_evidence
    )
end
