struct PmcmcdPompObject{
    T,P,A,X0,X,Y,F,U,
    W <: AbstractFloat
    } <: AbstractPompObject{T,P,A,X0,X,Y,F,U}
    pompobj::PompObject{T,P,A,X0,X,Y,F,U}
    Nmcmc::Integer
    Np::Integer
    proposal::Function
    traces::Matrix{W}
    param_names::Vector{Symbol}
    accepts::Integer
    logLik::W
end

pomp(object::PmcmcdPompObject) = object.pompobj

"""
    pmcmc(object; Nmcmc, Np, proposal, params, args...)

Particle Markov chain Monte Carlo (PMCMC) for Bayesian inference.

Uses the particle filter to estimate the likelihood, then performs
Metropolis-Hastings with the given proposal distribution.

## Arguments
- `Nmcmc`: number of MCMC iterations
- `Np`: number of particles for the particle filter
- `proposal`: a proposal function `(params::NamedTuple) -> NamedTuple`
  (see `mvn_diag_rw`, `mvn_rw`)
- `params`: starting parameters
"""
pmcmc(
    object::ValidPompData;
    Nmcmc::Integer,
    Np::Integer,
    proposal::Function,
    params::P = coef(object),
    args...,
) where {P<:NamedTuple} = begin
    object = pomp(object; params=params, args...)
    pmcmc_internal(object, Nmcmc, Np, proposal)
end

"""
    pmcmc(object::PmcmcdPompObject; Nmcmc, args...)

Continue PMCMC from a previous result.
"""
pmcmc(
    object::PmcmcdPompObject;
    Nmcmc::Integer = object.Nmcmc,
    Np::Integer = object.Np,
    proposal::Function = object.proposal,
    args...,
) = begin
    obj = pomp(object; args...)
    result = pmcmc_internal(obj, Nmcmc, Np, proposal)
    old_traces = object.traces
    new_traces = result.traces
    combined = vcat(old_traces, new_traces[2:end, :])
    PmcmcdPompObject(
        result.pompobj,
        size(combined, 1) - 1,
        result.Np,
        result.proposal,
        combined,
        result.param_names,
        object.accepts + result.accepts,
        result.logLik
    )
end

pmcmc(_...) = error("Incorrect call to `pmcmc`.")

function pmcmc_internal(
    object::PompObject,
    Nmcmc::Integer,
    Np::Integer,
    proposal::Function,
)
    params = coef(object)
    all_names = keys(params)
    param_names_vec = collect(Symbol, all_names)
    npar = length(all_names)

    # Trace: (Nmcmc+1) × (npar + 1), last col = logLik
    traces = Matrix{LogLik}(undef, Nmcmc + 1, npar + 1)
    for (i, nm) in enumerate(all_names)
        traces[1, i] = Float64(params[nm])
    end

    # Initial particle filter
    pf = POMP.pfilter(object; Np=Np, params=params)
    curr_logLik = pf.logLik
    traces[1, end] = curr_logLik

    # Compute log prior
    logprior_fn = pomp(object).logdprior
    curr_logprior = if !isnothing(logprior_fn)
        Float64(logprior_fn(; params...))
    else
        0.0
    end

    accepts = 0

    for m in 1:Nmcmc
        # Propose new parameters
        params_star = proposal(params)

        # Compute log prior for proposed
        logprior_star = if !isnothing(logprior_fn)
            Float64(logprior_fn(; params_star...))
        else
            0.0
        end

        if isfinite(logprior_star)
            # Run particle filter at proposed parameters
            pf_star = POMP.pfilter(object; Np=Np, params=params_star)
            logLik_star = pf_star.logLik

            # Metropolis-Hastings acceptance
            log_ratio = (logLik_star + logprior_star) - (curr_logLik + curr_logprior)
            if log(rand()) < log_ratio
                params = params_star
                curr_logLik = logLik_star
                curr_logprior = logprior_star
                object = PompObject(object; params=params)
                accepts += 1
            end
        end

        for (i, nm) in enumerate(all_names)
            traces[m + 1, i] = Float64(params[nm])
        end
        traces[m + 1, end] = curr_logLik
    end

    PmcmcdPompObject(
        object,
        Nmcmc,
        Np,
        proposal,
        traces,
        param_names_vec,
        accepts,
        curr_logLik
    )
end
