struct AbcdPompObject{
    T,P,A,X0,X,Y,F,U,
    W <: AbstractFloat
    } <: AbstractPompObject{T,P,A,X0,X,Y,F,U}
    pompobj::PompObject{T,P,A,X0,X,Y,F,U}
    Nabc::Integer
    probes::Vector{<:Function}
    scale::Vector{W}
    epsilon::W
    proposal::Function
    traces::Matrix{W}
    param_names::Vector{Symbol}
    accepts::Integer
end

pomp(object::AbcdPompObject) = object.pompobj

"""
    abc(object; Nabc, probes, scale, epsilon, proposal, params, args...)

Approximate Bayesian Computation (ABC) using probe-based summary statistics.

## Arguments
- `Nabc`: number of ABC iterations
- `probes`: vector of probe functions
- `scale`: vector of scales for probe distances (one per probe value)
- `epsilon`: acceptance threshold
- `proposal`: proposal function `(params::NamedTuple) -> NamedTuple`
- `params`: starting parameters
"""
abc(
    object::ValidPompData;
    Nabc::Integer,
    probes::Vector{<:Function},
    scale::AbstractVector{<:Real},
    epsilon::Real,
    proposal::Function,
    params::P = coef(object),
    args...,
) where {P<:NamedTuple} = begin
    object = pomp(object; params=params, args...)
    abc_internal(object, Nabc, probes, Float64.(scale), Float64(epsilon), proposal)
end

"""
    abc(object::AbcdPompObject; Nabc, args...)

Continue ABC from a previous result.
"""
abc(
    object::AbcdPompObject;
    Nabc::Integer = object.Nabc,
    probes::Vector{<:Function} = object.probes,
    scale::AbstractVector{<:Real} = object.scale,
    epsilon::Real = object.epsilon,
    proposal::Function = object.proposal,
    args...,
) = begin
    obj = pomp(object; args...)
    result = abc_internal(obj, Nabc, probes, Float64.(scale), Float64(epsilon), proposal)
    old_traces = object.traces
    new_traces = result.traces
    combined = vcat(old_traces, new_traces[2:end, :])
    AbcdPompObject(
        result.pompobj,
        size(combined, 1) - 1,
        result.probes,
        result.scale,
        result.epsilon,
        result.proposal,
        combined,
        result.param_names,
        object.accepts + result.accepts
    )
end

abc(_...) = error("Incorrect call to `abc`.")

function abc_internal(
    object::PompObject,
    Nabc::Integer,
    probes::Vector{<:Function},
    scale::Vector{Float64},
    epsilon::Float64,
    proposal::Function,
)
    params = coef(object)
    all_names = keys(params)
    param_names_vec = collect(Symbol, all_names)
    npar = length(all_names)

    # Compute data probes
    y = obs(object)
    data_probe_vals = Float64[]
    for pfn in probes
        result = pfn(y)
        if result isa Number
            push!(data_probe_vals, Float64(result))
        else
            append!(data_probe_vals, Float64.(result))
        end
    end

    @assert length(scale) == length(data_probe_vals) "scale vector length must match total number of probe values"

    # Traces: (Nabc+1) × npar
    traces = Matrix{Float64}(undef, Nabc + 1, npar)
    for (i, nm) in enumerate(all_names)
        traces[1, i] = Float64(params[nm])
    end

    logprior_fn = pomp(object).logdprior
    curr_logprior = if !isnothing(logprior_fn)
        Float64(logprior_fn(; params...))
    else
        0.0
    end

    accepts = 0

    for m in 1:Nabc
        # Propose
        params_star = proposal(params)

        logprior_star = if !isnothing(logprior_fn)
            Float64(logprior_fn(; params_star...))
        else
            0.0
        end

        if isfinite(logprior_star)
            # Simulate with proposed params
            sim = simulate(object; nsim=1, params=params_star)
            sim_y = obs(sim[1])

            # Compute probes on simulation
            sim_probe_vals = Float64[]
            for pfn in probes
                result = pfn(sim_y)
                if result isa Number
                    push!(sim_probe_vals, Float64(result))
                else
                    append!(sim_probe_vals, Float64.(result))
                end
            end

            # Compute distance
            dist = sqrt(sum(((sim_probe_vals[i] - data_probe_vals[i]) / scale[i])^2
                           for i in eachindex(data_probe_vals)))

            # Accept/reject
            log_ratio = logprior_star - curr_logprior
            if dist < epsilon && log(rand()) < log_ratio
                params = params_star
                curr_logprior = logprior_star
                object = PompObject(object; params=params)
                accepts += 1
            end
        end

        for (i, nm) in enumerate(all_names)
            traces[m + 1, i] = Float64(params[nm])
        end
    end

    AbcdPompObject(
        object,
        Nabc,
        probes,
        scale,
        epsilon,
        proposal,
        traces,
        param_names_vec,
        accepts
    )
end
