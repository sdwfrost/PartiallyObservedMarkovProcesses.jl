"""
    times(object)

`times` extracts the time vector from a *PompObject*.
"""
times(object::AbstractPompObject) = pomp(object).times

"""
    timezero(object)

`timezero` extracts the zero-time (t0) from a *PompObject*.
"""
timezero(object::AbstractPompObject) = pomp(object).t0

"""
    obs(object)

`obs` extracts the vector of observables from a *PompObject*.
"""
obs(object::AbstractPompObject) = pomp(object).obs
obs(object::AbstractArray{<:AbstractPompObject}) = stack(obs.(object))

"""
    init_state(object)

`init_state` extracts the latent state at time t0.
"""
init_state(object::AbstractPompObject) = pomp(object).init_state
init_state(object::AbstractArray{<:AbstractPompObject}) = init_state.(object)

"""
    states(object)

`states` extracts the latent state trajectory of a *PompObject*.
"""
states(object::AbstractPompObject) = pomp(object).states
states(object::AbstractArray{<:AbstractPompObject}) = stack(states.(object))

"""
    coef(object,names...)

`coef` extracts the parameters stored in an *AbstractPompObject* or array thereof.
"""
coef(object::AbstractPompObject) = pomp(object).params

coef(
    object::AbstractPompObject,
    names::Symbol...,
) = begin
    nm = intersect(names,keys(pomp(object).params))
    pomp(object).params[nm]
end

coef(object::AbstractArray{<:AbstractPompObject}) = coef.(object)

coef(
    object::AbstractArray{<:AbstractPompObject},
    names::Symbol...,
) = map(x -> coef(x,names...), object)

"""
    loglik(object)

Extract the log-likelihood from a fitted object.
"""
loglik(object::AbstractPompObject) = begin
    o = object
    if hasproperty(o, :logLik)
        o.logLik
    else
        error("object does not have a logLik field.")
    end
end

"""
    traces(object)

Extract the parameter traces from a fitted object as a DataFrame.
Returns a DataFrame with columns for each parameter and (if available) logLik.
"""
traces(object::AbstractPompObject) = begin
    o = object
    if !hasproperty(o, :traces) || !hasproperty(o, :param_names)
        error("object does not have traces.")
    end
    tr = o.traces
    pnames = o.param_names
    ncols = size(tr, 2)
    nrows = size(tr, 1)
    df_data = Dict{Symbol,Vector{Float64}}()
    df_data[:iteration] = Float64.(0:(nrows-1))
    for (i, nm) in enumerate(pnames)
        df_data[nm] = tr[:, i]
    end
    if ncols > length(pnames)
        df_data[:logLik] = tr[:, end]
    end
    DataFrame(df_data)
end

Base.show(io::IO, object::AbstractPompObject) =
    show(io,"<" * string(typeof(object).name.name) * ">")
