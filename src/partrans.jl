"""
    partrans(object; params, dir=:toest)

Apply parameter transformations.
`dir=:toest` maps from model scale to estimation scale.
`dir=:fromest` maps from estimation scale to model scale.
"""
partrans(
    object::AbstractPompObject;
    params::P,
    dir::Symbol = :toest,
) where {P<:NamedTuple} = begin
    pt = pomp(object).partrans
    if isnothing(pt)
        params
    elseif dir == :toest
        pt(params, Val(:toest))
    elseif dir == :fromest
        pt(params, Val(:fromest))
    else
        error("`dir` must be `:toest` or `:fromest`.")
    end
end

"""
    log_trans(names...)

Create a parameter transformation that applies log/exp transforms
to the named parameters.
Returns a pair `(toest_fn, fromest_fn)` for use with `compose_transform`.
"""
log_trans(names::Symbol...) = (
    function(params::NamedTuple)  # toest
        vals = NamedTuple{names}(log(params[n]) for n in names)
        merge(params, vals)
    end,
    function(params::NamedTuple)  # fromest
        vals = NamedTuple{names}(exp(params[n]) for n in names)
        merge(params, vals)
    end
)

"""
    logit_trans(names...)

Create a parameter transformation that applies logit/expit transforms
to the named parameters (for parameters in (0,1)).
Returns a pair `(toest_fn, fromest_fn)`.
"""
logit_trans(names::Symbol...) = (
    function(params::NamedTuple)  # toest
        vals = NamedTuple{names}(log(params[n] / (1 - params[n])) for n in names)
        merge(params, vals)
    end,
    function(params::NamedTuple)  # fromest
        vals = NamedTuple{names}(1 / (1 + exp(-params[n])) for n in names)
        merge(params, vals)
    end
)

"""
    barycentric_trans(names...)

Create a parameter transformation for simplex-constrained parameters
using the log-ratio (barycentric) transform.
Returns a pair `(toest_fn, fromest_fn)`.
"""
barycentric_trans(names::Symbol...) = (
    function(params::NamedTuple)  # toest
        vals_raw = [Float64(params[n]) for n in names]
        s = sum(vals_raw)
        vals_raw ./= s
        log_vals = log.(vals_raw)
        mean_log = sum(log_vals) / length(log_vals)
        transformed = NamedTuple{names}(lv - mean_log for lv in log_vals)
        merge(params, transformed)
    end,
    function(params::NamedTuple)  # fromest
        vals_raw = [Float64(params[n]) for n in names]
        exp_vals = exp.(vals_raw)
        s = sum(exp_vals)
        transformed = NamedTuple{names}(ev / s for ev in exp_vals)
        merge(params, transformed)
    end
)

"""
    compose_transform(transforms...)

Compose multiple parameter transformations into a single transformation function.
Each argument should be a tuple `(toest_fn, fromest_fn)` as returned by
`log_trans`, `logit_trans`, or `barycentric_trans`.

Returns a single function suitable for the `partrans` slot of `PompObject`.
"""
compose_transform(transforms...) = begin
    toest_fns = [t[1] for t in transforms]
    fromest_fns = [t[2] for t in transforms]
    function(params::NamedTuple, dir::Val)
        if dir isa Val{:toest}
            for f in toest_fns
                params = f(params)
            end
        else
            for f in Iterators.reverse(fromest_fns)
                params = f(params)
            end
        end
        params
    end
end

"""
    parameter_trans(; log=(), logit=(), barycentric=())

Create a composed parameter transformation suitable for the `partrans` slot of a `PompObject`.

Returns a single function `f(params, dir)` that applies the appropriate transforms.

## Example
```julia
pt = parameter_trans(log=(:r, :K), logit=(:ρ,))
pomp(object, partrans=pt)
```
"""
parameter_trans(;
    log::Union{Tuple{Vararg{Symbol}},Vector{Symbol}} = (),
    logit::Union{Tuple{Vararg{Symbol}},Vector{Symbol}} = (),
    barycentric::Union{Tuple{Vararg{Symbol}},Vector{Symbol}} = (),
) = begin
    transforms = []
    if !isempty(log)
        push!(transforms, log_trans(log...))
    end
    if !isempty(logit)
        push!(transforms, logit_trans(logit...))
    end
    if !isempty(barycentric)
        push!(transforms, barycentric_trans(barycentric...))
    end
    if isempty(transforms)
        return nothing
    end
    compose_transform(transforms...)
end
