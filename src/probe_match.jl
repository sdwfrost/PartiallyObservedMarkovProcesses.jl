"""
    probe_match_objfun(object; probes, nsim, est, params, args...)

Create an objective function for probe matching (synthetic likelihood optimization).

Returns a closure `f(values_vector) -> -synth_logLik` suitable for Optim.jl.

## Arguments
- `probes`: vector of probe functions
- `nsim`: number of simulations for synthetic likelihood
- `est`: tuple of parameter names to estimate
- `params`: initial/fixed parameter values
"""
probe_match_objfun(
    object::ValidPompData;
    probes::Vector{<:Function},
    nsim::Integer = 100,
    est::Union{Tuple{Vararg{Symbol}},Vector{Symbol}} = (),
    params::P = coef(object),
    args...,
) where {P<:NamedTuple} = begin
    object = pomp(object; params=params, args...)
    est_names = Tuple(est)
    pt = pomp(object).partrans

    function(values::AbstractVector{<:Real})
        # Build parameter NamedTuple
        p = coef(object)
        est_nt = NamedTuple{est_names}(Tuple(values))
        p_est = merge(p, est_nt)

        # Transform from estimation scale if needed
        p_model = if !isnothing(pt)
            POMP.partrans(object; params=p_est, dir=:fromest)
        else
            p_est
        end

        # Run probe
        result = try
            POMP.probe(object; probes=probes, nsim=nsim, params=p_model)
        catch
            return Inf
        end

        -result.synth_logLik
    end
end
