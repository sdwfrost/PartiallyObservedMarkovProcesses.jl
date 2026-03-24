"""
    traj_match_objfun(object; est, params, args...)

Create an objective function for trajectory matching (deterministic model fitting).

Returns a closure `f(values_vector) -> -logLik` suitable for use with Optim.jl.

The objective is computed by:
1. Running `trajectory()` to get the deterministic state trajectory
2. Evaluating `logdmeasure` at each time point
3. Summing and negating (for minimization)

## Arguments
- `est`: tuple of parameter names to estimate (these are the free parameters)
- `params`: initial/fixed parameter values
- `args...`: additional arguments passed to `pomp()`

## Example
```julia
objfun = traj_match_objfun(object, est=(:r, :K), params=params)
using Optim
result = optimize(objfun, [log(1.0), log(1e4)], NelderMead())
```
"""
traj_match_objfun(
    object::ValidPompData;
    est::Union{Tuple{Vararg{Symbol}},Vector{Symbol}} = (),
    params::P = coef(object),
    args...,
) where {P<:NamedTuple} = begin
    object = pomp(object; params=params, args...)
    est_names = Tuple(est)
    pt = pomp(object).partrans

    function(values::AbstractVector{<:Real})
        # Build parameter NamedTuple from current values
        p = coef(object)
        est_nt = NamedTuple{est_names}(Tuple(values))
        p_est = merge(p, est_nt)

        # Transform from estimation scale if needed
        p_model = if !isnothing(pt)
            POMP.partrans(object; params=p_est, dir=:fromest)
        else
            p_est
        end

        obj = PompObject(object; params=p_model)

        # Compute trajectory
        traj = try
            POMP.trajectory(obj; params=p_model)
        catch
            return Inf
        end

        # Compute log-likelihood
        y = obs(object)
        t = POMP.times(object)
        loglik = 0.0
        ldm = pomp(object).logdmeasure
        ud = pomp(object).userdata

        for k in eachindex(t)
            ll = ldm(; t=t[k], traj[k, 1, 1]..., y[k]..., p_model..., ud...)
            if !isfinite(ll)
                return Inf
            end
            loglik += ll
        end

        -loglik
    end
end
