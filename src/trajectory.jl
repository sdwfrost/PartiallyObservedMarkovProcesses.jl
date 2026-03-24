"""
    trajectory(object; params, t0, times)

Compute a deterministic trajectory of the model via its skeleton.

For a `VectorfieldPlugin` skeleton, solves the ODE.
For a `Function` skeleton (deterministic map), iterates the map forward.
"""
trajectory(
    object::AbstractPompObject;
    params::Union{P,AbstractVector{P}} = coef(object),
    t0::T = timezero(object),
    times::AbstractVector{T} = POMP.times(object),
    skeleton::Union{Function,PompPlugin,Nothing,Missing} = missing,
    args...,
) where {T<:Time,P<:NamedTuple} = begin
    object = pomp(object; skeleton=skeleton, args...)
    skel = pomp(object).skeleton
    if isnothing(skel)
        error("trajectory requires a `skeleton` component.")
    end
    params_vec = val_array(params)
    npar = length(params_vec)
    x0 = POMP.rinit(object; t0=t0, params=params_vec, nsim=1)
    if skel isa VectorfieldPlugin
        trajectory_ode(skel, x0, times, t0, params_vec, pomp(object).userdata)
    elseif skel isa Function
        trajectory_map(skel, x0, times, t0, params_vec,
            pomp(object).accumvars, pomp(object).userdata)
    else
        error("skeleton must be a Function (map) or VectorfieldPlugin.")
    end
end

trajectory_ode(
    skel::VectorfieldPlugin,
    x0::AbstractArray{X,2},
    times::AbstractVector{T},
    t0::T,
    params::AbstractVector{P},
    userdata::NamedTuple,
) where {T<:RealTime,X<:NamedTuple,P<:NamedTuple} = begin
    npar = length(params)
    ntime = length(times)
    x = Array{X}(undef, ntime, npar, 1)
    for j in eachindex(params)
        skel.integrator(
            @view(x[:, j, 1]),
            times,
            x0[j, 1],
            (; params[j]..., userdata...)
        )
    end
    x
end

trajectory_map(
    skel::Function,
    x0::AbstractArray{X,2},
    times::AbstractVector{T},
    t0::T,
    params::AbstractVector{P},
    accumvars,
    userdata::NamedTuple,
) where {T<:Time,X<:NamedTuple,P<:NamedTuple} = begin
    npar = length(params)
    ntime = length(times)
    x = Array{X}(undef, ntime, npar, 1)
    for j in eachindex(params)
        xprev = x0[j, 1]
        tprev = t0
        for k in eachindex(times)
            if !isnothing(accumvars)
                xprev = merge(xprev, accumvars)
            end
            dt = times[k] - tprev
            xnew = skel(; t=times[k], dt=dt, xprev..., params[j]..., userdata...)
            x[k, j, 1] = xnew
            xprev = xnew
            tprev = times[k]
        end
    end
    x
end
