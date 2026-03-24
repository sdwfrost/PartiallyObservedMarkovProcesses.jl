using Random: randn

"""
    rw_sd(; kwargs...)

Specify random-walk perturbation standard deviations for MIF2.
Each keyword argument is a parameter name mapped to its perturbation SD.

Returns a NamedTuple of perturbation magnitudes.

## Example
```julia
rw_sd(r=0.02, K=0.02)
```
"""
rw_sd(; kwargs...) = NamedTuple(kwargs)

struct Mif2dPompObject{
    T,P,A,X0,X,Y,F,U,
    W <: AbstractFloat
    } <: AbstractPompObject{T,P,A,X0,X,Y,F,U}
    pompobj::PompObject{T,P,A,X0,X,Y,F,U}
    Nmif::Integer
    Np::Integer
    rw_sd_val::NamedTuple
    cooling_type::Symbol
    cooling_fraction::W
    traces::Matrix{W}
    param_names::Vector{Symbol}
    logLik::W
end

pomp(object::Mif2dPompObject) = object.pompobj

"""
    mif2(object; Nmif, Np, rw_sd, cooling_type=:geometric, cooling_fraction=0.05, params, args...)

Iterated filtering (IF2) for maximum likelihood estimation via sequential Monte Carlo.

## Arguments
- `Nmif`: number of IF2 iterations
- `Np`: number of particles
- `rw_sd`: random-walk perturbation SDs (from `rw_sd()`)
- `cooling_type`: `:geometric` or `:hyperbolic`
- `cooling_fraction`: fraction of initial perturbation remaining after 50 IF2 iterations
- `params`: starting parameters
- `args...`: additional arguments passed to `pomp()`
"""
mif2(
    object::ValidPompData;
    Nmif::Integer,
    Np::Integer,
    rw_sd::NamedTuple,
    cooling_type::Symbol = :geometric,
    cooling_fraction::Float64 = 0.05,
    params::P = coef(object),
    rinit::Union{Function,Nothing,Missing} = missing,
    rprocess::Union{PompPlugin,Nothing,Missing} = missing,
    logdmeasure::Union{Function,Nothing,Missing} = missing,
    partrans::Union{Function,Nothing,Missing} = missing,
    args...,
) where {P<:NamedTuple} = begin
    object = pomp(
        object;
        params=params,
        rinit=rinit,
        rprocess=rprocess,
        logdmeasure=logdmeasure,
        partrans=partrans,
        args...,
    )
    mif2_internal(object, Nmif, Np, rw_sd, cooling_type, cooling_fraction)
end

"""
    mif2(object::Mif2dPompObject; Nmif, args...)

Continue MIF2 from a previous result.
"""
mif2(
    object::Mif2dPompObject;
    Nmif::Integer = object.Nmif,
    Np::Integer = object.Np,
    rw_sd::NamedTuple = object.rw_sd_val,
    cooling_type::Symbol = object.cooling_type,
    cooling_fraction::Float64 = object.cooling_fraction,
    args...,
) = begin
    obj = pomp(object; args...)
    result = mif2_internal(obj, Nmif, Np, rw_sd, cooling_type, cooling_fraction)
    old_traces = object.traces
    new_traces = result.traces
    combined = vcat(old_traces, new_traces[2:end, :])
    Mif2dPompObject(
        result.pompobj,
        size(combined, 1) - 1,
        result.Np,
        result.rw_sd_val,
        result.cooling_type,
        result.cooling_fraction,
        combined,
        result.param_names,
        result.logLik
    )
end

mif2(_...) = error("Incorrect call to `mif2`.")

function mif2_internal(
    object::PompObject,
    Nmif::Integer,
    Np::Integer,
    rw_sd_val::NamedTuple,
    cooling_type::Symbol,
    cooling_fraction::Float64,
)
    pt = object.partrans
    params = coef(object)
    t = POMP.times(object)
    t0 = timezero(object)
    y = obs(object)
    ntimes = length(t)
    rw_names = keys(rw_sd_val)
    all_names = keys(params)
    param_names_vec = collect(Symbol, all_names)

    # Trace matrix: (Nmif+1) rows × (nparams + 1) columns, last col is logLik
    traces = Matrix{LogLik}(undef, Nmif + 1, length(all_names) + 1)
    traces[1, end] = NaN
    for (i, nm) in enumerate(all_names)
        traces[1, i] = Float64(params[nm])
    end

    # Cooling function
    cool_fn = make_cooling(cooling_type, cooling_fraction, ntimes)

    for m in 1:Nmif
        # Compute cooling factor for initialization (R uses nt=0 for init step)
        cf = cool_fn(0, m, ntimes)

        # Transform params to estimation scale
        theta = if !isnothing(pt)
            POMP.partrans(object; params=params, dir=:toest)
        else
            params
        end

        # Create Np perturbed parameter sets
        thetas = Vector{typeof(theta)}(undef, Np)
        for j in 1:Np
            perturbed = theta
            for nm in rw_names
                sd = Float64(rw_sd_val[nm]) * cf
                newval = Float64(perturbed[nm]) + sd * randn()
                perturbed = merge(perturbed, NamedTuple{(nm,)}((newval,)))
            end
            thetas[j] = perturbed
        end

        # Transform back to model scale
        params_vec = if !isnothing(pt)
            [POMP.partrans(object; params=th, dir=:fromest) for th in thetas]
        else
            thetas
        end

        # Initialize particles
        x = Vector{NamedTuple}(undef, Np)
        for j in 1:Np
            x0 = POMP.rinit(object; t0=t0, params=[params_vec[j]], nsim=1)
            x[j] = x0[1, 1]
        end

        loglik_sum = 0.0
        tprev = t0
        last_weights = Vector{Float64}(undef, Np)  # weights from final time step
        pre_resample_params = copy(params_vec)      # saved before resampling at final step

        for k in eachindex(t)
            # Cool: R uses nt/ntimes + m - 1 for geometric
            cf_k = cool_fn(k, m, ntimes)

            # Perturb parameters at each timestep (on estimation scale)
            for j in 1:Np
                th = if !isnothing(pt)
                    POMP.partrans(object; params=params_vec[j], dir=:toest)
                else
                    params_vec[j]
                end
                for nm in rw_names
                    sd = Float64(rw_sd_val[nm]) * cf_k
                    newval = Float64(th[nm]) + sd * randn()
                    th = merge(th, NamedTuple{(nm,)}((newval,)))
                end
                params_vec[j] = if !isnothing(pt)
                    POMP.partrans(object; params=th, dir=:fromest)
                else
                    th
                end
            end

            # Advance particles
            for j in 1:Np
                x0_arr = reshape([x[j]], 1, 1)
                xnew = POMP.rprocess(object;
                    x0=x0_arr,
                    t0=tprev,
                    times=[t[k]],
                    params=[params_vec[j]]
                )
                x[j] = xnew[1, 1, 1]
            end

            # Compute weights
            w = Vector{LogLik}(undef, Np)
            for j in 1:Np
                w[j] = pomp(object).logdmeasure(;
                    t=t[k], x[j]..., y[k]..., params_vec[j]..., pomp(object).userdata...
                )
            end

            # Log-likelihood and resampling
            wmax = maximum(w)
            all_fail = !isfinite(wmax)

            if !all_fail
                ws = exp.(w .- wmax)
                s = sum(ws)
                loglik_sum += wmax + log(s / Np)
            else
                loglik_sum = -Inf
            end

            # At the final time step, compute weighted parameter mean
            # (R does this BEFORE resampling, using the current weights and
            # pre-resampling parameters on the estimation scale)
            if k == length(t)
                pre_resample_params = copy(params_vec)
                if !all_fail
                    last_weights .= ws ./ s  # normalized weights
                else
                    last_weights .= 1.0 / Np  # uniform fallback
                end
            end

            # Systematic resampling
            if !all_fail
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
                x = x[idx]
                params_vec = params_vec[idx]
            end

            tprev = t[k]
        end

        # Weighted average of parameters (on estimation scale) using final-step weights
        # Uses pre-resampling params, matching R's pfilter.c behavior
        if !isnothing(pt)
            est_params = [POMP.partrans(object; params=pre_resample_params[j], dir=:toest) for j in 1:Np]
            avg_est_vals = Dict{Symbol,Float64}()
            for nm in all_names
                avg_est_vals[nm] = sum(last_weights[j] * Float64(est_params[j][nm]) for j in 1:Np)
            end
            avg_est_nt = NamedTuple{Tuple(all_names)}(avg_est_vals[nm] for nm in all_names)
            params = POMP.partrans(object; params=avg_est_nt, dir=:fromest)
        else
            avg_vals = Dict{Symbol,Float64}()
            for nm in all_names
                avg_vals[nm] = sum(last_weights[j] * Float64(pre_resample_params[j][nm]) for j in 1:Np)
            end
            params = NamedTuple{Tuple(all_names)}(avg_vals[nm] for nm in all_names)
        end

        # Record trace
        for (i, nm) in enumerate(all_names)
            traces[m + 1, i] = Float64(params[nm])
        end
        traces[m + 1, end] = loglik_sum

        # Update object with new params
        object = PompObject(object; params=params)
    end

    Mif2dPompObject(
        object,
        Nmif,
        Np,
        rw_sd_val,
        cooling_type,
        cooling_fraction,
        traces,
        param_names_vec,
        traces[end, end]
    )
end

function make_cooling(type::Symbol, fraction::Float64, ntimes::Integer)
    if type == :geometric
        if fraction <= 0 || fraction >= 1
            error("cooling_fraction must be in (0,1) for geometric cooling.")
        end
        # R formula: factor = fraction^(1/50), alpha = factor^(nt/ntimes + m - 1)
        # where nt is the time step (1..ntimes) within the iteration
        factor = fraction^(1.0 / 50.0)
        return (nt, m, N) -> factor^(nt / N + m - 1)
    elseif type == :hyperbolic
        if fraction <= 0 || fraction >= 1
            error("cooling_fraction must be in (0,1) for hyperbolic cooling.")
        end
        # R formula: scal = (50*ntimes*fraction - 1)/(1 - fraction)
        # alpha = (1 + scal) / (scal + nt + ntimes*(m-1))
        if fraction < 1
            scal = (50.0 * ntimes * fraction - 1.0) / (1.0 - fraction)
        else
            scal = Inf
        end
        return (nt, m, N) -> isfinite(scal) ? (1.0 + scal) / (scal + nt + N * (m - 1)) : 1.0
    else
        error("cooling_type must be :geometric or :hyperbolic.")
    end
end
