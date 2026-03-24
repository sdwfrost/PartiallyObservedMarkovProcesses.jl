using DataFrames: DataFrame

melt(x::Nothing) = DataFrame()

melt(x::NamedTuple; id...) = DataFrame(;merge(NamedTuple(id),x)...)

melt(x::AbstractPompObject; id...) = begin
    timevar = pomp(x).timevar
    t = NamedTuple{(timevar,)}.(times(x))
    n = length(t)
    s = isnothing(states(x)) ? fill((;),n) : states(x)
    d = isnothing(obs(x)) ? fill((;),n) : obs(x)
    DataFrame(
        map(
            (t,d,s) -> merge((;id...),t,d,s),
            t,d,s
        )
    )
end

melt(x::PfilterdPompObject; id...) =
    hcat(
        melt(pomp(x);id...),
        DataFrame(
            ess=x.eff_sample_size,
            cond_logLik=x.cond_logLik
        )
    )

melt(x::Mif2dPompObject; id...) = begin
    tr = x.traces
    nrows = size(tr, 1)
    df = DataFrame(iteration=0:(nrows-1))
    for (i, nm) in enumerate(x.param_names)
        df[!, nm] = tr[:, i]
    end
    df[!, :logLik] = tr[:, end]
    df
end

melt(x::PmcmcdPompObject; id...) = begin
    tr = x.traces
    nrows = size(tr, 1)
    df = DataFrame(iteration=0:(nrows-1))
    for (i, nm) in enumerate(x.param_names)
        df[!, nm] = tr[:, i]
    end
    df[!, :logLik] = tr[:, end]
    df
end

melt(x::AbcdPompObject; id...) = begin
    tr = x.traces
    nrows = size(tr, 1)
    df = DataFrame(iteration=0:(nrows-1))
    for (i, nm) in enumerate(x.param_names)
        df[!, nm] = tr[:, i]
    end
    df
end

melt(x::Bsmc2dPompObject; id...) = begin
    npar = length(x.post_params)
    if npar == 0
        return DataFrame()
    end
    param_names = keys(x.post_params[1])
    df = DataFrame()
    for nm in param_names
        df[!, nm] = [Float64(x.post_params[j][nm]) for j in 1:npar]
    end
    df
end

melt(x::EnkfdPompObject; id...) = begin
    timevar = pomp(x).timevar
    t = POMP.times(x)
    df = DataFrame()
    df[!, timevar] = t
    state_names = keys(x.pred_mean[1])
    for nm in state_names
        df[!, Symbol("pred_", nm)] = [Float64(x.pred_mean[k][nm]) for k in eachindex(t)]
        df[!, Symbol("filt_", nm)] = [Float64(x.filt_mean[k][nm]) for k in eachindex(t)]
    end
    obs_names = keys(x.forecast[1])
    for nm in obs_names
        df[!, Symbol("forecast_", nm)] = [Float64(x.forecast[k][nm]) for k in eachindex(t)]
    end
    df[!, :cond_logLik] = x.cond_logLik
    df
end

melt(x::WpfilterdPompObject; id...) =
    hcat(
        melt(pomp(x);id...),
        DataFrame(
            ess=x.eff_sample_size,
            cond_logLik=x.cond_logLik,
            resampled=x.resampled
        )
    )

melt(
    x::AbstractArray{T,N},
    names::Vararg{Symbol,N},
) where {T,N} = begin
    c = NamedTuple{Tuple(names)}.(Tuple.(CartesianIndices(axes(x))))
    reduce(vcat,[melt(x[i];c[i]...) for i ∈ eachindex(x)])
end

melt(x::AbstractArray{T,N}) where {T,N} =
    melt(x,(Symbol("id",i) for i ∈ 1:N)...)
