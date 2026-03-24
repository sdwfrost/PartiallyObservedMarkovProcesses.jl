"""
    probe_mean(var::Symbol)

Create a probe that computes the mean of the named variable across observations.
"""
probe_mean(var::Symbol) = function(y::Vector{<:NamedTuple})
    mean(Float64(yi[var]) for yi in y)
end

"""
    probe_var(var::Symbol)

Create a probe that computes the variance of the named variable across observations.
"""
probe_var(v::Symbol) = function(y::Vector{<:NamedTuple})
    vals = [Float64(yi[v]) for yi in y]
    Statistics.var(vals)
end

"""
    probe_sd(var::Symbol)

Create a probe that computes the standard deviation of the named variable.
"""
probe_sd(v::Symbol) = function(y::Vector{<:NamedTuple})
    vals = [Float64(yi[v]) for yi in y]
    sqrt(Statistics.var(vals))
end

"""
    probe_acf(var::Symbol; lags=1:5)

Create a probe that computes the autocorrelation function of the named variable
at the specified lags. Returns a vector of ACF values.
"""
probe_acf(var::Symbol; lags=1:5) = function(y::Vector{<:NamedTuple})
    vals = [Float64(yi[var]) for yi in y]
    n = length(vals)
    m = mean(vals)
    v = sum((x - m)^2 for x in vals) / n
    if v == 0
        return zeros(length(lags))
    end
    [sum((vals[i] - m) * (vals[i+lag] - m) for i in 1:(n-lag)) / (n * v) for lag in lags]
end

"""
    probe_ccf(var1::Symbol, var2::Symbol; lags=0:3)

Create a probe that computes the cross-correlation function between two variables
at the specified lags. Returns a vector of CCF values.
"""
probe_ccf(var1::Symbol, var2::Symbol; lags=0:3) = function(y::Vector{<:NamedTuple})
    vals1 = [Float64(yi[var1]) for yi in y]
    vals2 = [Float64(yi[var2]) for yi in y]
    n = length(vals1)
    m1 = mean(vals1)
    m2 = mean(vals2)
    s1 = sqrt(sum((x - m1)^2 for x in vals1) / n)
    s2 = sqrt(sum((x - m2)^2 for x in vals2) / n)
    if s1 == 0 || s2 == 0
        return zeros(length(lags))
    end
    [begin
        if lag >= 0
            sum((vals1[i] - m1) * (vals2[i+lag] - m2) for i in 1:(n-lag)) / (n * s1 * s2)
        else
            sum((vals1[i-lag] - m1) * (vals2[i] - m2) for i in 1:(n+lag)) / (n * s1 * s2)
        end
    end for lag in lags]
end

"""
    probe_quantile(var::Symbol; probs=[0.25, 0.75])

Create a probe that computes specified quantiles of the named variable.
Returns a vector of quantile values.
"""
probe_quantile(var::Symbol; probs=[0.25, 0.75]) = function(y::Vector{<:NamedTuple})
    vals = sort([Float64(yi[var]) for yi in y])
    n = length(vals)
    [begin
        idx = p * (n - 1) + 1
        lo = floor(Int, idx)
        hi = ceil(Int, idx)
        lo = clamp(lo, 1, n)
        hi = clamp(hi, 1, n)
        if lo == hi
            vals[lo]
        else
            vals[lo] + (idx - lo) * (vals[hi] - vals[lo])
        end
    end for p in probs]
end

"""
    probe_period(var::Symbol)

Create a probe that estimates the dominant period of the named variable
via the spectral density peak.
"""
probe_period(var::Symbol) = function(y::Vector{<:NamedTuple})
    vals = [Float64(yi[var]) for yi in y]
    n = length(vals)
    vals_centered = vals .- mean(vals)
    freqs = [k / n for k in 1:(n÷2)]
    power = [begin
        c = sum(vals_centered[j] * cos(2π * f * j) for j in 1:n)
        s = sum(vals_centered[j] * sin(2π * f * j) for j in 1:n)
        c^2 + s^2
    end for f in freqs]
    if isempty(power) || maximum(power) == 0
        return NaN
    end
    idx = argmax(power)
    1.0 / freqs[idx]
end
