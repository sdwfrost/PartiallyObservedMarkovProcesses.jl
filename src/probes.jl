using Statistics: mean, var, cov, cor, std
using LinearAlgebra: det, inv, Symmetric, qr, UpperTriangular

struct ProbedPompObject{
    T,P,A,X0,X,Y,F,U,
    W <: AbstractFloat
    } <: AbstractPompObject{T,P,A,X0,X,Y,F,U}
    pompobj::PompObject{T,P,A,X0,X,Y,F,U}
    probes::Vector{<:Function}
    nsim::Integer
    data_probes::Vector{W}
    sim_probes::Matrix{W}
    synth_logLik::W
end

pomp(object::ProbedPompObject) = object.pompobj

"""
    probe(object; probes, nsim, params, args...)

Apply probe functions to data and simulations to compute a synthetic likelihood.

## Arguments
- `probes`: vector of probe functions, each taking a vector of observations and returning a scalar or vector
- `nsim`: number of simulations
- `params`: parameters
"""
probe(
    object::ValidPompData;
    probes::Vector{<:Function},
    nsim::Integer = 100,
    params::P = coef(object),
    args...,
) where {P<:NamedTuple} = begin
    object = pomp(object; params=params, args...)

    # Compute probes on data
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
    nprobes = length(data_probe_vals)

    # Compute probes on simulations
    sim_probe_vals = Matrix{Float64}(undef, nsim, nprobes)
    for i in 1:nsim
        sim = simulate(object; nsim=1, params=params)
        sim_y = obs(sim[1])
        idx = 1
        for pfn in probes
            result = pfn(sim_y)
            if result isa Number
                sim_probe_vals[i, idx] = Float64(result)
                idx += 1
            else
                for v in result
                    sim_probe_vals[i, idx] = Float64(v)
                    idx += 1
                end
            end
        end
    end

    # Compute synthetic log-likelihood (multivariate normal)
    synth_ll = compute_synth_loglik(data_probe_vals, sim_probe_vals)

    ProbedPompObject(
        pomp(object),
        probes,
        nsim,
        data_probe_vals,
        sim_probe_vals,
        synth_ll
    )
end

probe(_...) = error("Incorrect call to `probe`.")

"""
    compute_synth_loglik(data_probes, sim_probes)

Compute synthetic log-likelihood using Campbell's robust covariance estimation.
Matches R pomp's `synth_lik.c` implementation (Krzanowski 1988, p. 231).
"""
function compute_synth_loglik(
    data_probes::Vector{Float64},
    sim_probes::Matrix{Float64},
)
    nrow, ncol = size(sim_probes)
    if nrow <= ncol
        return -Inf
    end

    α_camp = 2.0
    β_camp = 1.25
    half_log_det = ncol * log(sqrt(2π))

    # Work on copies
    y1 = copy(sim_probes)  # nrow × ncol
    ydat = copy(data_probes)

    # Step 1: Center and standardize each column
    col_means = vec(mean(y1, dims=1))
    for j in 1:ncol
        y1[:, j] .-= col_means[j]
    end
    col_sds = Vector{Float64}(undef, ncol)
    for j in 1:ncol
        col_sds[j] = sqrt(sum(y1[:, j] .^ 2) / (nrow - 1))
        if col_sds[j] <= 0 || !isfinite(col_sds[j])
            return -Inf
        end
        y1[:, j] ./= col_sds[j]
    end

    # Step 2: QR decomposition and backsolve
    y2 = copy(y1)
    F1 = qr(y2)
    R1 = Matrix(F1.R)  # ncol × ncol upper triangular
    # y1 = y1 * R1^{-1} (right-side solve)
    y1 = y1 / UpperTriangular(R1)

    # Step 3: Compute Campbell weights (Mahalanobis distances)
    d0 = sqrt(Float64(ncol)) + α_camp / sqrt(2.0)
    w = Vector{Float64}(undef, nrow)
    wbar = 0.0
    for i in 1:nrow
        d = sqrt((nrow - 1) * sum(y1[i, :] .^ 2))
        if d > d0
            x = d - d0
            w[i] = exp(-0.5 * x^2 / β_camp) * d0 / d
        else
            w[i] = 1.0
        end
        wbar += w[i]^2
    end
    wbar = sqrt(wbar - 1.0)
    if wbar <= 0 || !isfinite(wbar)
        return -Inf
    end

    # Step 4: Reset y1 to original data, compute weighted means, re-center, weight, standardize
    y1 .= sim_probes
    w_sum = sum(w)
    if w_sum <= 0
        return -Inf
    end
    for j in 1:ncol
        wmean_j = sum(w[i] * y1[i, j] for i in 1:nrow) / w_sum
        y1[:, j] .-= wmean_j
        ydat[j] -= wmean_j
    end

    for j in 1:ncol
        d = sqrt(sum(y1[:, j] .^ 2) / (nrow - 1))
        if d <= 0 || !isfinite(d)
            return -Inf
        end
        for i in 1:nrow
            y1[i, j] = w[i] * y1[i, j] / (d * wbar)
        end
        ydat[j] /= d
        half_log_det += log(d)
    end

    # Step 5: Second QR decomposition and backsolve
    F2 = qr(y1)
    R2 = Matrix(F2.R)  # ncol × ncol upper triangular
    # ydat = R2^{-T} * ydat (left-side solve with transpose)
    ydat = UpperTriangular(R2)' \ ydat

    # Step 6: Accumulate log|diag(R2)| into half_log_det
    for j in 1:ncol
        rjj = abs(R2[j, j])
        if rjj <= 0
            return -Inf
        end
        half_log_det += log(rjj)
    end

    # Compute log-likelihood
    rss = sum(ydat .^ 2)
    loglik = -0.5 * rss - half_log_det
    isfinite(loglik) ? loglik : -Inf
end

using LinearAlgebra: dot
