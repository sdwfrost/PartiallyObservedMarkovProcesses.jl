using LinearAlgebra: I as Id, Symmetric, inv, svd, cholesky, dot, det, diagm

struct EnkfdPompObject{
    T,P,A,X0,X,Y,F,U,
    W <: AbstractFloat
    } <: AbstractPompObject{T,P,A,X0,X,Y,F,U}
    pompobj::PompObject{T,P,A,X0,X,Y,F,U}
    Np::Integer
    pred_mean::Vector{NamedTuple}
    filt_mean::Vector{NamedTuple}
    forecast::Vector{NamedTuple}
    cond_logLik::Vector{W}
    logLik::W
    method::Symbol
end

pomp(object::EnkfdPompObject) = object.pompobj

"""
    enkf(object; Np, params, args...)

Ensemble Kalman Filter (perturbed observations variant).

Requires `emeasure` and `vmeasure` model components.

## Arguments
- `Np`: ensemble size
- `params`: parameters
"""
enkf(
    object::ValidPompData;
    Np::Integer,
    params::P = coef(object),
    args...,
) where {P<:NamedTuple} = begin
    object = pomp(object; params=params, args...)
    enkf_internal(object, Np, :enkf)
end

"""
    eakf(object; Np, params, args...)

Ensemble Adjustment Kalman Filter.

Like `enkf` but uses deterministic adjustment instead of perturbed observations.
"""
eakf(
    object::ValidPompData;
    Np::Integer,
    params::P = coef(object),
    args...,
) where {P<:NamedTuple} = begin
    object = pomp(object; params=params, args...)
    enkf_internal(object, Np, :eakf)
end

enkf(_...) = error("Incorrect call to `enkf`.")
eakf(_...) = error("Incorrect call to `eakf`.")

function enkf_internal(
    object::PompObject,
    Np::Integer,
    method::Symbol,
)
    emeas = object.emeasure
    vmeas = object.vmeasure
    if isnothing(emeas)
        error("enkf/eakf requires an `emeasure` component.")
    end
    if isnothing(vmeas)
        error("enkf/eakf requires a `vmeasure` component.")
    end

    params = coef(object)
    t = POMP.times(object)
    t0 = timezero(object)
    y = obs(object)
    ntimes = length(t)
    ud = object.userdata

    # Initialize ensemble from rinit
    x0 = POMP.rinit(object; t0=t0, params=params, nsim=Np)
    ensemble = [x0[1, j] for j in 1:Np]

    state_names = keys(ensemble[1])
    nstate = length(state_names)

    pred_mean = Vector{NamedTuple}(undef, ntimes)
    filt_mean = Vector{NamedTuple}(undef, ntimes)
    forecast_obs = Vector{NamedTuple}(undef, ntimes)
    cond_logLik = Vector{Float64}(undef, ntimes)

    tprev = t0

    for k in eachindex(t)
        # Advance ensemble (prediction step)
        for j in 1:Np
            x0_arr = reshape([ensemble[j]], 1, 1)
            xnew = POMP.rprocess(object;
                x0=x0_arr,
                t0=tprev,
                times=[t[k]],
                params=params
            )
            ensemble[j] = xnew[1, 1, 1]
        end

        # Build state matrix X: nstate × Np
        X_mat = Matrix{Float64}(undef, nstate, Np)
        for j in 1:Np
            for (i, nm) in enumerate(state_names)
                X_mat[i, j] = Float64(ensemble[j][nm])
            end
        end

        # Prediction mean: pm = rowMeans(X)
        pm = vec(mean(X_mat, dims=2))  # nstate
        pred_mean[k] = NamedTuple{Tuple(state_names)}(Tuple(pm))

        # Forecast ensemble: Y = emeasure(X)
        ey = [emeas(; t=t[k], ensemble[j]..., params..., ud...) for j in 1:Np]
        obs_names = keys(ey[1])
        nobs = length(obs_names)

        Y_mat = Matrix{Float64}(undef, nobs, Np)
        for j in 1:Np
            for (i, nm) in enumerate(obs_names)
                Y_mat[i, j] = Float64(ey[j][nm])
            end
        end

        # Forecast mean: ym = rowMeans(Y)
        ym = vec(mean(Y_mat, dims=2))  # nobs
        forecast_obs[k] = NamedTuple{Tuple(obs_names)}(Tuple(ym))

        # R: measurement noise covariance evaluated at prediction mean
        R = vmeas(; t=t[k], pred_mean[k]..., params..., ud...)
        R_mat = if R isa AbstractMatrix
            Matrix{Float64}(R)
        else
            Matrix{Float64}([Float64(R[ni][nj]) for ni in obs_names, nj in obs_names])
        end

        # sqrtR = lower Cholesky factor of R
        sqrtR = try
            cholesky(Symmetric(R_mat)).L
        catch
            Matrix{Float64}(sqrt.(max.(R_mat, 0.0)))
        end

        # Observed data vector
        y_obs = [Float64(y[k][nm]) for nm in obs_names]
        resid = y_obs .- ym

        if method == :enkf
            # === EnKF (matching R kalman.R lines 228-283) ===

            # Center ensembles
            X_cen = X_mat .- pm     # nstate × Np
            Y_cen = Y_mat .- ym     # nobs × Np

            # Forecast variance: fv = Y*Y'/(Np-1) + R
            fv = (Y_cen * Y_cen') / (Np - 1) + R_mat   # nobs × nobs

            # Cross-covariance: vyx = Y*X'/(Np-1)  (nobs × nstate)
            vyx = (Y_cen * X_cen') / (Np - 1)

            # Kalman gain via SVD of fv
            svdS = svd(fv)
            # Kt = U * (U' * vyx) / d   →  nobs × nstate
            Kt = svdS.U * (diagm(1.0 ./ svdS.S) * (svdS.U' * vyx))

            # Conditional log-likelihood via SVD
            # sum(dnorm(U'*resid, 0, sqrt(d), log=TRUE))
            z = svdS.U' * resid
            cond_logLik[k] = sum(
                -0.5 * log(2π) - 0.5 * log(svdS.S[i]) - 0.5 * z[i]^2 / svdS.S[i]
                for i in 1:nobs
            )

            # Artificial noise: Ek = sqrtR * randn(nobs, Np)
            Ek = sqrtR * randn(nobs, Np)

            # Update: X = (X_cen + pm) + Kt' * (resid + Ek - Y_cen)
            # R: X <- X + pm + crossprod(Kt, resid + Ek - Y)
            # where X was centered, so X + pm = X_orig
            X_updated = X_cen .+ pm .+ Kt' * (resid .+ Ek .- Y_cen)

            for j in 1:Np
                ensemble[j] = NamedTuple{Tuple(state_names)}(Tuple(X_updated[:, j]))
            end

        else  # :eakf
            # === EAKF (matching R kalman.R lines 437-504) ===

            # Center ensembles
            X_cen = X_mat .- pm     # nstate × Np
            Y_cen = Y_mat .- ym     # nobs × Np

            # Prediction variance: pv = X*X'/(Np-1)
            pv = (X_cen * X_cen') / (Np - 1)  # nstate × nstate

            # SVD of prediction variance
            svdV = svd(pv)
            Qv = svdV.U          # nstate × nstate
            Dv = svdV.S          # nstate vector (eigenvalues)

            # C' = V^{-1} * X*Y'/(Np-1)   (nstate × nobs)
            # R: Ct <- solve(pv, tcrossprod(X, Y)) / (Np-1)
            Ct = try
                pv \ ((X_cen * Y_cen') / (Np - 1))
            catch
                # Fallback with pseudoinverse
                svdV.U * diagm(1.0 ./ max.(Dv, 1e-20)) * svdV.Vt * ((X_cen * Y_cen') / (Np - 1))
            end

            # Forecast at prediction mean (for log-likelihood)
            forecast_at_mean = emeas(; t=t[k], pred_mean[k]..., params..., ud...)
            forecast_vec = [Float64(forecast_at_mean[nm]) for nm in obs_names]
            resid_eakf = y_obs .- forecast_vec

            # R^{-1}
            Ri = inv(Symmetric(R_mat))

            # Forecast variance for log-likelihood: w = C*V*C' + R
            # R: ww <- crossprod(svdV$u, Ct)   # Qv' * Ct  (nstate × nobs)
            ww = Qv' * Ct                      # nstate × nobs
            # w = Ct' * diag(Dv) * ww + R
            # R: w <- crossprod(ww, svdV$d * ww) + R
            w_mat = ww' * diagm(Dv) * ww + R_mat   # nobs × nobs
            svdW = svd(w_mat)

            # Conditional log-likelihood: sum(dnorm(U'*resid, 0, sqrt(d)))
            z = svdW.U' * resid_eakf
            cond_logLik[k] = sum(
                -0.5 * log(2π) - 0.5 * log(svdW.S[i]) - 0.5 * z[i]^2 / svdW.S[i]
                for i in 1:nobs
            )

            # Compute U matrix: u = D_V^{1/2} * Q_V' * C' * R^{-1} * C * Q_V * D_V^{1/2}
            # R: u <- sqrt(svdV$d) * ww  →  broadcasting sqrt(Dv) across rows of ww
            u_mid = diagm(sqrt.(max.(Dv, 0.0))) * ww   # nstate × nobs
            # u = u_mid * Ri * u_mid'
            u_mat = u_mid * Ri * u_mid'                 # nstate × nstate
            svdU = svd(u_mat)
            Qu = svdU.U          # nstate × nstate
            Du = svdU.S          # nstate vector

            # Adjustment matrix B:
            # B = Qv * D_V^{1/2} * Qu * (I+Du)^{-1/2} * D_V^{-1/2} * Qv'
            # R: b <- svdV$u %*% (sqrt(svdV$d) * svdU$u) %*%
            #         (1/sqrt(1 + svdU$d) / sqrt(svdV$d) * t(svdV$u))
            sqrtDv = sqrt.(max.(Dv, 0.0))
            inv_sqrtDv = [d > 0 ? 1.0/d : 0.0 for d in sqrtDv]

            # Left part: Qv * diag(sqrt(Dv)) * Qu   (nstate × nstate)
            left = Qv * diagm(sqrtDv) * Qu
            # Right part: diag(1/sqrt(1+Du)) * diag(1/sqrt(Dv)) * Qv'   (nstate × nstate)
            right = diagm(1.0 ./ sqrt.(1.0 .+ Du)) * diagm(inv_sqrtDv) * Qv'
            B = left * right

            # Kalman gain: K = B*V*B' * C' * R^{-1}
            K_eakf = B * pv * B' * Ct * Ri

            # Filter mean: fm = pm + K * resid
            fm = pm .+ K_eakf * resid_eakf

            # Update ensemble: X = B*(X-pm) + fm
            X_updated = B * X_cen .+ fm

            for j in 1:Np
                ensemble[j] = NamedTuple{Tuple(state_names)}(Tuple(X_updated[:, j]))
            end
        end

        # Compute filter mean
        filt_vals = Dict{Symbol,Float64}()
        for nm in state_names
            filt_vals[nm] = mean(Float64(ensemble[j][nm]) for j in 1:Np)
        end
        filt_mean[k] = NamedTuple{Tuple(state_names)}(filt_vals[nm] for nm in state_names)

        tprev = t[k]
    end

    EnkfdPompObject(
        object,
        Np,
        pred_mean,
        filt_mean,
        forecast_obs,
        cond_logLik,
        sum(cond_logLik),
        method
    )
end
