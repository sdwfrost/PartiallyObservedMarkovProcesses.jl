using LinearAlgebra: cholesky, Symmetric

"""
    mvn_diag_rw(; kwargs...)

Create a diagonal multivariate normal random walk proposal.
Each keyword argument specifies a parameter name and its random walk SD.

Returns a function `(params::NamedTuple) -> NamedTuple` that proposes new parameters.

## Example
```julia
proposal = mvn_diag_rw(r=0.02, K=5.0)
new_params = proposal(params)
```
"""
mvn_diag_rw(; kwargs...) = begin
    sds = NamedTuple(kwargs)
    names = keys(sds)
    function(params::NamedTuple)
        vals = NamedTuple{names}(
            Float64(params[nm]) + Float64(sds[nm]) * randn()
            for nm in names
        )
        merge(params, vals)
    end
end

"""
    mvn_rw(rw_var)

Create a multivariate normal random walk proposal with a full covariance matrix.

`rw_var` should be a NamedTuple of NamedTuples representing the variance-covariance matrix,
or a `Matrix` paired with parameter names.

## Example (NamedTuple form)
```julia
proposal = mvn_rw((r=(r=0.01, K=0.005), K=(r=0.005, K=1.0)))
new_params = proposal(params)
```

## Example (Matrix form)
```julia
proposal = mvn_rw([0.01 0.005; 0.005 1.0], :r, :K)
new_params = proposal(params)
```
"""
mvn_rw(rw_var::NamedTuple) = begin
    names = keys(rw_var)
    n = length(names)
    Σ = Matrix{Float64}(undef, n, n)
    for (i, ni) in enumerate(names)
        row = rw_var[ni]
        for (j, nj) in enumerate(names)
            Σ[i, j] = Float64(row[nj])
        end
    end
    L = cholesky(Symmetric(Σ)).L
    function(params::NamedTuple)
        z = randn(n)
        δ = L * z
        vals = NamedTuple{names}(Float64(params[nm]) + δ[i] for (i, nm) in enumerate(names))
        merge(params, vals)
    end
end

mvn_rw(Σ::AbstractMatrix, names::Symbol...) = begin
    n = length(names)
    @assert size(Σ) == (n, n) "Covariance matrix dimensions must match number of parameter names."
    L = cholesky(Symmetric(Matrix{Float64}(Σ))).L
    nms = Tuple(names)
    function(params::NamedTuple)
        z = randn(n)
        δ = L * z
        vals = NamedTuple{nms}(Float64(params[nm]) + δ[i] for (i, nm) in enumerate(nms))
        merge(params, vals)
    end
end
