using PartiallyObservedMarkovProcesses
import PartiallyObservedMarkovProcesses as POMP
using Test

@info "partrans tests"

@testset verbose=true "partrans" begin

    @testset "log_trans roundtrip" begin
        p = (r=2.0, K=100.0, σ=0.5)
        pt = parameter_trans(log=(:r, :K))
        obj = pomp(
            nothing,
            t0=0, times=[1],
            params=p,
            partrans=pt
        )
        p_est = partrans(obj; params=p, dir=:toest)
        @test p_est.r ≈ log(2.0)
        @test p_est.K ≈ log(100.0)
        @test p_est.σ ≈ 0.5  # unchanged
        p_back = partrans(obj; params=p_est, dir=:fromest)
        @test p_back.r ≈ p.r atol=1e-12
        @test p_back.K ≈ p.K atol=1e-12
        @test p_back.σ ≈ p.σ atol=1e-12
    end

    @testset "logit_trans roundtrip" begin
        p = (ρ=0.3, k=10.0)
        pt = parameter_trans(logit=(:ρ,))
        obj = pomp(
            nothing,
            t0=0, times=[1],
            params=p,
            partrans=pt
        )
        p_est = partrans(obj; params=p, dir=:toest)
        @test p_est.ρ ≈ log(0.3 / 0.7)
        @test p_est.k ≈ 10.0
        p_back = partrans(obj; params=p_est, dir=:fromest)
        @test p_back.ρ ≈ p.ρ atol=1e-12
        @test p_back.k ≈ p.k atol=1e-12
    end

    @testset "barycentric_trans roundtrip" begin
        p = (S₀=0.9, I₀=0.01, R₀=0.09, β=0.5)
        pt = parameter_trans(barycentric=(:S₀, :I₀, :R₀))
        obj = pomp(
            nothing,
            t0=0, times=[1],
            params=p,
            partrans=pt
        )
        p_est = partrans(obj; params=p, dir=:toest)
        p_back = partrans(obj; params=p_est, dir=:fromest)
        @test p_back.S₀ ≈ p.S₀ atol=1e-10
        @test p_back.I₀ ≈ p.I₀ atol=1e-10
        @test p_back.R₀ ≈ p.R₀ atol=1e-10
        @test p_back.β ≈ p.β atol=1e-12
        # Should sum to 1 after round-trip
        @test p_back.S₀ + p_back.I₀ + p_back.R₀ ≈ 1.0 atol=1e-10
    end

    @testset "composed transforms" begin
        p = (r=2.0, K=100.0, ρ=0.3, σ=0.5)
        pt = parameter_trans(log=(:r, :K), logit=(:ρ,))
        obj = pomp(
            nothing,
            t0=0, times=[1],
            params=p,
            partrans=pt
        )
        p_est = partrans(obj; params=p, dir=:toest)
        @test p_est.r ≈ log(2.0)
        @test p_est.K ≈ log(100.0)
        @test p_est.ρ ≈ log(0.3 / 0.7)
        @test p_est.σ ≈ 0.5
        p_back = partrans(obj; params=p_est, dir=:fromest)
        @test p_back.r ≈ p.r atol=1e-12
        @test p_back.K ≈ p.K atol=1e-12
        @test p_back.ρ ≈ p.ρ atol=1e-12
    end

    @testset "no partrans" begin
        p = (r=2.0, K=100.0)
        obj = pomp(
            nothing,
            t0=0, times=[1],
            params=p
        )
        @test partrans(obj; params=p, dir=:toest) === p
        @test partrans(obj; params=p, dir=:fromest) === p
    end

end
