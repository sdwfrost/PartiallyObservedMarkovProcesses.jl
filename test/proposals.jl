using PartiallyObservedMarkovProcesses
import PartiallyObservedMarkovProcesses as POMP
using Random
using Statistics: mean, std
using Test

@info "proposals tests"

@testset verbose=true "proposals" begin

    Random.seed!(999888777)

    @testset "mvn_diag_rw" begin
        p = (r=2.0, K=100.0, σ=0.5)
        proposal = mvn_diag_rw(r=0.1, K=5.0)

        # Should return NamedTuple with same keys
        p_new = proposal(p)
        @test keys(p_new) == keys(p)
        @test p_new.σ == p.σ  # unperturbed parameter unchanged

        # Check variance is approximately correct over many draws
        n = 10000
        r_vals = [proposal(p).r for _ in 1:n]
        @test abs(mean(r_vals) - 2.0) < 0.05
        @test abs(std(r_vals) - 0.1) < 0.02
    end

    @testset "mvn_rw with NamedTuple covariance" begin
        p = (r=2.0, K=100.0)
        Σ = (r=(r=0.01, K=0.0), K=(r=0.0, K=1.0))
        proposal = mvn_rw(Σ)

        p_new = proposal(p)
        @test keys(p_new) == keys(p)

        n = 10000
        draws = [proposal(p) for _ in 1:n]
        r_vals = [d.r for d in draws]
        K_vals = [d.K for d in draws]
        @test abs(mean(r_vals) - 2.0) < 0.05
        @test abs(std(r_vals) - 0.1) < 0.02
        @test abs(mean(K_vals) - 100.0) < 0.5
        @test abs(std(K_vals) - 1.0) < 0.1
    end

    @testset "mvn_rw with Matrix" begin
        p = (a=1.0, b=2.0)
        Σ = [0.04 0.0; 0.0 0.09]
        proposal = mvn_rw(Σ, :a, :b)

        p_new = proposal(p)
        @test keys(p_new) == keys(p)

        n = 10000
        draws = [proposal(p) for _ in 1:n]
        a_vals = [d.a for d in draws]
        b_vals = [d.b for d in draws]
        @test abs(std(a_vals) - 0.2) < 0.02
        @test abs(std(b_vals) - 0.3) < 0.03
    end

end
