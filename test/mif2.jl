using PartiallyObservedMarkovProcesses
using PartiallyObservedMarkovProcesses.Examples
import PartiallyObservedMarkovProcesses as POMP
using Distributions
using Random
using Test

@info "mif2 tests"

@testset verbose=true "mif2" begin

    Random.seed!(1234567890)

    P = gompertz()
    true_params = (r=4.5, K=210.0, σₚ=0.7, σₘ=0.1, X₀=150.0)

    # Simulate data with true params
    sim = simulate(P; params=true_params, nsim=1)
    P_data = sim[1]

    @testset "basic mif2 run" begin
        # Start with perturbed parameters
        start_params = (r=2.0, K=300.0, σₚ=0.7, σₘ=0.1, X₀=150.0)

        result = mif2(
            P_data;
            Nmif=5,
            Np=50,
            rw_sd=rw_sd(r=0.02, K=0.1),
            cooling_fraction=0.05,
            params=start_params
        )

        @test isa(result, POMP.Mif2dPompObject)
        @test size(result.traces) == (6, 6)  # 5+1 rows, 5 params + logLik
        @test result.Nmif == 5
        @test result.Np == 50
        @test isfinite(result.logLik)
    end

    @testset "mif2 traces shape" begin
        start_params = (r=2.0, K=300.0, σₚ=0.7, σₘ=0.1, X₀=150.0)

        result = mif2(
            P_data;
            Nmif=3,
            Np=20,
            rw_sd=rw_sd(r=0.02),
            params=start_params
        )

        tr = result.traces
        @test size(tr, 1) == 4  # 3+1 rows
        @test size(tr, 2) == 6  # 5 params + logLik
        @test tr[1, 1] ≈ 2.0  # initial r value
    end

    @testset "mif2 continuation" begin
        start_params = (r=2.0, K=300.0, σₚ=0.7, σₘ=0.1, X₀=150.0)

        result1 = mif2(
            P_data;
            Nmif=3,
            Np=20,
            rw_sd=rw_sd(r=0.02, K=0.1),
            params=start_params
        )

        result2 = mif2(result1; Nmif=3)

        # Combined traces should be longer
        @test size(result2.traces, 1) == 7  # 3+1 + 3 = 7 rows
    end

    @testset "mif2 melt" begin
        start_params = (r=2.0, K=300.0, σₚ=0.7, σₘ=0.1, X₀=150.0)

        result = mif2(
            P_data;
            Nmif=3,
            Np=20,
            rw_sd=rw_sd(r=0.02),
            params=start_params
        )

        df = melt(result)
        @test size(df, 1) == 4  # 3+1 rows
        @test :iteration in propertynames(df)
        @test :logLik in propertynames(df)
        @test :r in propertynames(df)
    end

    @testset "mif2 hyperbolic cooling" begin
        start_params = (r=2.0, K=300.0, σₚ=0.7, σₘ=0.1, X₀=150.0)

        result = mif2(
            P_data;
            Nmif=3,
            Np=20,
            rw_sd=rw_sd(r=0.02),
            cooling_type=:hyperbolic,
            cooling_fraction=0.05,
            params=start_params
        )

        @test isa(result, POMP.Mif2dPompObject)
        @test isfinite(result.logLik)
    end

end
