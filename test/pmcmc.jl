using PartiallyObservedMarkovProcesses
using PartiallyObservedMarkovProcesses.Examples
import PartiallyObservedMarkovProcesses as POMP
using Distributions
using Random
using Test

@info "pmcmc tests"

@testset verbose=true "pmcmc" begin

    Random.seed!(42424242)

    P = gompertz()
    true_params = (r=4.5, K=210.0, σₚ=0.7, σₘ=0.1, X₀=150.0)

    sim = simulate(P; params=true_params, nsim=1)
    P_data = sim[1]

    @testset "basic pmcmc run" begin
        start_params = (r=4.0, K=200.0, σₚ=0.7, σₘ=0.1, X₀=150.0)

        result = pmcmc(
            P_data;
            Nmcmc=5,
            Np=20,
            proposal=mvn_diag_rw(r=0.1, K=5.0),
            params=start_params
        )

        @test isa(result, POMP.PmcmcdPompObject)
        @test size(result.traces) == (6, 6)  # 5+1 rows, 5 params + logLik
        @test result.Nmcmc == 5
        @test result.Np == 20
        @test result.accepts >= 0
        @test result.accepts <= 5
    end

    @testset "pmcmc traces shape" begin
        start_params = (r=4.0, K=200.0, σₚ=0.7, σₘ=0.1, X₀=150.0)

        result = pmcmc(
            P_data;
            Nmcmc=3,
            Np=10,
            proposal=mvn_diag_rw(r=0.1),
            params=start_params
        )

        tr = result.traces
        @test size(tr, 1) == 4  # 3+1 rows
        @test size(tr, 2) == 6  # 5 params + logLik
    end

    @testset "pmcmc melt" begin
        start_params = (r=4.0, K=200.0, σₚ=0.7, σₘ=0.1, X₀=150.0)

        result = pmcmc(
            P_data;
            Nmcmc=3,
            Np=10,
            proposal=mvn_diag_rw(r=0.1),
            params=start_params
        )

        df = melt(result)
        @test size(df, 1) == 4
        @test :iteration in propertynames(df)
        @test :logLik in propertynames(df)
    end

    @testset "pmcmc with prior" begin
        P_with_prior = pomp(P_data;
            logdprior=function(; r, K, _...)
                r > 0 && K > 0 ? 0.0 : -Inf
            end
        )
        start_params = (r=4.0, K=200.0, σₚ=0.7, σₘ=0.1, X₀=150.0)

        result = pmcmc(
            P_with_prior;
            Nmcmc=3,
            Np=10,
            proposal=mvn_diag_rw(r=0.1, K=5.0),
            params=start_params
        )

        @test isa(result, POMP.PmcmcdPompObject)
    end

end
