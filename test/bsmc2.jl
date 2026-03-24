using PartiallyObservedMarkovProcesses
using PartiallyObservedMarkovProcesses.Examples
import PartiallyObservedMarkovProcesses as POMP
using Distributions
using Random
using Test

@info "bsmc2 tests"

@testset verbose=true "bsmc2" begin

    Random.seed!(123123123)

    P = gompertz()
    true_params = (r=4.5, K=210.0, σₚ=0.7, σₘ=0.1, X₀=150.0)

    sim = simulate(P; params=true_params, nsim=1)
    P_data = sim[1]

    @testset "basic bsmc2 run" begin
        P_prior = pomp(P_data;
            rprior=function(; _...)
                (
                    r=rand(Uniform(1.0, 10.0)),
                    K=rand(Uniform(100.0, 500.0)),
                    σₚ=0.7,
                    σₘ=0.1,
                    X₀=150.0
                )
            end
        )

        result = bsmc2(P_prior; Np=20, smooth=0.1, params=true_params)

        @test isa(result, POMP.Bsmc2dPompObject)
        @test length(result.post_params) == 20
        @test length(result.prior_params) == 20
        @test isfinite(result.log_evidence) || result.log_evidence == -Inf
    end

    @testset "bsmc2 melt" begin
        P_prior = pomp(P_data;
            rprior=function(; _...)
                (
                    r=rand(Uniform(1.0, 10.0)),
                    K=rand(Uniform(100.0, 500.0)),
                    σₚ=0.7,
                    σₘ=0.1,
                    X₀=150.0
                )
            end
        )

        result = bsmc2(P_prior; Np=10, smooth=0.1, params=true_params)

        df = melt(result)
        @test size(df, 1) == 10
        @test :r in propertynames(df)
        @test :K in propertynames(df)
    end

end
