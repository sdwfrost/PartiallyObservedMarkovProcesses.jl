using PartiallyObservedMarkovProcesses
import PartiallyObservedMarkovProcesses as POMP
using Distributions
using Random
using Test

@info "enkf tests"

@testset verbose=true "enkf" begin

    Random.seed!(987654321)

    @testset "linear Gaussian model" begin
        # Simple random walk with Gaussian observations
        # x_t = x_{t-1} + N(0, σₚ²)
        # y_t = x_t + N(0, σₘ²)

        σₚ = 1.0
        σₘ = 0.5
        n = 20

        # Generate data
        Random.seed!(42)
        x_true = cumsum(randn(n) .* σₚ)
        y_data = x_true .+ randn(n) .* σₘ
        data = [(y=y_data[i],) for i in 1:n]

        P = pomp(
            data,
            t0=0, times=collect(1:n),
            params=(σₚ=σₚ, σₘ=σₘ, x₀=0.0),
            rinit=function(; x₀, _...)
                (x=x₀ + randn() * 0.1,)
            end,
            rprocess=onestep(
                function(; t, dt, x, σₚ, _...)
                    (x=x + randn() * σₚ * sqrt(dt),)
                end
            ),
            emeasure=function(; x, _...)
                (y=x,)
            end,
            vmeasure=function(; σₘ, _...)
                [σₘ^2;;]  # 1×1 matrix
            end,
            logdmeasure=function(; y, x, σₘ, _...)
                logpdf(Normal(x, σₘ), y)
            end
        )

        result = enkf(P; Np=50)

        @test isa(result, POMP.EnkfdPompObject)
        @test length(result.pred_mean) == n
        @test length(result.filt_mean) == n
        @test length(result.forecast) == n
        @test length(result.cond_logLik) == n
        @test isfinite(result.logLik)
        @test result.method == :enkf
    end

    @testset "eakf" begin
        σₚ = 1.0
        σₘ = 0.5
        n = 10

        Random.seed!(42)
        x_true = cumsum(randn(n) .* σₚ)
        y_data = x_true .+ randn(n) .* σₘ
        data = [(y=y_data[i],) for i in 1:n]

        P = pomp(
            data,
            t0=0, times=collect(1:n),
            params=(σₚ=σₚ, σₘ=σₘ, x₀=0.0),
            rinit=function(; x₀, _...)
                (x=x₀ + randn() * 0.1,)
            end,
            rprocess=onestep(
                function(; t, dt, x, σₚ, _...)
                    (x=x + randn() * σₚ * sqrt(dt),)
                end
            ),
            emeasure=function(; x, _...)
                (y=x,)
            end,
            vmeasure=function(; σₘ, _...)
                [σₘ^2;;]
            end,
            logdmeasure=function(; y, x, σₘ, _...)
                logpdf(Normal(x, σₘ), y)
            end
        )

        result = eakf(P; Np=50)

        @test isa(result, POMP.EnkfdPompObject)
        @test result.method == :eakf
        @test isfinite(result.logLik)
    end

    @testset "enkf melt" begin
        σₚ = 1.0
        σₘ = 0.5
        n = 5

        Random.seed!(42)
        data = [(y=Float64(i),) for i in 1:n]

        P = pomp(
            data,
            t0=0, times=collect(1:n),
            params=(σₚ=σₚ, σₘ=σₘ, x₀=0.0),
            rinit=function(; x₀, _...)
                (x=x₀,)
            end,
            rprocess=onestep(
                function(; t, dt, x, σₚ, _...)
                    (x=x + randn() * σₚ,)
                end
            ),
            emeasure=function(; x, _...)
                (y=x,)
            end,
            vmeasure=function(; σₘ, _...)
                [σₘ^2;;]
            end,
            logdmeasure=function(; y, x, σₘ, _...)
                logpdf(Normal(x, σₘ), y)
            end
        )

        result = enkf(P; Np=20)
        df = melt(result)
        @test size(df, 1) == n
        @test :cond_logLik in propertynames(df)
    end

end
