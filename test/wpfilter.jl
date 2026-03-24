using PartiallyObservedMarkovProcesses
import PartiallyObservedMarkovProcesses as POMP
using Distributions
using Random
using Test

@info "wpfilter tests"

@testset verbose=true "wpfilter" begin

    Random.seed!(263260083)

    rin = function(;x₀,_...)
        d = Poisson(x₀)
        (x=rand(d),)
    end

    rlin = function (;t,a,x,_...)
        d = Poisson(a*x)
        (x=rand(d),)
    end

    rmeas = function (;x,k,_...)
        d = NegativeBinomial(k,k/(k+x))
        (y=rand(d),)
    end

    logdmeas = function (;x,y,k,_...)
        d = NegativeBinomial(k,k/(k+x))
        logpdf(d,y)
    end

    p1 = (a=1.5,k=7.0,x₀=5.0)

    P = simulate(
        t0=0,
        times=0:20,
        params=p1,
        rinit=rin,
        rprocess=discrete_time(rlin,dt=1),
        rmeasure=rmeas,
        logdmeasure=logdmeas
    )
    P_data = P[1]

    @testset "wpfilter trigger=1.0 (always resample)" begin
        result = wpfilter(P_data; Np=100, trigger=1.0, params=p1)

        @test isa(result, POMP.WpfilterdPompObject)
        @test isfinite(result.logLik)
        @test all(result.resampled)  # should resample every step
        @test length(result.eff_sample_size) == 21
        @test length(result.cond_logLik) == 21
    end

    @testset "wpfilter adaptive (trigger < 1.0)" begin
        result = wpfilter(P_data; Np=100, trigger=0.5, params=p1)

        @test isa(result, POMP.WpfilterdPompObject)
        @test isfinite(result.logLik)
        # With trigger=0.5, some steps may not be resampled
        @test length(result.resampled) == 21
    end

    @testset "wpfilter melt" begin
        result = wpfilter(P_data; Np=50, params=p1)

        df = melt(result)
        @test :ess in propertynames(df)
        @test :cond_logLik in propertynames(df)
        @test :resampled in propertynames(df)
    end

    @testset "wpfilter re-run" begin
        result1 = wpfilter(P_data; Np=50, params=p1)
        result2 = wpfilter(result1)

        @test isa(result2, POMP.WpfilterdPompObject)
        @test isfinite(result2.logLik)
    end

end
