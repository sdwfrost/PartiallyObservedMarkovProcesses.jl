using PartiallyObservedMarkovProcesses
using PartiallyObservedMarkovProcesses.Examples
import PartiallyObservedMarkovProcesses as POMP
using Random
using Statistics: mean, std
using Test

@info "probes tests"

@testset verbose=true "probes" begin

    Random.seed!(111222333)

    @testset "basic probes on known data" begin
        # Create simple data
        data = [(y=Float64(i),) for i in 1:10]
        P = pomp(
            data,
            t0=0, times=collect(1:10),
            params=(a=1.0,)
        )

        # Mean probe
        pm = probe_mean(:y)
        @test pm(data) ≈ 5.5

        # ACF probe
        pacf = probe_acf(:y, lags=1:2)
        acf_vals = pacf(data)
        @test length(acf_vals) == 2

        # Quantile probe
        pq = probe_quantile(:y, probs=[0.5])
        q_vals = pq(data)
        @test length(q_vals) == 1
        @test q_vals[1] ≈ 5.5 atol=0.5
    end

    @testset "probe with simulation" begin
        P = gompertz()
        true_params = (r=4.5, K=210.0, σₚ=0.7, σₘ=0.1, X₀=150.0)

        sim = simulate(P; params=true_params, nsim=1)
        P_data = sim[1]

        probes = [probe_mean(:pop), probe_sd(:pop)]
        result = probe(P_data; probes=probes, nsim=10, params=true_params)

        @test isa(result, POMP.ProbedPompObject)
        @test length(result.data_probes) == 2
        @test size(result.sim_probes) == (10, 2)
        @test isfinite(result.synth_logLik) || result.synth_logLik == -Inf
    end

    @testset "probe_ccf" begin
        data = [(x=sin(Float64(i)), y=cos(Float64(i))) for i in 1:100]
        pccf = probe_ccf(:x, :y, lags=0:2)
        vals = pccf(data)
        @test length(vals) == 3
        @test all(isfinite, vals)
    end

    @testset "probe_period" begin
        # Periodic signal
        data = [(y=sin(2π * i / 10),) for i in 1:100]
        pp = probe_period(:y)
        period = pp(data)
        @test isfinite(period)
        @test abs(period - 10.0) < 2.0  # approximate
    end

end
