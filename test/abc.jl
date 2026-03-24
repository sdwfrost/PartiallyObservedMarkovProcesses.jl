using PartiallyObservedMarkovProcesses
using PartiallyObservedMarkovProcesses.Examples
import PartiallyObservedMarkovProcesses as POMP
using Random
using Test

@info "abc tests"

@testset verbose=true "abc" begin

    Random.seed!(555666777)

    P = gompertz()
    true_params = (r=4.5, K=210.0, σₚ=0.7, σₘ=0.1, X₀=150.0)

    sim = simulate(P; params=true_params, nsim=1)
    P_data = sim[1]

    @testset "basic abc run" begin
        probes = [probe_mean(:pop)]
        scale = [1.0]

        result = abc(
            P_data;
            Nabc=5,
            probes=probes,
            scale=scale,
            epsilon=1000.0,  # wide epsilon for acceptance
            proposal=mvn_diag_rw(r=0.1, K=5.0),
            params=true_params
        )

        @test isa(result, POMP.AbcdPompObject)
        @test size(result.traces, 1) == 6  # 5+1
        @test size(result.traces, 2) == 5  # 5 params
        @test result.accepts >= 0
        @test result.accepts <= 5
    end

    @testset "abc melt" begin
        probes = [probe_mean(:pop)]
        scale = [1.0]

        result = abc(
            P_data;
            Nabc=3,
            probes=probes,
            scale=scale,
            epsilon=1000.0,
            proposal=mvn_diag_rw(r=0.1),
            params=true_params
        )

        df = melt(result)
        @test size(df, 1) == 4
        @test :iteration in propertynames(df)
    end

end
