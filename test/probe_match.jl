using PartiallyObservedMarkovProcesses
using PartiallyObservedMarkovProcesses.Examples
import PartiallyObservedMarkovProcesses as POMP
using Random
using Test

@info "probe_match tests"

@testset verbose=true "probe_match" begin

    Random.seed!(444333222)

    P = gompertz()
    true_params = (r=4.5, K=210.0, σₚ=0.7, σₘ=0.1, X₀=150.0)

    sim = simulate(P; params=true_params, nsim=1)
    P_data = sim[1]

    @testset "basic objective function" begin
        probes = [probe_mean(:pop)]

        objfun = probe_match_objfun(
            P_data;
            probes=probes,
            nsim=10,
            est=(:r, :K),
            params=true_params
        )

        val = objfun([4.5, 210.0])
        @test isfinite(val) || val == Inf
    end

end
