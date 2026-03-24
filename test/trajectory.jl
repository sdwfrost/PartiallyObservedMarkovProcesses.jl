using PartiallyObservedMarkovProcesses
using PartiallyObservedMarkovProcesses.Examples
import PartiallyObservedMarkovProcesses as POMP
using Test

@info "trajectory tests"

@testset verbose=true "trajectory" begin

    @testset "discrete map trajectory (Gompertz)" begin
        P = gompertz()
        p1 = (r=4.5, K=210.0, σₚ=0.7, σₘ=0.1, X₀=150.0)

        # Define deterministic Gompertz map as skeleton
        skel = function(; t, dt, X, r, K, _...)
            s = exp(-r)
            (X = X^s * K^(1 - s),)
        end

        traj = trajectory(P; params=p1, skeleton=skel)
        @test size(traj, 1) == length(times(P))
        @test size(traj, 2) == 1
        @test size(traj, 3) == 1
        @test haskey(traj[1, 1, 1], :X)

        # Should converge toward K
        X_final = traj[end, 1, 1].X
        @test X_final > 0
        # For large r, should be near K
        X_values = [traj[k, 1, 1].X for k in axes(traj, 1)]
        @test all(x -> x > 0, X_values)
    end

    @testset "ODE trajectory (DRMCA)" begin
        P = drmca()

        # Use the vectorfield from rprocess as skeleton
        skel = pomp(P).rprocess

        traj = trajectory(P; skeleton=skel)
        @test size(traj, 1) == length(times(P))
        @test haskey(traj[1, 1, 1], :X)
        @test haskey(traj[1, 1, 1], :Y)
    end

    @testset "error without skeleton" begin
        P = gompertz()
        p1 = (r=4.5, K=210.0, σₚ=0.7, σₘ=0.1, X₀=150.0)
        @test_throws ErrorException trajectory(P; params=p1)
    end

end
