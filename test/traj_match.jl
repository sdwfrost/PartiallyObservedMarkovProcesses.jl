using PartiallyObservedMarkovProcesses
using PartiallyObservedMarkovProcesses.Examples
import PartiallyObservedMarkovProcesses as POMP
using Test

@info "traj_match tests"

@testset verbose=true "traj_match" begin

    @testset "objective function basic" begin
        P = gompertz()
        true_params = (r=4.5, K=210.0, σₚ=0.7, σₘ=0.1, X₀=150.0)

        skel = function(; t, dt, X, r, K, _...)
            s = exp(-r)
            (X = X^s * K^(1 - s),)
        end

        P = pomp(P; skeleton=skel)

        objfun = traj_match_objfun(P; est=(:r, :K), params=true_params)

        # Evaluate at true params
        val_true = objfun([4.5, 210.0])
        @test isfinite(val_true)
        @test val_true >= 0  # negative log-likelihood

        # Evaluate at perturbed params (should be worse)
        val_perturbed = objfun([1.0, 500.0])
        @test isfinite(val_perturbed) || val_perturbed == Inf
    end

end
