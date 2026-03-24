module PartiallyObservedMarkovProcesses

import PartiallyObservedMarkovProcesses as POMP

using LinearAlgebra
using Statistics

## Time is the (abstract) type for times.
const Time = Union{Int64,Float64}
const RealTime = Float64
const RealTimeGPU = Float32

## LogLik is the type for log likelihoods, etc.
## We may at some point need more precision....
const LogLik = Float64
const LogLikGPU = Float32

include("reshape.jl")

export pomp, PompObject, AbstractPompObject
include("pomp.jl")

export times, timezero, obs, init_state, states, coef, loglik, traces
include("helpers.jl")

export rinit, rinit!
include("rinit.jl")

export rprocess, rprocess!
include("rprocess.jl")

export euler, discrete_time, onestep
include("plugins.jl")

export vectorfield
include("flow.jl")

export rmeasure
include("rmeasure.jl")

export logdmeasure, logdmeasure!
include("logdmeasure.jl")

export rprior
include("rprior.jl")

export logdprior, logdprior!
include("logdprior.jl")

export simulate, simulate_array
include("simulate.jl")

export pfilter
include("pfilter.jl")

export partrans, parameter_trans, log_trans, logit_trans, barycentric_trans, compose_transform
include("partrans.jl")

export trajectory
include("trajectory.jl")

export mif2, rw_sd, Mif2dPompObject
include("mif2.jl")

export mvn_diag_rw, mvn_rw
include("proposals.jl")

export pmcmc, PmcmcdPompObject
include("pmcmc.jl")

export traj_match_objfun
include("traj_match.jl")

export probe, ProbedPompObject
include("probes.jl")

export probe_mean, probe_var, probe_sd, probe_acf, probe_ccf, probe_quantile, probe_period
include("basic_probes.jl")

export abc, AbcdPompObject
include("abc.jl")

export probe_match_objfun
include("probe_match.jl")

export bsmc2, Bsmc2dPompObject
include("bsmc2.jl")

export enkf, eakf, EnkfdPompObject
include("enkf.jl")

export wpfilter, WpfilterdPompObject
include("wpfilter.jl")

export melt
include("melt.jl")

# submodule Examples
include("examples/Examples.jl")

end # module
