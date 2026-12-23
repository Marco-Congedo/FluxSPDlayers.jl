using Test
using LinearAlgebra, Random
using ChainRulesCore#: ChainRulesCore, NoTangent, rrule, @thunk
using ChainRulesTestUtils#: test_rrule, ⊢
using ChainRulesSPD
using Flux
using Zygote
using FluxSPDlayers

import FluxSPDlayers: bidmap_forward
import FluxSPDlayers: Phi, Phi_inv, block_norm, alcp_check!, η, bimap_batch, 
                  orthogonality_error, _bimap_qr, _istriv
import FluxSPDlayers: choact_batch, _choact_params
import FluxSPDlayers: coshact_batch
import FluxSPDlayers: eqeig_batch
import FluxSPDlayers: ledwol_batch
import FluxSPDlayers: normat_batch
import FluxSPDlayers: norscal_batch
import FluxSPDlayers: polyact_batch
import FluxSPDlayers: powcho_batch
import FluxSPDlayers: stanh_batch

function random_spd_batch(::Type{T}, n::Int, nb::Int) where {T<:AbstractFloat}
    X = Array{T}(undef, n, n, nb)
    for b in 1:nb
        R = randn(T, n, n)
        X[:, :, b] = R' * R + I          # I works directly, no Matrix{T}(I,n,n) needed
    end
    return X
end




include("test_BiMap.jl")
include("test_DA_BiMap.jl")

include("test_BiDMap.jl")
include("test_DA_BiDMap.jl")

include("test_ChoAct.jl")
include("test_DA_ChoAct.jl")

include("test_LedWol.jl")
include("test_DA_LedWol.jl")

include("test_NorMat.jl")
include("test_DA_NorMat.jl")

include("test_NorScal.jl")
include("test_DA_NorScal.jl")

include("test_NorPow.jl")
include("test_DA_NorPow.jl")

include("test_PolyAct.jl")
include("test_DA_PolyAct.jl")

include("test_PowCho.jl")
include("test_DA_PowCho.jl")

include("test_Stanh.jl")
include("test_DA_Stanh.jl")

include("test_CoshAct.jl")
include("test_EqEig.jl")
include("test_IdEig.jl")
include("test_LogEig.jl")
include("test_ReEig.jl")

include("test_FlattenSPD.jl")

