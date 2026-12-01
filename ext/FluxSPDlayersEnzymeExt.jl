
module FluxSPDlayersEnzymeExt

using FluxSPDlayers
using Enzyme
using ChainRulesCore
import Enzyme.EnzymeRules as ER

# --- Layers that only hold hyperparameters ---
ER.inactive_type(::Type{<:FluxSPDlayers.LogEig})     = true
ER.inactive_type(::Type{<:FluxSPDlayers.FlattenSPD}) = true

# --- Import the package's ChainRules pullbacks ---
for T in (Float32, Float64)
    @eval begin
        Enzyme.@import_rrule typeof(FluxSPDlayers.stiefel_point) Matrix{$T} Matrix{$T} Matrix{$T}
        Enzyme.@import_rrule typeof(FluxSPDlayers.bimap_batch) Array{$T,3} Matrix{$T} Bool
        Enzyme.@import_rrule typeof(FluxSPDlayers.logr) Array{$T,3}
        Enzyme.@import_rrule typeof(FluxSPDlayers.flattenspd_forward) FluxSPDlayers.FlattenSPD Array{$T,3}
    end
end

# --- logr_relu(X, ϵ): hand-written rule ---
function ER.augmented_primal(
    config::ER.RevConfigWidth{1},
    func::Const{typeof(FluxSPDlayers.logr_relu)},
    ::Type{RT},
    X::Annotation{<:Array{T,3}},
    ϵ::Annotation{T}
) where {RT<:Annotation, T<:AbstractFloat}

    Y, pb = ChainRulesCore.rrule(FluxSPDlayers.logr_relu, X.val, ϵ.val)
    primal = ER.needs_primal(config) ? Y : nothing
    shadow = ER.needs_shadow(config) ? zero(Y) : nothing
    tape = ER.needs_shadow(config) ? (pb, shadow) : nothing

    return ER.AugmentedReturn(primal, shadow, tape)
end

function ER.reverse(
    config::ER.RevConfigWidth{1},
    func::Const{typeof(FluxSPDlayers.logr_relu)},
    ::Type{RT}, tape,
    X::Annotation{<:Array{T,3}},
    ϵ::Annotation{T}
) where {RT<:Annotation, T<:AbstractFloat}

    if tape !== nothing
        pb, Ȳ = tape
        X̄ = ChainRulesCore.unthunk(pb(Ȳ)[2])

        if X isa Duplicated && !(X̄ isa ChainRulesCore.AbstractZero)
            X.dval .+= X̄
        end

        fill!(Ȳ, zero(T))
    end

    return (nothing, ϵ isa Active ? zero(T) : nothing)
end

end # module
