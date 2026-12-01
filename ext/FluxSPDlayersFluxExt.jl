module FluxSPDlayersFluxExt

using FluxSPDlayers
using Flux
using Optimisers

# ------------------------------------------------------------------
#  Register Layers with Flux (include only parameters to be learnt)
# ------------------------------------------------------------------

Flux.@layer FluxSPDlayers.DA_NorPow trainable=(domains,)
Flux.@layer FluxSPDlayers.DA_NorScal trainable=(domains,)
Flux.@layer FluxSPDlayers.DA_NorMat trainable=(domains,)
Flux.@layer FluxSPDlayers.DA_LedWol trainable=(domains,)
Flux.@layer FluxSPDlayers.DA_ChoAct trainable=(domains,)
Flux.@layer FluxSPDlayers.DA_BiMap trainable=(domains,)
Flux.@layer FluxSPDlayers.DA_BiDMap trainable=(domains,)
Flux.@layer FluxSPDlayers.DA_PolyAct trainable=(domains,)
Flux.@layer FluxSPDlayers.DA_PowCho trainable=(domains,)
Flux.@layer FluxSPDlayers.DA_Stanh trainable=(domains,)


Flux.@layer FluxSPDlayers.CoshAct trainable=()
Flux.@layer FluxSPDlayers.ChoAct trainable=(a_raw, b_raw, e_raw, μ,)
Flux.@layer FluxSPDlayers.BiDMap trainable=(d_raw,)
Flux.@layer FluxSPDlayers.BiMap
Flux.trainable(l::FluxSPDlayers.BiMap) = l.optim === :trivialization ? (A = l.A, B = l.B) : (U = l.U,)
Flux.@layer FluxSPDlayers.EqEig trainable=()
Flux.@layer FluxSPDlayers.IdEig trainable=()
Flux.@layer FluxSPDlayers.LedWol trainable=(w, b,)
Flux.@layer FluxSPDlayers.LogEig trainable=()
Flux.@layer FluxSPDlayers.NorMat trainable=(M,)
Flux.@layer FluxSPDlayers.NorPow trainable=(p,)
Flux.@layer FluxSPDlayers.NorScal trainable=(c_raw,)
Flux.@layer FluxSPDlayers.PolyAct trainable=(α,)
Flux.@layer FluxSPDlayers.PowCho trainable=(λ,)
Flux.@layer FluxSPDlayers.ReEig trainable=()
Flux.@layer FluxSPDlayers.Stanh trainable=(w, b, raw_a,)
Flux.@layer FluxSPDlayers.FlattenSPD trainable=()


############################################################################################
# Adaptive Localized Cayley Parametrization (ALCP, Kume & Yamada, IEEE Access 2024) of the
# layers optimized on the Stiefel manifold by the generalized left-localized Cayley
# trivialization: recentering of the center point S and restart of the optimiser.
#
#   recenter_stiefel!(chain)   recenter the Stiefel layers of a Chain (no optimiser involved)
#   recset_stiefel!(m, st)     recenter + reset the optimiser state of A and B, for every
#                              trivialized BiMap found in the tree (Algorithm 1, lines 9-14
#                              and restart of the Euclidean optimiser)
#   alcp!(st, m; domain)       one ALCP iteration: test the restarting condition (Eqs. 6, 17)
#                              for every trivialized BiMap and, if it holds, recset_stiefel!
#                              With `domain=d`, the domain-aware layers (DA_BiMap) are
#                              restricted to the layer of domain d (the only one updated by a
#                              batch of domain d)
#   update_aclp!               wrap a call to Flux.update and to alcp!
#
# `m` is a model and `st` the state tree built from it by Flux.setup; matching subtrees can be
# passed (e.g. net.spd_layers and opt_state.spd_layers).
############################################################################################

FluxSPDlayers.recenter_stiefel!(layers::Flux.Chain) =
    foreach(l -> FluxSPDlayers.isstiefel(l) && FluxSPDlayers.recenter_stiefel!(l), layers.layers)

# Fresh state for one array; the rule (and any adjust!-ed η) is kept.
# For Adam-type rules this also restarts the bias-correction counters.
reset_leaf!(leaf::Optimisers.Leaf, x) = (leaf.state = Optimisers.init(leaf.rule, x); nothing)

const _MISMATCH = "recset_stiefel!/alcp!: the optimiser state does not match the model. " *
    "Pass the model with the state tree that Flux.setup built from it, " *
    "or matching subtrees (e.g. net.spd_layers and opt_state.spd_layers)."

# true if the layer is optimized on the Stiefel manifold
_isstiefel(m) = applicable(FluxSPDlayers.isstiefel, m) && FluxSPDlayers.isstiefel(m) === true

# The state of a trivialized BiMap must hold the optimiser leaves of A and B
function _check_state(st)
    ok = st isa NamedTuple &&
         get(st, :A, nothing) isa Optimisers.Leaf &&
         get(st, :B, nothing) isa Optimisers.Leaf
    ok || throw(ArgumentError(_MISMATCH))
    return nothing
end

############################################################################################
# One BiMap: recenter it and reset the moments of its A and B only
############################################################################################
function _recset_bimap!(l::FluxSPDlayers.BiMap, st)
    FluxSPDlayers._istriv(l) || return nothing
    _check_state(st)                             # check before touching anything
    FluxSPDlayers.recenter_stiefel!(l)               # U unchanged, A = 0, ℓ += 1, usage = 0
    reset_leaf!(st.A, l.A)
    reset_leaf!(st.B, l.B)
    return nothing
end

# (BiMap, NamedTuple) is declared apart to be more specific than (m, st::NamedTuple) below
FluxSPDlayers.recset_stiefel!(l::FluxSPDlayers.BiMap, st::NamedTuple) = _recset_bimap!(l, st)

# A BiMap whose state is not a NamedTuple is a mismatch, not something to skip
FluxSPDlayers.recset_stiefel!(l::FluxSPDlayers.BiMap, st) = _recset_bimap!(l, st)


# Normalize `domain` to a collection of domain ids. Duplicates are dropped, so that a layer's
# usage counter can never advance twice in one call.
_domain_ids(d::Integer) = (Int(d),)
_domain_ids(d::AbstractVector{<:Integer}) = unique(d)

############################################################################################
# Walk the model and its state tree together. `act!(l, st)` is called on every BiMap layer
# optimized on the Stiefel manifold (`isstiefel` true) with its state, and must return true
# if it has recentered the layer. `counts` = [number of Stiefel layers found, number of
# layers recentered].
#   - anything with named fields (Chain, NamedTuple, DA_BiMap, DomainNet, ...): the state has
#     the same keys as the fields of the model;
#   - tuples and vectors: the state mirrors them element by element;
#   - everything else (arrays, functions, activations, stateless layers): nothing to do.
# If `domain` is an integer, a DA_BiMap is restricted to the layer of that domain.
############################################################################################
function _walk!(act!, m, st, counts::Vector{Int}, domain=nothing)
    if m isa FluxSPDlayers.BiMap
        if _isstiefel(m)
            counts[1] += 1
            act!(m, st) && (counts[2] += 1)
        end
    elseif m isa Union{Tuple,AbstractVector} && st isa Union{Tuple,AbstractVector}
        length(m) == length(st) || throw(ArgumentError(_MISMATCH))
        for (mᵢ, stᵢ) in zip(m, st)
            _walk!(act!, mᵢ, stᵢ, counts, domain)
        end
    elseif domain !== nothing && m isa FluxSPDlayers.DA_BiMap
        # domain-aware layer: only the layers of the given domain(s) are visited
        (st isa NamedTuple && haskey(st, :domains)) || throw(ArgumentError(_MISMATCH))
        ids = _domain_ids(domain)
        # validate ALL ids before touching anything, so a bad id cannot leave a partial update
        for d in ids
            1 <= d <= m.ndomains ||
                throw(ArgumentError("alcp!: invalid domain id $d. Must be between 1 and $(m.ndomains)."))
        end
        _isstiefel(m) && (counts[1] += 1)
        for d in ids
            _walk!(act!, m.domains[d], st.domains[d], counts, domain)
        end
    elseif st isa NamedTuple
        _isstiefel(m) && (counts[1] += 1)        # containers, e.g. DA_BiMap
        for k in keys(st)
            hasfield(typeof(m), k) || throw(ArgumentError(_MISMATCH))
            _walk!(act!, getfield(m, k), st[k], counts, domain)
        end
    end
    return nothing
end

############################################################################################
# recset_stiefel!: recenter + reset, unconditionally, for all the trivialized BiMap layers
############################################################################################
function _recset_layer!(l::FluxSPDlayers.BiMap, st)
    _recset_bimap!(l, st)
    return FluxSPDlayers._istriv(l)
end

# Anything with named fields (Chain, NamedTuple, DA_BiMap, DomainNet, ...)
function FluxSPDlayers.recset_stiefel!(m, st::NamedTuple)
    _walk!(_recset_layer!, m, st, [0, 0])
    return nothing
end

# Tuples and vectors: the state mirrors them element by element
function FluxSPDlayers.recset_stiefel!(m::Union{Tuple,AbstractVector},
                                   st::Union{Tuple,AbstractVector})
    _walk!(_recset_layer!, m, st, [0, 0])
    return nothing
end

############################################################################################
# alcp!: one iteration of Algorithm 1 for all the trivialized BiMap layers.
# To be called after each optimiser update. For each layer: usage += 1; if
#   ‖Ṽ‖_block > T  and  usage ≥ η(ℓ) = ⌊ℓ/τ⌋^θ        (Eqs. 6 and 17)
# the layer is recentered and the optimiser state of A and B is reset (recset_stiefel!).
# With `domain=d`, a DA_BiMap is restricted to the layer of domain d: the layers of the other
# domains receive no gradient, hence no update, and their usage count must not advance.
# Returns the number of layers that have been recentered.
############################################################################################
function _alcp_layer!(l::FluxSPDlayers.BiMap, st)
    FluxSPDlayers._istriv(l) || return false
    _check_state(st)                             # before alcp_check!, which updates the counters
    FluxSPDlayers.alcp_check!(l) || return false
    FluxSPDlayers.recset_stiefel!(l, st)
    return true
end


# With `domain` = nothing (default): all domains.
#      `domain` = d (integer):       only domain d.
#      `domain` = [d₁, d₂, ...]:     only those domains.
# Layers not specific to a domain (shared layers) are always visited once per call.
function FluxSPDlayers.alcp!(st, m;
                             domain::Union{Nothing,Integer,AbstractVector{<:Integer}} = nothing)
    counts = [0, 0]
    _walk!(_alcp_layer!, m, st, counts, domain)
    counts[1] == 0 &&
        @warn "alcp!: no layer optimized on the Stiefel manifold was found (no layer for which `isstiefel` is true); nothing was done." maxlog=1
    return counts[2]
end

# run a Flux.update! and alcp! in a single call
function FluxSPDlayers.update_alcp!(tree, model, gradient; alcp::Bool = true,
                                    domain::Union{Nothing,Integer,AbstractVector{<:Integer}} = nothing)
    t, m = Flux.update!(tree, model, gradient)
    alcp && FluxSPDlayers.alcp!(tree, model; domain)
    return t, m
end



############################################################################################

end # module
