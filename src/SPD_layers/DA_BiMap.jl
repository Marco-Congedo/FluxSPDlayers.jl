# ==============================================================
#   Domain-Adaptive Bi-Linear Orthonormal Map:
#
#   Container of ndomains BiMap layers, one per domain (see
#   BiMap.jl). The input X of domain d is mapped by the layer
#   of that domain:
#
#   Y = U_dᵀ X U_d
#
#   The notation is that of BiMap.jl, which follows
#     K. Kume and I. Yamada, "Adaptive Localized Cayley Parametrization
#     for Optimization Over Stiefel Manifold and Its Convergence Rate
#     Analysis", IEEE Access, vol. 12, pp. 31312-31323, 2024.
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - Nov 2025
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct DA_BiMap{F<:AbstractFloat} <: DomainAwareLayer
    domains  :: Vector{BiMap{F}}   # one BiMap layer per domain
    ndomains :: Int                # number of domains
end

# ------------------------------------------------------------------
#  Constructors
# ------------------------------------------------------------------
"""
```julia
1) DA_BiMap(ndomains::Int, N::Int, p::Int; # or: N => p
            type::Type{<:AbstractFloat} = Float64,
            init::Union{Symbol, AbstractMatrix, AbstractVector} = :rand,
            optim::Symbol = :trivialization,
            threaded::Bool = false,
            T::Real = 1.5,
            τ::Integer = 1,
            θ::Integer = 1)

2) DA_BiMap(ndomains::Int, Ns::Vector{Int}, p::Int;
            <same kwargs as method 1)>

3) DA_BiMap(ndomains::Int, N::Int, ps::Vector{Int};
            <same kwargs as method 1)>

4) DA_BiMap(ndomains::Int, Ns::Vector{Int}, ps::Vector{Int};
            <same kwargs as method 1)>
```

[Domain-aware](@ref "SPD Layers") bi-linear orthonormal map. It is a container of `ndomains` [`BiMap`](@ref) layers, one per domain, each learning its own
matrix ``U_d\\in\\textrm{St}(p_d,N_d)`` with orthonormal columns. The layer is called as `l(X, d)`, which applies the layer of domain `d`, ``Y=U_d^TXU_d``, to the batch `X`.

1) All the domains have the same input order `N` and the same output order `p`.
2) The layer of domain `d` has input order `Ns[d]`, and all the domains have the same output order `p`.
3) All the domains have the same input order `N`, and the layer of domain `d` has output order `ps[d]`.
4) The layer of domain `d` has input order `Ns[d]` and output order `ps[d]`.

Each vector argument must have `ndomains` elements, and for every domain the output order must be between 1 and the input order.

**Common Arguments**
- `ndomains`: the number of domains, which must be at least 1.
- `type`: the floating-point number type of the layer parameters and of the input. Default = Float64.
- `init`: the initialization of the layers. It can be
  - a single value, used for all the domains: a symbol (`:rand` or `:eye`) or a matrix with orthonormal columns, the latter requiring all the domains to have the size of the matrix;
  - a vector of `ndomains` elements, the `d`-th being the initialization of the layer of domain `d`, each a symbol or a matrix with orthonormal columns of size `(Ns[d], ps[d])`. Symbols and matrices can be mixed.

  Matrices are converted to `type`. If the size of a matrix does not match its domain, an error is thrown. See [`BiMap`](@ref) for the meaning of the symbols and for the orthonormality requirement. Default = `:rand`.
- `optim`: if it is `:trivialization`, the matrix of every domain is parametrized by the generalized left-localized Cayley trivialization of the Stiefel manifold; with any other value, it is the learnable parameter itself (see [`BiMap`](@ref)). It is the same for all the domains. Default = `:trivialization`.
- `threaded`: if `true`, run some operations in multi-threading mode. It is passed unchanged to the layer of every domain. Default = false.
- `T`, `τ`, `θ`: parameters of the restarting condition of the Adaptive Localized Cayley Parametrization (ALCP) strategy, Eq. (17) of Kume and Yamada (2024), passed unchanged to the layer of every domain
  (see [`BiMap`](@ref)). They are used only if `optim` is `:trivialization`. Default = 1.5, 1, 1. They can be set differently for a domain after construction, e.g., `l.domains[d].alcp.T = 2.0`.

**Adaptive strategy (ALCP)**

Every domain has its own center point ``S_d``, its own coordinates ``V_d`` and its own ALCP state (index ``\\ell`` of the current center point and its usage count), hence the domains are recentered
independently of one another. As in the other layers, `alcp!(opt_state, model)` tests the restarting condition (Eq. 17) and recenters (and resets the optimizer for) the layers that need it.
In domain-aware training only the layer of the domain of the current batch receives a gradient; call `alcp!(opt_state, model; domain=d)` after the update on a batch of domain `d`,
so that only the layer of domain `d` is tested and has its usage count incremented. Without the `domain` keyword all the domains are tested at every call.

!!! details "Constructed Structure"
    
    ```julia
    struct DA_BiMap{F<:AbstractFloat} <: DomainAwareLayer
        domains  :: Vector{BiMap{F}}   # one BiMap layer per domain
        ndomains :: Int                # number of domains
    end
    ```

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
DA_BiMap(ndomains::Int, N::Int, p::Int;
         type::Type{<:AbstractFloat} = Float64,
         init::Union{Symbol, AbstractMatrix, AbstractVector} = :rand,
         optim::Symbol = :trivialization,
         threaded::Bool = false,
         T::Real = 1.5,
         τ::Integer = 1,
         θ::Integer = 1) =
    DA_BiMap(ndomains, fill(N, max(ndomains, 0)), fill(p, max(ndomains, 0));
             type, init, optim, threaded, T, τ, θ)

DA_BiMap(ndomains::Int, dims::Pair{Int, Int}; args...) =
    DA_BiMap(ndomains, dims[1], dims[2]; args...)


DA_BiMap(ndomains::Int, Ns::Vector{Int}, p::Int;
         type::Type{<:AbstractFloat} = Float64,
         init::Union{Symbol, AbstractMatrix, AbstractVector} = :rand,
         optim::Symbol = :trivialization,
         threaded::Bool = false,
         T::Real = 1.5,
         τ::Integer = 1,
         θ::Integer = 1) =
    DA_BiMap(ndomains, Ns, fill(p, max(ndomains, 0));
             type, init, optim, threaded, T, τ, θ)

DA_BiMap(ndomains::Int, N::Int, ps::Vector{Int};
         type::Type{<:AbstractFloat} = Float64,
         init::Union{Symbol, AbstractMatrix, AbstractVector} = :rand,
         optim::Symbol = :trivialization,
         threaded::Bool = false,
         T::Real = 1.5,
         τ::Integer = 1,
         θ::Integer = 1) =
    DA_BiMap(ndomains, fill(N, max(ndomains, 0)), ps;
             type, init, optim, threaded, T, τ, θ)

function DA_BiMap(ndomains::Int, Ns::Vector{Int}, ps::Vector{Int};
                  type::Type{<:AbstractFloat} = Float64,
                  init::Union{Symbol, AbstractMatrix, AbstractVector} = :rand,
                  optim::Symbol = :trivialization,
                  threaded::Bool = false,
                  T::Real = 1.5,
                  τ::Integer = 1,
                  θ::Integer = 1)

    ndomains >= 1 ||
        throw(ArgumentError("DA_BiMap: `ndomains` must be at least 1"))
    length(Ns) == ndomains ||
        throw(ArgumentError("DA_BiMap: the vector `Ns` has $(length(Ns)) elements but `ndomains` is $ndomains"))
    length(ps) == ndomains ||
        throw(ArgumentError("DA_BiMap: the vector `ps` has $(length(ps)) elements but `ndomains` is $ndomains"))

    F = type

    # one initialization per domain: a single value is used for all the domains
    inits = _da_inits(init, ndomains)

    for d in 1:ndomains
        N, p = Ns[d], ps[d]
        1 <= p <= N ||
            throw(ArgumentError("DA_BiMap: for domain $d, `ps[$d]` ($p) must be between 1 and `Ns[$d]` ($N)"))

        i = inits[d]
        if i isa AbstractMatrix
            size(i) == (N, p) ||
                throw(ArgumentError("DA_BiMap: the size $(size(i)) of the matrix `init[$d]` does not match `Ns[$d]` ($N) and `ps[$d]` ($p)"))
            inits[d] = Matrix{F}(i)
        elseif !(i isa Symbol)
            throw(ArgumentError("DA_BiMap: `init[$d]` must be a symbol or a matrix, not a $(typeof(i))"))
        end
    end

    domains = BiMap{F}[BiMap(Ns[d], ps[d]; type, init = inits[d], optim, threaded, T, τ, θ)
                       for d in 1:ndomains]

    return DA_BiMap(domains, ndomains)
end

# ------------------------------------------------------------------
#  Forward pass: delegate to the layer of the domain d
# ------------------------------------------------------------------
function (l::DA_BiMap)(X::AbstractArray{F,3}, d::Int) where {F<:AbstractFloat}

    1 <= d <= l.ndomains ||
        throw(ArgumentError("DA_BiMap layer: invalid domain id $d. Must be between 1 and $(l.ndomains)."))

    return l.domains[d](X)
end

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::DA_BiMap{F}) where {F} =
    print(io, "DA_BiMap{$F} domain-aware layer with $(l.ndomains) BiMap components")

# ------------------------------------------------------------------
#  Recentering of the chart of the generalized left-localized Cayley
#  parametrization in all the domains (see recenter_stiefel! in
#  BiMap.jl). Each domain updates its own ALCP state (ℓ, usage).
#  The moments of the optimizer must be reset by the caller, which is
#  what recset_stiefel! and alcp! do.
# ------------------------------------------------------------------
function recenter_stiefel!(DA_l::DA_BiMap)
    for l ∈ DA_l.domains
        recenter_stiefel!(l)
    end
    return nothing
end

# ------------------------------------------------------------------
#  Retraction onto the Stiefel manifold in all the domains
#  (direct parametrization only, see retract_stiefel! in BiMap.jl)
# ------------------------------------------------------------------
function retract_stiefel!(DA_l::DA_BiMap; method::Symbol = :qr)
    for l ∈ DA_l.domains
        retract_stiefel!(l; method)
    end
    return nothing
end
