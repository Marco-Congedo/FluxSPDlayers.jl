# ==============================================================
#   Domain-Adaptive Learnable Power-Cholesky Tangent Space
#   Mapping:
#
#   Container of ndomains PowCho layers, one per domain (see
#   PowCho.jl). The input X of domain d is mapped by the layer
#   of that domain.
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - Oct. 2026
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct DA_PowCho{T<:AbstractFloat} <: DomainAwareLayer
    domains  :: Vector{PowCho{T}}  # one PowCho layer per domain
    ndomains :: Int                # number of domains
end

# ------------------------------------------------------------------
#  Constructor
#  PowCho is NOT dimension-agnostic (its exponents λ are tied to the
#  order n of the input matrices), hence the order of the matrices of
#  each domain is needed. Each domain holds its own PowCho, with its
#  own vector of exponents λ
# ------------------------------------------------------------------
"""
```julia
DA_PowCho(ndomains::Int,
          n::Union{Integer, AbstractVector{<:Integer}};
          type::Type{<:AbstractFloat} = Float64,
          robust::Bool = true,
          ϵ::Real = sqrt(eps(type)),
          init_λ::Union{Real, AbstractVector{<:Real}} = 0,
          threaded::Bool = false)
```

[Domain-aware](@ref "SPD Layers") learnable Power-Cholesky tangent space mapping. It is a container of `ndomains` [`PowCho`](@ref) layers, one per domain,
each learning its own Box-Cox exponents ``\\lambda_i``, ``i=1,\\ldots,n``. 

!!! warning
    Since the output matrices of the `ndomains` [`PowCho`](@ref) layers are lower triangular, this layer can be placed only as the 
    last in a SPD block and must be followed by [`FlattenSPD`](@ref).

**Arguments**
- `ndomains`: the number of domains, which must be at least 1.
- `n`: the order of the input matrices, which is also the number of learnable exponents of each layer. It can be a single integer, used for all the domains, or a vector of `ndomains` elements, the `d`-th being the order of the matrices of domain `d`. Each order must be at least 1.
- `type`: the floating-point number type of the layer parameters and of the input. Default = Float64.
- `robust`: if `true`, the diagonal loading ``X+\\epsilon I`` is applied before the Cholesky factorization. It is the same for all the domains. Default = true.
- `ϵ`: the diagonal loading, which must be positive. It is used only if `robust` is `true`. It is the same for all the domains. Default = ``\\sqrt{\\textrm{eps}(\\textrm{type})}``.
- `init_λ`: initial value of all the exponents ``\\lambda_i`` of a layer. It can be a single real, used for all the domains, or a vector of `ndomains` elements, the `d`-th being the initial value for the layer of domain `d`. With the default 0, the diagonal map is exactly the logarithm. Default = 0.
- `threaded`: if `true`, run some operations in multi-threading mode. It is passed unchanged to the layer of every domain. If `true`, set `BLAS.set_num_threads(1)` to avoid oversubscription. Default = false.

`ϵ` and `init_λ` are always converted to `type`. See [`PowCho`](@ref) for the meaning of the parameters.

!!! details "Constructed Structure"
    
    ```julia 
    struct DA_PowCho{T<:AbstractFloat} <: DomainAwareLayer
        domains  :: Vector{PowCho{T}}  # one PowCho layer per domain
        ndomains :: Int                # number of domains
    end
    ```

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
function DA_PowCho(ndomains::Int,
                   n::Union{Integer, AbstractVector{<:Integer}};
                   type::Type{<:AbstractFloat} = Float64,
                   robust::Bool = true,
                   ϵ::Real = sqrt(eps(type)),
                   init_λ::Union{Real, AbstractVector{<:Real}} = 0,
                   threaded::Bool = false)

    ndomains >= 1 ||
        throw(ArgumentError("DA_PowCho: `ndomains` must be at least 1"))

    T  = type
    λ0 = _da_expand(init_λ, ndomains, T, "DA_PowCho", "init_λ")
    ns = n isa Integer ? fill(Int(n), ndomains) : Int.(n)
    δ  = T(ϵ)

    length(ns) == ndomains ||
        throw(ArgumentError("DA_PowCho: `n` must be an integer or a vector of $ndomains elements (got $(length(ns)))"))
    δ > zero(T) ||
        throw(ArgumentError("DA_PowCho: `ϵ` must be positive"))

    for d in 1:ndomains
        ns[d] >= 1 ||
            throw(ArgumentError("DA_PowCho: `n` must be at least 1 (domain $d: $(ns[d]))"))
    end

    domains = PowCho{T}[PowCho(ns[d]; type, robust, ϵ = δ, init_λ = λ0[d], threaded)
                        for d in 1:ndomains]

    return DA_PowCho(domains, ndomains)
end

# ------------------------------------------------------------------
#  Forward pass: delegate to the layer of the domain d
#  (PowCho checks that the order of the input matrices is the one
#  of the layer of that domain)
# ------------------------------------------------------------------
function (l::DA_PowCho)(X::AbstractArray{T,3}, d::Int) where {T<:AbstractFloat}

    1 <= d <= l.ndomains ||
        throw(ArgumentError("DA_PowCho layer: invalid domain id $d. Must be between 1 and $(l.ndomains)."))

    return l.domains[d](X)
end

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
function Base.show(io::IO, l::DA_PowCho{T}) where {T}
    ns = [dom.n for dom in l.domains]
    print(io, "DA_PowCho{$T} domain-aware layer with $(l.ndomains) PowCho components ",
              "(n=$(all(==(ns[1]), ns) ? ns[1] : ns), ",
              "robust=$(l.domains[1].robust))")
end