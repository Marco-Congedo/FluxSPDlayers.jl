# ==============================================================
#   Domain-Adaptive Cholesky-based Learnable Sinh-Arcsinh
#   SPD Non-Linear Activation:
#
#   Container of ndomains ChoAct layers, one per domain (see
#   ChoAct.jl). The input X of domain d is mapped by the layer
#   of that domain.
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - October 2026
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct DA_ChoAct{T<:AbstractFloat} <: DomainAwareLayer
    domains  :: Vector{ChoAct{T}}   # one ChoAct layer per domain
    ndomains :: Int                  # number of domains
end

# ------------------------------------------------------------------
#  Constructor
#  ChoAct is dimension-agnostic, so no dimension is needed. Each
#  domain holds its own ChoAct, with its own a, b, e and μ
# ------------------------------------------------------------------
"""
```julia
DA_ChoAct(ndomains::Int;
           type::Type{<:AbstractFloat} = Float64,
           init_a::Union{Real, AbstractVector{<:Real}} = 1.05,
           init_b::Union{Real, AbstractVector{<:Real}} = 1.05,
           init_μ::Union{Real, AbstractVector{<:Real}} = 0,
           init_e::Union{Real, AbstractVector{<:Real}} = sqrt(eps(type)),
           e_min::Real = eps(type),
           threaded::Bool = false)
```

[Domain-aware](@ref "SPD Layers") Cholesky-based learnable sinh-arcsinh non-linear activation. It is a container of `ndomains` [`ChoAct`](@ref) layers, one per domain,
each learning its own parameters ``a``, ``b``, ``e`` and ``\\mu``. 

**Arguments**
- `ndomains`: the number of domains, which must be at least 1.
- `type`: the floating-point number type of the layer parameters and of the input. Default = Float64.
- `init_a`: initial value of ``a``, which must be greater than 1. Default = 1.05.
- `init_b`: initial value of ``b``, which must be greater than 1. Default = 1.05.
- `init_μ`: initial value of ``\\mu``. Default = 0.
- `init_e`: initial value of ``e``, which must be greater than `e_min`. Default = ``\\sqrt{\\textrm{eps}(\\textrm{type})}``.
- `e_min`: lower bound for ``e`` (not trainable), which must be non-negative. It is the same for all the domains. Default = ``\\textrm{eps}(\\textrm{type})``.
- `threaded`: if `true`, run some operations in multi-threading mode. It is passed unchanged to the layer of every domain. Default = false.

Each of `init_a`, `init_b`, `init_μ` and `init_e` can be a single real, used for all the domains, or a vector of `ndomains` elements, the `d`-th being the
initial value for the layer of domain `d`. They are always converted to `type`. See [`ChoAct`](@ref) for the meaning of the parameters.

!!! details "Constructed Structure"
    
    ```julia
    struct DA_ChoAct{T<:AbstractFloat} <: DomainAwareLayer
        domains  :: Vector{ChoAct{T}}   # one ChoAct layer per domain
        ndomains :: Int                  # number of domains
    end 
    ```   

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
function DA_ChoAct(ndomains::Int;
                    type::Type{<:AbstractFloat} = Float64,
                    init_a::Union{Real, AbstractVector{<:Real}} = 1.05,
                    init_b::Union{Real, AbstractVector{<:Real}} = 1.05,
                    init_μ::Union{Real, AbstractVector{<:Real}} = 0,
                    init_e::Union{Real, AbstractVector{<:Real}} = sqrt(eps(type)),
                    e_min::Real = eps(type),
                    threaded::Bool = false)

    ndomains >= 1 ||
        throw(ArgumentError("DA_ChoAct: `ndomains` must be at least 1"))

    T = type
    a = _da_expand(init_a, ndomains, T, "DA_ChoAct", "init_a")
    b = _da_expand(init_b, ndomains, T, "DA_ChoAct", "init_b")
    μ = _da_expand(init_μ, ndomains, T, "DA_ChoAct", "init_μ")
    e = _da_expand(init_e, ndomains, T, "DA_ChoAct", "init_e")
    ϵ = T(e_min)

    ϵ >= zero(T) ||
        throw(ArgumentError("DA_ChoAct: `e_min` must be non-negative"))

    for d in 1:ndomains
        a[d] > one(T) ||
            throw(ArgumentError("DA_ChoAct: `init_a` must be greater than 1 (domain $d: $(a[d]))"))
        b[d] > one(T) ||
            throw(ArgumentError("DA_ChoAct: `init_b` must be greater than 1 (domain $d: $(b[d]))"))
        e[d] > ϵ ||
            throw(ArgumentError("DA_ChoAct: `init_e` must be greater than `e_min` (domain $d: $(e[d]) ≤ $ϵ)"))
    end

    domains = ChoAct{T}[ChoAct(; type, init_a = a[d], init_b = b[d], init_μ = μ[d],
                                   init_e = e[d], e_min = ϵ, threaded)
                         for d in 1:ndomains]

    return DA_ChoAct(domains, ndomains)
end

# ------------------------------------------------------------------
#  Forward pass: delegate to the layer of the domain d
# ------------------------------------------------------------------
function (l::DA_ChoAct)(X::AbstractArray{T,3}, d::Int) where {T<:AbstractFloat}

    1 <= d <= l.ndomains ||
        throw(ArgumentError("DA_ChoAct layer: invalid domain id $d. Must be between 1 and $(l.ndomains)."))

    return l.domains[d](X)
end

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::DA_ChoAct{T}) where {T} =
    print(io, "DA_ChoAct{$T} domain-aware layer with $(l.ndomains) ChoAct components")