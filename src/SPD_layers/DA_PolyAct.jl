# ==============================================================
#   Domain-Adaptive Element-wise (Hadamard) Polynomial
#   Non-Linear Activation:
#
#   Container of ndomains PolyAct layers, one per domain (see
#   PolyAct.jl). The input X of domain d is mapped by the layer
#   of that domain:
#
#   Y = ∑ₖ a_dₖ/k! X∘ᵏ
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - July 2026
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct DA_PolyAct{T<:AbstractFloat} <: DomainAwareLayer
    domains  :: Vector{PolyAct{T}}   # one PolyAct layer per domain
    ndomains :: Int                  # number of domains
end

# ------------------------------------------------------------------
#  Constructor
#  PolyAct is dimension-agnostic, so no dimension is needed. Each
#  domain holds its own PolyAct, with its own coefficients, which
#  start at the same values in all the domains
# ------------------------------------------------------------------
"""
```julia
DA_PolyAct(ndomains::Int, K::Int;
           type::Type{<:AbstractFloat} = Float64,
           zeroterm::Bool = false,
           oddonly::Bool = true,
           curvature::Real = 6,
           c_min::Real = sqrt(eps(type)),
           threaded::Bool = false)
```

[Domain-aware](@ref "SPD Layers") element-wise polynomial non-linear activation. It is a container of `ndomains` [`PolyAct`](@ref) layers, one per domain, each learning its own
strictly positive coefficients. 

**Arguments**
- `ndomains`: the number of domains, which must be at least 1.
- `K`: the maximum order of the expansion, which must be at least 1. It is the same for all the domains.
- `type`: the floating-point number type of the layer parameters and of the input. Default = Float64.
- `zeroterm`: if `true`, the term of order 0 is included in the polynomial. It is the same for all the domains. Default = false.
- `oddonly`: if `true`, the even terms of order 2 or more are initialized very small. It affects only the initialization and it is the same for all the domains. Default = true.
- `curvature`: curvature of the `softexp` function that maps the unconstrained parameters to the positive coefficients. It must be positive. It is the same for all the domains. Default = 6.
- `c_min`: lower bound of the coefficients, which must be in the interval ``(0,1)``. It is the same for all the domains. Default = ``\\sqrt{\\textrm{eps}(\\textrm{type})}``.
- `threaded`: if `true`, run some operations in multi-threading mode. It is passed unchanged to the layer of every domain. Default = false.

`curvature` and `c_min` are always converted to `type`. See [`PolyAct`](@ref) for the meaning of the parameters and for the initialization of the coefficients.

!!! details "Constructed Structure"
    
    ```julia 
    struct DA_PolyAct{T<:AbstractFloat} <: DomainAwareLayer
        domains  :: Vector{PolyAct{T}}   # one PolyAct layer per domain
        ndomains :: Int                  # number of domains
    end
    ```   

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
function DA_PolyAct(ndomains::Int, K::Int;
                    type::Type{<:AbstractFloat} = Float64,
                    zeroterm::Bool = false,
                    oddonly::Bool = true,
                    curvature::Real = 6,
                    c_min::Real = sqrt(eps(type)),
                    threaded::Bool = false)

    ndomains >= 1 ||
        throw(ArgumentError("DA_PolyAct: `ndomains` must be at least 1"))

    T = type
    domains = PolyAct{T}[PolyAct(K; type, zeroterm, oddonly, curvature, c_min, threaded)
                         for _ in 1:ndomains]

    return DA_PolyAct(domains, ndomains)
end

# ------------------------------------------------------------------
#  Forward pass: delegate to the layer of the domain d
# ------------------------------------------------------------------
function (l::DA_PolyAct)(X::AbstractArray{T,3}, d::Int) where {T<:AbstractFloat}

    1 <= d <= l.ndomains ||
        throw(ArgumentError("DA_PolyAct layer: invalid domain id $d. Must be between 1 and $(l.ndomains)."))

    return l.domains[d](X)
end

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::DA_PolyAct{T}) where {T} =
    print(io, "DA_PolyAct{$T} domain-aware layer with $(l.ndomains) PolyAct components")