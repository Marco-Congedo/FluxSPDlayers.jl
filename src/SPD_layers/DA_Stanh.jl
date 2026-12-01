# ==============================================================
#   Domain-Adaptive Shrinkage and Hyperbolic Squashing:
#
#   Container of ndomains Stanh layers, one per domain (see
#   Stanh.jl). The input X of domain d is mapped by the layer
#   of that domain.
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - Nov 2025
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct DA_Stanh{T<:AbstractFloat} <: DomainAwareLayer
    domains  :: Vector{Stanh{T}}   # one Stanh layer per domain
    ndomains :: Int                # number of domains
end

# ------------------------------------------------------------------
#  Constructor
#  Stanh is dimension-agnostic, so no dimension is needed. Each
#  domain holds its own Stanh, with its own w, b and a
# ------------------------------------------------------------------
"""
```julia
DA_Stanh(ndomains::Int;
         type::Type{<:AbstractFloat} = Float64,
         diag_target::Bool = false,
         init_α::Union{Real, AbstractVector{<:Real}} = 0.01,
         init_a::Union{Real, AbstractVector{<:Real}} = 0.1,
         a_min::Real = 1e-3,
         threaded::Bool = false)
```

[Domain-aware](@ref "SPD Layers") fused Ledoit-Wolf-style shrinkage and hyperbolic squashing. It is a container of `ndomains` [`Stanh`](@ref) layers, one per domain,
each learning its own parameters ``w``, ``b`` and ``a``. 

**Arguments**
- `ndomains`: the number of domains, which must be at least 1.
- `type`: the floating-point number type of the layer parameters and of the input. Default = Float64.
- `diag_target`: if `true`, the shrinkage target is ``\\textrm{diag}(X)``; if `false`, it is ``(\\textrm{tr}(X)/n)I``. It is the same for all the domains. Default = false.
- `init_α`: initial shrinkage intensity at ``U=0``, which must be in the interval ``(0,1)``. It can be a single real, used for all the domains, or a vector of `ndomains` elements, the `d`-th being the initial value for the layer of domain `d`. Default = 0.01.
- `init_a`: initial value of the slope ``a`` of the hyperbolic gate, which must be greater than `a_min`. It can be a single real or a vector of `ndomains` elements, as `init_α`. Default = 0.1.
- `a_min`: lower bound for ``a``, which must be positive. It is the same for all the domains. Default = 1e-3.
- `threaded`: if `true`, run some operations in multi-threading mode. It is passed unchanged to the layer of every domain. Default = false.

`init_α`, `init_a` and `a_min` are always converted to `type`. 

See [`Stanh`](@ref) for the meaning of the parameters.

!!! details "Constructed Structure"
    
    Construct structure

    ```julia 
    struct DA_Stanh{T<:AbstractFloat} <: DomainAwareLayer
        domains  :: Vector{Stanh{T}}   # one Stanh layer per domain
        ndomains :: Int                # number of domains
    end
    ```

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
function DA_Stanh(ndomains::Int;
                  type::Type{<:AbstractFloat} = Float64,
                  diag_target::Bool = false,
                  init_α::Union{Real, AbstractVector{<:Real}} = 0.01,
                  init_a::Union{Real, AbstractVector{<:Real}} = 0.1,
                  a_min::Real = 1e-3,
                  threaded::Bool = false)

    ndomains >= 1 ||
        throw(ArgumentError("DA_Stanh: `ndomains` must be at least 1"))

    T = type
    α = _da_expand(init_α, ndomains, T, "DA_Stanh", "init_α")
    a = _da_expand(init_a, ndomains, T, "DA_Stanh", "init_a")
    ϵ = T(a_min)

    ϵ > zero(T) ||
        throw(ArgumentError("DA_Stanh: `a_min` must be positive"))

    for d in 1:ndomains
        (zero(T) < α[d] < one(T)) ||
            throw(ArgumentError("DA_Stanh: `init_α` must be in the interval (0, 1) (domain $d: $(α[d]))"))
        a[d] > ϵ ||
            throw(ArgumentError("DA_Stanh: `init_a` must be greater than `a_min` (domain $d: $(a[d]) ≤ $ϵ)"))
    end

    domains = Stanh{T}[Stanh(; type, diag_target, init_α = α[d], init_a = a[d],
                               a_min = ϵ, threaded)
                       for d in 1:ndomains]

    return DA_Stanh(domains, ndomains)
end

# ------------------------------------------------------------------
#  Forward pass: delegate to the layer of the domain d
# ------------------------------------------------------------------
function (l::DA_Stanh)(X::AbstractArray{T,3}, d::Int) where {T<:AbstractFloat}

    1 <= d <= l.ndomains ||
        throw(ArgumentError("DA_Stanh layer: invalid domain id $d. Must be between 1 and $(l.ndomains)."))

    return l.domains[d](X)
end

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::DA_Stanh{T}) where {T} =
    print(io, "DA_Stanh{$T} domain-aware layer with $(l.ndomains) Stanh components ",
              "(target=$(l.domains[1].diag_target ? "diag(X)" : "scaled I"))")