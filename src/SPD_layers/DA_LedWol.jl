# ==============================================================
#   Domain-Adaptive Ledoit-Wolf-style Learnable Shrinkage:
#
#   Container of ndomains LedWol layers, one per domain (see
#   LedWol.jl). The input X of domain d is mapped by the layer
#   of that domain.
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - Nov 2025
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct DA_LedWol{T<:AbstractFloat} <: DomainAwareLayer
    domains  :: Vector{LedWol{T}}   # one LedWol layer per domain
    ndomains :: Int                 # number of domains
end

# ------------------------------------------------------------------
#  Constructor
#  LedWol is dimension-agnostic, so no dimension is needed. Each
#  domain holds its own LedWol, with its own w and b
# ------------------------------------------------------------------
"""
```julia
DA_LedWol(ndomains::Int;
          type::Type{<:AbstractFloat} = Float64,
          diag_target::Bool = true,
          init_α::Union{Real, AbstractVector{<:Real}} = 0.01,
          threaded::Bool = false)
```

[Domain-aware](@ref "SPD Layers") Ledoit-Wolf-style learnable shrinkage. It is a container of `ndomains` [`LedWol`](@ref) layers, one per domain, each learning its own
parameters ``w`` and ``b``. 

**Arguments**
- `ndomains`: the number of domains, which must be at least 1.
- `type`: the floating-point number type of the layer parameters and of the input. Default = Float64.
- `diag_target`: if `true`, the shrinkage target is ``\\textrm{diag}(X)``; if `false`, it is ``(\\textrm{tr}(X)/n)I``. It is the same for all the domains. Default = true.
- `init_α`: initial shrinkage intensity at ``U=0``, which must be in the interval ``(0,1)``. It can be a single real, used for all the domains, or a vector of `ndomains` elements, the `d`-th being the initial value for the layer of domain `d`. It is always converted to `type`. Default = 0.01.
- `threaded`: if `true`, run some operations in multi-threading mode. It is passed unchanged to the layer of every domain. Default = false.

See [`LedWol`](@ref) for the meaning of the parameters.

!!! details "Constructed Structure"
    
    ```julia 
    struct DA_LedWol{T<:AbstractFloat} <: DomainAwareLayer
        domains  :: Vector{LedWol{T}}   # one LedWol layer per domain
        ndomains :: Int                 # number of domains
    end   
    ```

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
function DA_LedWol(ndomains::Int;
                   type::Type{<:AbstractFloat} = Float64,
                   diag_target::Bool = true,
                   init_α::Union{Real, AbstractVector{<:Real}} = 0.01,
                   threaded::Bool = false)

    ndomains >= 1 ||
        throw(ArgumentError("DA_LedWol: `ndomains` must be at least 1"))

    T = type
    α = _da_expand(init_α, ndomains, T, "DA_LedWol", "init_α")

    for d in 1:ndomains
        (zero(T) < α[d] < one(T)) ||
            throw(ArgumentError("DA_LedWol: `init_α` must be in the interval (0, 1) (domain $d: $(α[d]))"))
    end

    domains = LedWol{T}[LedWol(; type, diag_target, init_α = α[d], threaded)
                        for d in 1:ndomains]

    return DA_LedWol(domains, ndomains)
end

# ------------------------------------------------------------------
#  Forward pass: delegate to the layer of the domain d
# ------------------------------------------------------------------
function (l::DA_LedWol)(X::AbstractArray{T,3}, d::Int) where {T<:AbstractFloat}

    1 <= d <= l.ndomains ||
        throw(ArgumentError("DA_LedWol layer: invalid domain id $d. Must be between 1 and $(l.ndomains)."))

    return l.domains[d](X)
end

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::DA_LedWol{T}) where {T} =
    print(io, "DA_LedWol{$T} domain-aware layer with $(l.ndomains) LedWol components ",
              "(target=$(l.domains[1].diag_target ? "diag(X)" : "scaled I"))")