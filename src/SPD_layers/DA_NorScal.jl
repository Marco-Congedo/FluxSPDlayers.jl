# ==============================================================
#   Domain-Adaptive Scalar Normalization:
#
#   Container of ndomains NorScal layers, one per domain (see
#   NorScal.jl). The input X of domain d is mapped by the layer
#   of that domain:
#
#   Y = c_d X
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - July 2026
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct DA_NorScal{T<:AbstractFloat} <: DomainAwareLayer
    domains  :: Vector{NorScal{T}}   # one NorScal layer per domain
    ndomains :: Int                  # number of domains
end

# ------------------------------------------------------------------
#  Constructor
#  NorScal is dimension-agnostic, so no dimension is needed. Each
#  domain holds its own NorScal, with its own scalar c
# ------------------------------------------------------------------
"""
```julia
DA_NorScal(ndomains::Int;
           type::Type{<:AbstractFloat} = Float64,
           curvature::Real = 6,
           c_min::Real = 1e-4,
           threaded::Bool = false)
```

[Domain-aware](@ref "SPD Layers") scalar normalization. It is a container of `ndomains` [`NorScal`](@ref) layers, one per domain, each learning its own strictly positive scalar ``c_d``.

**Arguments**
- `ndomains`: the number of domains, which must be at least 1.
- `type`: the floating-point number type of the layer parameters and of the input. Default = Float64.
- `curvature`: curvature of the `softexp` function that maps the unconstrained parameter to the positive scalar. It must be positive. It is the same for all the domains. Default = 6.
- `c_min`: lower bound of the scalar, which must be in the interval ``(0,1)``. It is the same for all the domains. Default = 1e-4.
- `threaded`: if `true`, run some operations in multi-threading mode. It is passed unchanged to the layer of every domain. Default = false.

`curvature` and `c_min` are always converted to `type`. All the scalars start at 1, i.e., every domain starts as the identity map. 
See [`NorScal`](@ref) for the meaning of the parameters.

!!! details "Constructed Structure"

    ```julia
    struct DA_NorScal{T<:AbstractFloat} <: DomainAwareLayer
        domains  :: Vector{NorScal{T}}   # one NorScal layer per domain
        ndomains :: Int                  # number of domains
    end
    ```

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
function DA_NorScal(ndomains::Int;
                    type::Type{<:AbstractFloat} = Float64,
                    curvature::Real = 6,
                    c_min::Real = 1e-4,
                    threaded::Bool = false)

    ndomains >= 1 ||
        throw(ArgumentError("DA_NorScal: `ndomains` must be at least 1"))

    T = type
    domains = NorScal{T}[NorScal(; type, curvature, c_min, threaded) for _ in 1:ndomains]

    return DA_NorScal(domains, ndomains)
end

# ------------------------------------------------------------------
#  Forward pass: delegate to the layer of the domain d
# ------------------------------------------------------------------
function (l::DA_NorScal)(X::AbstractArray{T,3}, d::Int) where {T<:AbstractFloat}

    1 <= d <= l.ndomains ||
        throw(ArgumentError("DA_NorScal layer: invalid domain id $d. Must be between 1 and $(l.ndomains)."))

    return l.domains[d](X)
end

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::DA_NorScal{T}) where {T} =
    print(io, "DA_NorScal{$T} domain-aware layer with $(l.ndomains) NorScal components")