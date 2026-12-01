# ==============================================================
#   Domain-Adaptive Power Normalization:
#
#   Container of ndomains NorPow layers, one per domain (see
#   NorPow.jl). The input X of domain d is mapped by the layer
#   of that domain:
#
#   Y = X^p_d
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - Nov 2025
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct DA_NorPow{T<:AbstractFloat} <: DomainAwareLayer
    domains  :: Vector{NorPow{T}}   # one NorPow layer per domain
    ndomains :: Int                 # number of domains
end




# ------------------------------------------------------------------
#  Constructor
#  NorPow is dimension-agnostic, so no dimension is needed. Each
#  domain holds its own NorPow, with its own exponent p
# ------------------------------------------------------------------
"""
```julia
DA_NorPow(ndomains::Int;
          type::Type{<:AbstractFloat} = Float64,
          init_p::Union{Real, AbstractVector{<:Real}} = 1,
          threaded::Bool = false)
```

[Domain-aware](@ref "SPD Layers") power normalization. It is a container of `ndomains` [`NorPow`](@ref) layers, one per domain, each learning its own scalar exponent ``p_d``.

**Arguments**
- `ndomains`: the number of domains, which must be at least 1.
- `type`: the floating-point number type of the layer parameters and of the input. Default = Float64.
- `init_p`: initial value of the exponent. It can be a single real, used for all the domains, or a vector of `ndomains` elements, the `d`-th being the initial value for the layer of domain `d`. It is always converted to `type`. Default = 1.
- `threaded`: if `true`, run some operations in multi-threading mode. It is passed unchanged to the layer of every domain. Default = false.

See [`NorPow`](@ref) for the meaning of the parameter.

!!! details "Constructed Structure"
    
    ```julia 
    struct DA_NorPow{T<:AbstractFloat} <: DomainAwareLayer
        domains  :: Vector{NorPow{T}}   # one NorPow layer per domain
        ndomains :: Int                 # number of domains
    end  
    ``` 

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
function DA_NorPow(ndomains::Int;
                   type::Type{<:AbstractFloat} = Float64,
                   init_p::Union{Real, AbstractVector{<:Real}} = 1,
                   threaded::Bool = false)

    ndomains >= 1 ||
        throw(ArgumentError("DA_NorPow: `ndomains` must be at least 1"))

    T = type
    p = _da_expand(init_p, ndomains, T, "DA_NorPow", "init_p")

    domains = NorPow{T}[NorPow(; type, init_p = p[d], threaded) for d in 1:ndomains]

    return DA_NorPow(domains, ndomains)
end

# ------------------------------------------------------------------
#  Forward pass: delegate to the layer of the domain d
# ------------------------------------------------------------------
function (l::DA_NorPow)(X::AbstractArray{T,3}, d::Int) where {T<:AbstractFloat}

    1 <= d <= l.ndomains ||
        throw(ArgumentError("DA_NorPow layer: invalid domain id $d. Must be between 1 and $(l.ndomains)."))

    return l.domains[d](X)
end

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::DA_NorPow{T}) where {T} =
    print(io, "DA_NorPow{$T} domain-aware layer with $(l.ndomains) NorPow components")