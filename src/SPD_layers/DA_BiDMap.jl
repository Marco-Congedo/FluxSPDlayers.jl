# ==============================================================
#   Domain-Adaptive Bi-Diagonal Map:
#
#   Container of ndomains BiDMap layers, one per domain (see
#   BiDMap.jl). The input X of domain d is mapped by the layer
#   of that domain:
#
#   Y = D_d X_d,b D_d
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - Nov 2025
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct DA_BiDMap{T<:AbstractFloat} <: DomainAwareLayer
    domains  :: Vector{BiDMap{T}}   # one BiDMap layer per domain
    ndomains :: Int                 # number of domains
end

# ------------------------------------------------------------------
#  Constructors
# ------------------------------------------------------------------
"""
```julia
1) DA_BiDMap(ndomains::Int, n::Int;
             type::Type{<:AbstractFloat} = Float64,
             clampdown::Real = 1e-4,
             clampup::Union{Nothing, Real} = nothing,
             threaded::Bool = false)

2) DA_BiDMap(ndomains::Int, n::Vector{Int};
            <same kwargs as method 1)>
```

[Domain-aware](@ref "SPD Layers") bi-diagonal map. It is a container of `ndomains` [`BiDMap`](@ref) layers, one per domain, each learning its own
diagonal matrix ``D_d``. 

1) All the domains have the same order `n`.
2) The layer of domain `d` has order `n[d]`. The vector `n` must have `ndomains` elements.

**Common Arguments**
- `ndomains`: the number of domains, which must be at least 1.
- `type`: the floating-point number type of the layer parameters and of the input. Default = Float64.
- `clampdown`: minimum allowed value for the diagonal elements of ``D_d``. It is always converted to `type`. Default = 1e-4.
- `clampup`: maximum allowed value for the diagonal elements of ``D_d``. Active if it is not `nothing`. Default = nothing.
- `threaded`: if `true`, run some operations in multi-threading mode. Default = false.

`clampdown`, `clampup` and `threaded` are passed unchanged to the layer of every domain.
See [`BiDMap`](@ref) for the meaning of the parameters.

**Examples**

[DASPnet](@ref)

!!! details "Constructed Structure"
    
    ```julia
    struct DA_BiDMap{T<:AbstractFloat} <: DomainAwareLayer
        domains  :: Vector{BiDMap{T}}   # one BiDMap layer per domain
        ndomains :: Int                 # number of domains
    end
    ```

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
DA_BiDMap(ndomains::Int, n::Int;
          type::Type{<:AbstractFloat} = Float64,
          clampdown::Real = 1e-4,
          clampup::Union{Nothing, Real} = nothing,
          threaded::Bool = false) =
    DA_BiDMap(ndomains, fill(n, ndomains); type, clampdown, clampup, threaded)

    
function DA_BiDMap(ndomains::Int, n::Vector{Int};
                   type::Type{<:AbstractFloat} = Float64,
                   clampdown::Real = 1e-4,
                   clampup::Union{Nothing, Real} = nothing,
                   threaded::Bool = false)

    ndomains >= 1 ||
        throw(ArgumentError("DA_BiDMap: `ndomains` must be at least 1"))
    length(n) == ndomains ||
        throw(ArgumentError("DA_BiDMap: the vector `n` has $(length(n)) elements but `ndomains` is $ndomains"))

    T = type
    domains = BiDMap{T}[BiDMap(n[d]; type, clampdown, clampup, threaded) for d in 1:ndomains]

    return DA_BiDMap(domains, ndomains)
end

# ------------------------------------------------------------------
#  Forward pass: delegate to the layer of the domain d
# ------------------------------------------------------------------
function (l::DA_BiDMap)(X::AbstractArray{T,3}, d::Int) where {T<:AbstractFloat}

    1 <= d <= l.ndomains ||
        throw(ArgumentError("DA_BiDMap layer: invalid domain id $d. Must be between 1 and $(l.ndomains)."))

    return l.domains[d](X)
end

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::DA_BiDMap{T}) where {T} =
    print(io, "DA_BiDMap{$T} domain-aware layer with $(l.ndomains) BiDMap components")