# ==============================================================
#   Domain-Adaptive Matrix Normalization:
#
#   Container of ndomains NorMat layers, one per domain (see
#   NorMat.jl). The input X of domain d is mapped by the layer
#   of that domain:
#
#   Y = G_d X G_d
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - Nov 2025
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct DA_NorMat{T<:AbstractFloat} <: DomainAwareLayer
    domains  :: Vector{NorMat{T}}   # one NorMat layer per domain
    ndomains :: Int                 # number of domains
end

# ------------------------------------------------------------------
#  Constructors
# ------------------------------------------------------------------
"""
```julia
1) DA_NorMat(ndomains::Int, n::Int;
             type::Type{<:AbstractFloat} = Float64,
             init::Union{Symbol, AbstractMatrix, AbstractVector} = :eye,
             threaded::Bool = false)

2) DA_NorMat(ndomains::Int, n::Vector{Int};
            <same kwargs as method 1)>
```

[Domain-aware](@ref "SPD Layers") matrix normalization. It is a container of `ndomains` [`NorMat`](@ref) layers, one per domain, each learning its own SPD matrix ``G_d``.

1) All the domains have the same order `n`.
2) The layer of domain `d` has order `n[d]`. The vector `n` must have `ndomains` elements.

**Common Arguments**
- `ndomains`: the number of domains, which must be at least 1.
- `type`: the floating-point number type of the layer parameters and of the input. Default = Float64.
- `init`: the initialization of the layers. It can be
  - a single value, used for all the domains: the symbol `:eye`, or an SPD matrix flagged as `Hermitian` or `Symmetric`, the latter requiring all the domains to have the size of the matrix;
  - a vector of `ndomains` elements, the `d`-th being the initialization of the layer of domain `d`, each the symbol `:eye` or an SPD matrix flagged as `Hermitian` or `Symmetric` of size `(n[d], n[d])`. Symbols and matrices can be mixed.

  Matrices are converted to `type`. If the size of a matrix does not match its domain, an error is thrown. A plain `Matrix` is rejected. See [`NorMat`](@ref) for the meaning of the initialization and for the requirement on the eigenvalues of the matrices. Default = `:eye`.
- `threaded`: if `true`, run some operations in multi-threading mode. It is passed unchanged to the layer of every domain. Default = false.

!!! details "Constructed Structure"
    
    ```julia
    struct DA_NorMat{T<:AbstractFloat} <: DomainAwareLayer
        domains  :: Vector{NorMat{T}}   # one NorMat layer per domain
        ndomains :: Int                 # number of domains
    end
    ```

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
DA_NorMat(ndomains::Int, n::Int;
          type::Type{<:AbstractFloat} = Float64,
          init::Union{Symbol, AbstractMatrix, AbstractVector} = :eye,
          threaded::Bool = false) =
    DA_NorMat(ndomains, fill(n, max(ndomains, 0)); type, init, threaded)

function DA_NorMat(ndomains::Int, n::Vector{Int};
                   type::Type{<:AbstractFloat} = Float64,
                   init::Union{Symbol, AbstractMatrix, AbstractVector} = :eye,
                   threaded::Bool = false)

    ndomains >= 1 ||
        throw(ArgumentError("DA_NorMat: `ndomains` must be at least 1"))
    length(n) == ndomains ||
        throw(ArgumentError("DA_NorMat: the vector `n` has $(length(n)) elements but `ndomains` is $ndomains"))
    (init isa AbstractVector && length(init) != ndomains) &&
        throw(ArgumentError("DA_NorMat: the vector `init` has $(length(init)) elements but `ndomains` is $ndomains"))

    T = type

    # one initialization per domain: a single value is used for all the domains
    inits = _da_inits(init, ndomains)

    domains = Vector{NorMat{T}}(undef, ndomains)

    for d in 1:ndomains
        n[d] >= 1 ||
            throw(ArgumentError("DA_NorMat: `n[$d]` must be at least 1"))

        i = inits[d]
        if i isa Hermitian || i isa Symmetric
            size(i) == (n[d], n[d]) ||
                throw(ArgumentError("DA_NorMat: the size $(size(i)) of the matrix `init[$d]` does not match `n[$d]` ($(n[d]))"))
            M = Matrix{T}(i)
            i = i isa Hermitian ? Hermitian(M) : Symmetric(M)
        elseif i isa AbstractMatrix
            throw(ArgumentError("DA_NorMat: the matrix `init[$d]` must be flagged as Hermitian or Symmetric"))
        elseif !(i isa Symbol)
            throw(ArgumentError("DA_NorMat: `init[$d]` must be a symbol or a Hermitian or Symmetric matrix, not a $(typeof(i))"))
        end

        domains[d] = NorMat(n[d]; type, init = i, threaded)
    end

    return DA_NorMat(domains, ndomains)
end

# ------------------------------------------------------------------
#  Forward pass: delegate to the layer of the domain d
# ------------------------------------------------------------------
function (l::DA_NorMat)(X::AbstractArray{T,3}, d::Int) where {T<:AbstractFloat}

    1 <= d <= l.ndomains ||
        throw(ArgumentError("DA_NorMat layer: invalid domain id $d. Must be between 1 and $(l.ndomains)."))

    return l.domains[d](X)
end

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::DA_NorMat{T}) where {T} =
    print(io, "DA_NorMat{$T} domain-aware layer with $(l.ndomains) NorMat components")