# ==============================================================
#   Bi‑Linear Diagonal Map: 
#   
#   Y = D X D, 
#   
#   where X ∈ ℝⁿˣⁿ is the input SPD matrix and
#   D is n x n and constrained to be SPD via parametrization 
#   D = diag(exp(d_raw)))
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - Oct 2025
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition 
# ------------------------------------------------------------------
struct BiDMap{T<:AbstractFloat} <: DomainAgnosticLayer
    d_raw     :: Vector{T}            # unconstrained parameters
    clampdown :: T                    # lower bound for output diagonal matrix
    clampup   :: Union{Nothing, T}    # optional upper bound for output diagonal matrix
    threaded  :: Bool                 # multithread over the batch dimension
end

# ------------------------------------------------------------------
#  Constructor
# ------------------------------------------------------------------
"""
```julia
BiDMap(p::Int;
       type::Type{<:AbstractFloat} = Float64,
       clampdown::Real = 1e-4,
       clampup::Union{Nothing, Real} = nothing,
       threaded::Bool = false)
```

Strictly positive bi‑linear diagonal map scaling the corresponding rows and columns of the SPD input.

The layer is dimension-preserving and [domain-agnostic](@ref "SPD Layers") ─ see also [`DA_BiDMap`](@ref).

**Forward**

``Y_b = D X_b D``

where ``X_b`` is a ``p \\times p`` SPD matrix of a batch, ``Y_b`` is the corresponding output 
and ``D`` is the ``p \\times p`` diagonal matrix learnt by the layer. Entry-wise, ``Y_{b, ij} = d_i X_{b, ij} d_j``,
where ``d_i`` is the ``i``-th diagonal element of ``D``. The operation is applied to each matrix of the batch.

**Arguments**
- `p`: the order of ``D``, which must be the order of the input matrices.

**Optional Keyword Arguments**
- `type`: the floating-point number type of the layer parameters and of the input. Default = Float64.
- `clampdown`: minimum allowed value for the elements of ``D``. It is always converted to `type`. Must be strictly positive. Default = 1e-4.
- `clampup`: maximum allowed value for the elements of ``D``. Active if it is not `nothing`. Must be greater than `clampdown`. Default = nothing.
- `threaded`: if `true`, run some operations in multi-threading mode. Default = false.

An `ArgumentError` is thrown if `p < 1`, `clampdown ≤ 0` or `clampup ≤ clampdown`.
Applying the layer to an input whose matrices are not ``p \\times p`` throws a `DimensionMismatch`.

!!! details "Constructed Structure"
    
    ```julia
    struct BiDMap{T<:AbstractFloat} <: DomainAgnosticLayer
        d_raw     :: Vector{T}            # unconstrained parameters
        clampdown :: T                    # lower bound for output diagonal matrix
        clampup   :: Union{Nothing, T}    # optional upper bound for output diagonal matrix
        threaded  :: Bool                 # multithread over the batch dimension
    end
    ```

!!! details "Parametrization"

    ``D`` is ``p \\times p`` and constrained to be SPD via the parametrization

    ``D = \\textrm{diag}(v),\\qquad v = \\textrm{clamp}\\big(\\textrm{exp}(d_{raw}),\\, c_{down},\\, c_{up}\\big)``

    where ``d_{raw}\\in\\mathbb{R}^p`` is the vector of unconstrained learnable parameters
    (initialized to zero, so that ``D`` is initially the identity), and ``c_{down}``, ``c_{up}``
    are the values of `clampdown` and `clampup` (``c_{up}=+\\infty`` if `clampup` is `nothing`).

**Comments**

If the layer and the input have different floating-point types, the output has the promoted type
and the gradient with respect to each argument has the type of that argument.

!!! details "Backpropagation"

    In this section ``X`` and ``Y`` denote single matrices. Let ``\\bar{Y}`` be the gradient with respect 
    to the output ``Y``. For each matrix ``b`` of the batch
    (``X_b``, ``\\bar{Y}_b`` are not assumed to be symmetric):

    ``\\bar{X}_b = D\\,\\bar{Y}_b\\,D``

    ``\\bar{v}_k = \\sum_b \\sum_{j} \\big( [\\bar{Y}_b]_{kj}\\,[X_b]_{kj} + [\\bar{Y}_b]_{jk}\\,[X_b]_{jk} \\big)\\, v_j``

    ``\\bar{d}_{raw,k} = \\bar{v}_k \\, e^{d_{raw,k}}\\, \\mathbb{1}\\big[\\,c_{down} < e^{d_{raw,k}} < c_{up}\\,\\big]``

    where ``\\mathbb{1}[\\cdot]`` is the indicator function: the gradient is zero where the clamp is active.
    The fields `clampdown`, `clampup` and `threaded` are not differentiable.

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers") 
"""
function BiDMap(p::Int;
                type::Type{<:AbstractFloat} = Float64,
                clampdown::Real = 1e-4,
                clampup::Union{Nothing, Real} = nothing,
                threaded::Bool = false)

    p ≥ 1 || throw(ArgumentError("BiDMap: p must be at least 1, got $p"))
    clampdown > 0 ||
        throw(ArgumentError("BiDMap: clampdown must be strictly positive, got $clampdown"))
    isnothing(clampup) || clampup > clampdown ||
        throw(ArgumentError("BiDMap: clampup ($clampup) must be greater than clampdown ($clampdown)"))

    return BiDMap(zeros(type, p),
                  type(clampdown),
                  isnothing(clampup) ? nothing : type(clampup),
                  threaded)
end


# ------------------------------------------------------------------
#   Return the lower and upper bounds actually applied (internal).
#   A missing upper bound is inactive (Inf).
# ------------------------------------------------------------------
@inline _clampbounds(l::BiDMap{T}) where {T} =
    (l.clampdown, isnothing(l.clampup) ? T(Inf) : l.clampup)

# ------------------------------------------------------------------
#   Return the learnable(s) actually applied by the layer
# ------------------------------------------------------------------
function learnable(l::BiDMap) 
    lo, hi = _clampbounds(l)
    return (d = clamp.(exp.(l.d_raw), lo, hi),)
end

# ------------------------------------------------------------------
#  Return the in and out dimension as a tuple or string "agnostic"
#  if the layer is dimension-agnostic 
# ------------------------------------------------------------------
dims(l::BiDMap) = (length(l.d_raw), length(l.d_raw)) 

# ------------------------------------------------------------------
#   Return the number of parameters learnt by the layer
# ------------------------------------------------------------------
parameters(l::BiDMap) = length(l.d_raw)


# ------------------------------------------------------------------
#   Check that the input batch is made of p x p matrices (internal).
#   Needed for safety: the kernels below use @inbounds.
# ------------------------------------------------------------------
@inline function _bidmap_checkdims(l::BiDMap, X::AbstractArray{T,3}) where {T}
    p = length(l.d_raw)
    (size(X, 1) == p && size(X, 2) == p) ||
        throw(DimensionMismatch(
            "BiDMap($p) expects a $p×$p×nb input, got size $(size(X))"))
    return nothing
end


# ------------------------------------------------------------------
# Forward pass
# ------------------------------------------------------------------

# Y = D X D for one matrix of the batch (in place in Yb)
@inline function _bidmap_forward_batch!(Yb, Xb, v)
    for j in axes(Xb, 2)
        vj = @inbounds v[j]
        @simd for i in axes(Xb, 1)
            Yb[i, j] = @inbounds Xb[i, j] * v[i] * vj
        end
    end
    return Yb
end

function _bidmap_forward(l::BiDMap, X::AbstractArray{T,3}) where {T<:AbstractFloat}

    _bidmap_checkdims(l, X)

    v = learnable(l).d
    Y = similar(X, promote_type(T, eltype(v)))

    if l.threaded
        Threads.@threads for b in axes(X, 3)
            _bidmap_forward_batch!(view(Y, :, :, b), view(X, :, :, b), v)
        end
    else
        for b in axes(X, 3)
            _bidmap_forward_batch!(view(Y, :, :, b), view(X, :, :, b), v)
        end
    end

    return v, Y
end

function bidmap_forward(l::BiDMap, X::AbstractArray{T,3}) where {T<:AbstractFloat}

    _, Y = _bidmap_forward(l, X)
    return Y
end

(l::BiDMap)(X::AbstractArray{T,3}) where {T<:AbstractFloat} = bidmap_forward(l, X)


# ------------------------------------------------------------------
# Backward pass
# ------------------------------------------------------------------

# For one matrix of the batch:
#   ΔXb = D Ȳb D
#   Δv[k] += Σⱼ (Ȳb[k,j] Xb[k,j] + Ȳb[j,k] Xb[j,k]) v[j]
# valid for general (non-symmetric) X and Ȳ.
# With Z = Ȳb .* Xb, the first term is Σⱼ Z[k,j] v[j] (accumulated into
# Δv[i] while sweeping column j) and the second is Σᵢ Z[i,j] v[i]
# (a reduction s over column j, added to Δv[j]). All access is
# column-major contiguous. The accumulator Δv fixes the arithmetic type.
@inline function _bidmap_pullback_batch!(ΔXb, Δv, Xb, Ȳb, v::AbstractVector)
    S = eltype(Δv)
    for j in eachindex(v)
        vj = @inbounds S(v[j])
        s = zero(S)
        @simd for i in eachindex(v)
            @inbounds begin
                y = S(Ȳb[i, j])
                z = y * S(Xb[i, j])
                vi = S(v[i])
                ΔXb[i, j] = y * vi * vj
                Δv[i] += z * vj
                s += z * vi
            end
        end
        @inbounds Δv[j] += s
    end
    return nothing
end

function _bidmap_pullback(l::BiDMap,
                          X::AbstractArray{T,3},
                          v::AbstractVector{Tv}) where {T<:AbstractFloat, Tv<:AbstractFloat}

    function pullback(Ȳ)

        Ȳ = ChainRulesCore.unthunk(Ȳ)

        # arithmetic type: promotion of cotangent, input and layer types
        S  = promote_type(eltype(Ȳ), T, Tv)
        ΔX = similar(X)                       # gradient has the type of X
        nb = size(X, 3)

        if l.threaded
            # one accumulator per batch element to avoid data races, then reduce
            Δvparts = zeros(S, length(v), nb)
            Threads.@threads for b in 1:nb
                _bidmap_pullback_batch!(view(ΔX, :, :, b), view(Δvparts, :, b),
                                        view(X, :, :, b), view(Ȳ, :, :, b), v)
            end
            Δv = vec(sum(Δvparts; dims = 2))
        else
            Δv = zeros(S, length(v))
            for b in 1:nb
                _bidmap_pullback_batch!(view(ΔX, :, :, b), Δv,
                                        view(X, :, :, b), view(Ȳ, :, :, b), v)
            end
        end

        # back through exp (and through the clamp: zero gradient where clamped)
        ev = exp.(l.d_raw)
        lo, hi = _clampbounds(l)
        mask = (lo .< ev) .& (ev .< hi)
        Δd = Tv.(Δv .* ev .* mask)            # gradient has the type of d_raw

        return NoTangent(),
               Tangent{BiDMap}(; d_raw = Δd,
                                 clampdown = NoTangent(),
                                 clampup = NoTangent(),
                                 threaded = NoTangent()),
               ΔX
    end

    pullback
end

function ChainRulesCore.rrule(::typeof(bidmap_forward),
                              l::BiDMap,
                              X::AbstractArray{T,3}) where {T<:AbstractFloat}

    v, Y = _bidmap_forward(l, X)

    return Y, _bidmap_pullback(l, X, v)
end


# ------------------------------------------------------------------
#   Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::BiDMap) = 
    print(io, "BiDMap layer with a domain-agnostic diagonal matrix D holding ", 
        length(l.d_raw), " diagonal elements")