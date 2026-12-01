# ==============================================================
#   Lower-Triangle Flattening Map: 
#   
#   y = vech_w(X), 
#   
#   where X ∈ ℝⁿˣⁿ is the input SPD matrix and vech_w(·) stacks the
#   columns of its lower triangle (diagonal included) into a
#   vector of length n(n+1)/2, multiplying the off-diagonal
#   elements by the weight w (default √2) and leaving the diagonal
#   elements unchanged.
#   The map has no parameters and is dimension-agnostic: the
#   order n is read from the input.
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - Oct 2026
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition 
# ------------------------------------------------------------------
struct FlattenSPD{T<:AbstractFloat} <: DomainInvariantLayer
    offdiag_w :: T       # weight given to the off-diagonal elements
    threaded  :: Bool    # multithread over the batch dimension
end

# ------------------------------------------------------------------
#  Constructor
# ------------------------------------------------------------------
"""
```julia
FlattenSPD(; type::Type{<:AbstractFloat} = Float64,
             offdiag_w::Real = sqrt(type(2)),
             threaded::Bool = false)
```

Flattening map vectorizing the lower triangular part (diagonal included) of the square input matrices,
with the off-diagonal elements multiplied by the weight ``w`` (`offdiag_w`, by default ``\\sqrt{2}``).

If ``n`` is the order of the input matrices, the output are vectors  of length ``n(n+1)/2``.
For a batch of ``B`` input matrices, the output is a ``n(n+1)/2 \\times B`` matrix.

**Forward**

``y_b = \\textrm{vech}_{w}(X_b)``

where ``X_b`` is the ``b``-th matrix of a batch of SPD matrices of order ``n``, stored as an array of size
``n \\times n \\times B``, ``B`` being the batch size, and ``y_b`` is the ``b``-th column
of the output batch:

``\\big[\\,\\textrm{vech}_{w}(X_1)\\ \\ \\textrm{vech}_{w}(X_2)\\ \\cdots\\ \\textrm{vech}_{w}(X_B)\\,\\big]``

The operator ``\\textrm{vech}_{w}`` stacks the columns of the lower triangle, from the diagonal downward,
multiplying the off-diagonal elements by ``w``:

``\\textrm{vech}_{w}(X_b) = (X_{b, 11},\\,wX_{b, 21},\\dots,wX_{b, n1},\\,X_{b, 22},\\,wX_{b, 32},\\dots,wX_{b, n2},\\,\\dots,\\,X_{b, nn})^T``

The operation is applied to each matrix of the batch.

**Optional Keyword Arguments**
- `type`: the floating-point number type of the layer weight and of the input. Default = Float64.
- `offdiag_w`: the weight ``w`` given to the off-diagonal elements. It is always converted to `type`. Default = ``\\sqrt{2}``.
- `threaded`: if `true`, run some operations in multi-threading mode. Default = false.

**Parametrization**

The layer has no learnable parameters. The weight ``w`` is a fixed hyperparameter. The element ``[y_b]_k`` is given by

``[y_b]_k = \\begin{cases} [X_b]_{ij} & i = j \\\\ w\\,[X_b]_{ij} & i > j \\end{cases}``

where

``k = k(i,j) = (j-1)\\,n - \\frac{(j-1)(j-2)}{2} + (i-j+1)``

**Structure**

Construct structure

```julia
struct FlattenSPD{T<:AbstractFloat} <: DomainInvariantLayer
    offdiag_w :: T       # weight given to the off-diagonal elements
    threaded  :: Bool    # multithread over the batch dimension
end
```

**Comments**

The strict upper triangle of ``X_b`` is ignored. With the default weight ``w=\\sqrt{2}`` the vectorization
is isometric for symmetric matrices: if ``A`` and ``B`` are symmetric, then
``\\langle \\textrm{vech}_{w}(A),\\,\\textrm{vech}_{w}(B)\\rangle = \\textrm{tr}(AB)``,
and in particular ``\\lVert \\textrm{vech}_{w}(X)\\rVert_2 = \\lVert X\\rVert_F``.
With ``w=1`` the output is the plain half-vectorization.
The input must be an array of size ``n \\times n \\times B``; a `DimensionMismatch` is thrown if its first
two dimensions differ.

**Backpropagation**

In this section ``X`` and ``Y`` denote single matrices. Let ``\\bar{Y}`` be the gradient with respect to the output ``Y``. The map is linear, so its adjoint
applies the same weights as the forward pass. For each matrix ``b`` of the batch:

``[\\bar{X}_b]_{ij} = \\begin{cases} [\\bar{Y}]_{k(i,j),\\,b} & i = j \\\\ w\\,[\\bar{Y}]_{k(i,j),\\,b} & i > j \\\\ 0 & i < j \\end{cases}``

where ``k(i,j)`` is the index given in **Parametrization**. That is, the gradient is scattered back to the
lower triangle, scaled by ``w`` off the diagonal, and is zero on the strict upper triangle.
The layer has no learnable parameters, hence there is no gradient with respect to the layer.
The fields `offdiag_w` and `threaded` are not differentiable.
"""
FlattenSPD(; type::Type{<:AbstractFloat} = Float64,
             offdiag_w::Real = sqrt(type(2)),
             threaded::Bool = false) =
    FlattenSPD(type(offdiag_w), threaded)


# ------------------------------------------------------------------
#   Return the learnable(s) actually applied by the layer
#   (the layer has none)
# ------------------------------------------------------------------
learnable(l::FlattenSPD) = nothing

# ------------------------------------------------------------------
#  Return the in and out dimension as a tuple or string "agnostic"
#  if the layer is dimension-agnostic 
# ------------------------------------------------------------------
dims(l::FlattenSPD) = "agnostic"

# ------------------------------------------------------------------
#   Return the number of parameters learnt by the layer
# ------------------------------------------------------------------
parameters(l::FlattenSPD) = 0


# ------------------------------------------------------------------
# Forward pass
# ------------------------------------------------------------------

# yb = vech_w(Xb) for one matrix of the batch (in place in yb).
# The position k in yb is tracked while sweeping the columns of Xb,
# so that both reads and writes are column-major contiguous.
# The diagonal element of each column comes first, then the
# off-diagonal ones, which are multiplied by offdiag_w.
@inline function _flattenspd_forward_batch!(yb, Xb, offdiag_w)
    n = size(Xb, 1)
    k = 0
    for j in 1:n
        @inbounds begin
            k += 1
            yb[k] = Xb[j, j]
        end
        @inbounds for i in j+1:n
            k += 1
            yb[k] = offdiag_w * Xb[i, j]
        end
    end
    return yb
end

function _flattenspd_forward(l::FlattenSPD, X::AbstractArray{T,3}) where {T<:AbstractFloat}

    n = size(X, 1)
    size(X, 2) == n || throw(DimensionMismatch(
        "FlattenSPD expects input of size (n, n, B), got $(size(X))"))

    offdiag_w = l.offdiag_w
    Y = similar(X, n * (n + 1) ÷ 2, size(X, 3))

    if l.threaded
        Threads.@threads for b in axes(X, 3)
            _flattenspd_forward_batch!(view(Y, :, b), view(X, :, :, b), offdiag_w)
        end
    else
        for b in axes(X, 3)
            _flattenspd_forward_batch!(view(Y, :, b), view(X, :, :, b), offdiag_w)
        end
    end

    return Y
end

function flattenspd_forward(l::FlattenSPD, X::AbstractArray{T,3}) where {T<:AbstractFloat}

    return _flattenspd_forward(l, X)
end

(l::FlattenSPD)(X::AbstractArray{T,3}) where {T<:AbstractFloat} = flattenspd_forward(l, X)


# ------------------------------------------------------------------
# Backward pass
# ------------------------------------------------------------------

# For one matrix of the batch:
#   ΔXb[j,j] = Ȳb[k(j,j)]                    (diagonal)
#   ΔXb[i,j] = offdiag_w Ȳb[k(i,j)]          for i > j  (strictly lower triangle)
# ΔXb must be zero on entry: the strict upper triangle is left untouched.
@inline function _flattenspd_pullback_batch!(ΔXb, Ȳb, offdiag_w)
    n = size(ΔXb, 1)
    k = 0
    for j in 1:n
        @inbounds begin
            k += 1
            ΔXb[j, j] = Ȳb[k]
        end
        @inbounds for i in j+1:n
            k += 1
            ΔXb[i, j] = offdiag_w * Ȳb[k]
        end
    end
    return nothing
end

function _flattenspd_pullback(l::FlattenSPD,
                              X::AbstractArray{T,3}) where {T<:AbstractFloat}

    function pullback(Ȳ)

        Ȳ = ChainRulesCore.unthunk(Ȳ)

        offdiag_w = l.offdiag_w
        ΔX = zero(X)

        # each batch element writes its own slice of ΔX: no data race
        if l.threaded
            Threads.@threads for b in axes(X, 3)
                _flattenspd_pullback_batch!(view(ΔX, :, :, b), view(Ȳ, :, b), offdiag_w)
            end
        else
            for b in axes(X, 3)
                _flattenspd_pullback_batch!(view(ΔX, :, :, b), view(Ȳ, :, b), offdiag_w)
            end
        end

        return NoTangent(), NoTangent(), ΔX
    end

    pullback
end

function ChainRulesCore.rrule(::typeof(flattenspd_forward),
                              l::FlattenSPD,
                              X::AbstractArray{T,3}) where {T<:AbstractFloat}

    Y = _flattenspd_forward(l, X)

    return Y, _flattenspd_pullback(l, X)
end


# ------------------------------------------------------------------
#   Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::FlattenSPD) = print(io, "FlattenSPD layer: dimension-agnostic map from SPD matrices of order n to vectors of length n(n+1)/2 (off-diagonal elements weighted by ", l.offdiag_w, ")")