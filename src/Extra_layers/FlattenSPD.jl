# ==============================================================
#   Lower-Triangle Flattening Map:
#
#   y = vech_w(X),
#
#   where X ∈ ℝⁿˣⁿ is the input SPD matrix and vech_w(·) stacks the
#   columns of the lower triangle (diagonal included) of its
#   symmetric part (X + Xᵀ)/2 into a vector of length n(n+1)/2,
#   multiplying the off-diagonal elements by the weight w
#   (default √2) and leaving the diagonal elements unchanged.
#   For a symmetric X, (X + Xᵀ)/2 = X.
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

Flattening map vectorizing the lower triangular part (diagonal included) of symmetric input matrices,
with the off-diagonal elements multiplied by the weight ``w`` (`offdiag_w`, by default ``\\sqrt{2}``).

If ``n`` is the order of the input matrices, the outputs are vectors of length ``n(n+1)/2``.
For a batch of ``B`` input matrices, the output is a ``n(n+1)/2 \\times B`` matrix.

**Forward**

``y_b = \\textrm{vech}_{w}\\big(\\textrm{sym}(X_b)\\big), \\qquad \\textrm{sym}(X) = (X + X^T)/2``

where ``X_b`` is the ``b``-th matrix of a batch of SPD matrices of order ``n``, stored as an array of size
``n \\times n \\times B``, ``B`` being the batch size, and ``y_b`` is the ``b``-th column
of the output batch:

``\\big[\\,y_1\\ \\ y_2\\ \\cdots\\ y_B\\,\\big]``

The operator ``\\textrm{vech}_{w}`` stacks the columns of the lower triangle, from the diagonal downward,
multiplying the off-diagonal elements by ``w``:

``\\textrm{vech}_{w}(S) = (S_{11},\\,wS_{21},\\dots,wS_{n1},\\,S_{22},\\,wS_{32},\\dots,wS_{n2},\\,\\dots,\\,S_{nn})^T``

For symmetric input, ``\\textrm{sym}(X_b) = X_b``.

**Optional Keyword Arguments**
- `type`: the floating-point number type of the layer weight and of the input. Default = Float64.
- `offdiag_w`: the weight ``w`` given to the off-diagonal elements. It is always converted to `type`. Default = ``\\sqrt{2}``.
- `threaded`: if `true`, run some operations in multi-threading mode. Default = false.

**Parametrization**

The layer has no learnable parameters. The weight ``w`` is a fixed hyperparameter. With ``S = \\textrm{sym}(X_b)``,
the element ``[y_b]_k`` is given by

``[y_b]_k = \\begin{cases} S_{ii} & i = j \\\\ w\\,S_{ij} & i > j \\end{cases}``

where

``k = k(i,j) = (j-1)\\,n - \\frac{(j-1)(j-2)}{2} + (i-j+1)``

**Structure**

```julia
struct FlattenSPD{T<:AbstractFloat} <: DomainInvariantLayer
    offdiag_w :: T       # weight given to the off-diagonal elements
    threaded  :: Bool    # multithread over the batch dimension
end
```

**Comments**

With ``|w|=\\sqrt{2}`` the vectorization is isometric on symmetric matrices: if ``A`` and ``B`` are symmetric,
then ``\\langle \\textrm{vech}_{w}(A),\\,\\textrm{vech}_{w}(B)\\rangle = \\textrm{tr}(AB)``,
and in particular ``\\lVert \\textrm{vech}_{w}(A)\\rVert_2 = \\lVert A\\rVert_F``.
With ``w=1`` the output is the plain half-vectorization.
The input must be an array of size ``n \\times n \\times B``; a `DimensionMismatch` is thrown if its first
two dimensions differ.

**Backpropagation**

In this section ``X``, ``y`` denote a single input matrix and output vector. Let ``\\bar{y}`` be the gradient
with respect to ``y``. The gradient ``\\bar{X}`` with respect to ``X`` is the adjoint of the linear forward
map applied to ``\\bar{y}``, and is symmetric:

``\\bar{X}_{ii} = \\bar{y}_{k(i,i)}, \\qquad
\\bar{X}_{ij} = \\bar{X}_{ji} = \\frac{w}{2}\\,\\bar{y}_{k(i,j)} \\quad (i > j)``

Hence ``\\langle \\textrm{vech}_{w}(\\textrm{sym}(dX)),\\,\\bar{y}\\rangle = \\langle dX,\\,\\bar{X}\\rangle_F``
for every ``dX``, symmetric or not, and for every ``w``. This is the adjoint, not the inverse, of
``\\textrm{vech}_{w}``: the inverse would set ``\\bar{X}_{ij} = \\bar{y}_{k(i,j)}/w``. On symmetric
matrices the two coincide only if ``|w|=\\sqrt{2}``.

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

# yb = vech_w(sym(Xb)) for one matrix of the batch (in place in yb).
# The position k in yb is tracked while sweeping the columns of the
# lower triangle. The diagonal element of each column comes first,
# then the off-diagonal ones, which are multiplied by offdiag_w.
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
            yb[k] = offdiag_w * ((Xb[i, j] + Xb[j, i]) / 2)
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

# Adjoint of the forward kernel, for one matrix of the batch:
#   ΔXb[j,j] = Ȳb[k(j,j)]                                 (diagonal)
#   ΔXb[i,j] = ΔXb[j,i] = (offdiag_w / 2) Ȳb[k(i,j)]      for i > j
# Every element of ΔXb is overwritten.
@inline function _flattenspd_pullback_batch!(ΔXb, Ȳb, offdiag_w)
    n = size(ΔXb, 1)
    half_w = offdiag_w / 2
    k = 0
    for j in 1:n
        @inbounds begin
            k += 1
            ΔXb[j, j] = Ȳb[k]
        end
        @inbounds for i in j+1:n
            k += 1
            g = half_w * Ȳb[k]
            ΔXb[i, j] = g
            ΔXb[j, i] = g
        end
    end
    return nothing
end

function _flattenspd_pullback(l::FlattenSPD,
                              X::AbstractArray{T,3}) where {T<:AbstractFloat}

    function pullback(Ȳ)

        ΔY = ChainRulesCore.unthunk(Ȳ)

        ΔY isa ChainRulesCore.AbstractZero &&
            return NoTangent(), NoTangent(), ΔY

        offdiag_w = l.offdiag_w
        ΔX = similar(X)

        # each batch element writes its own slice of ΔX: no data race
        if l.threaded
            Threads.@threads for b in axes(X, 3)
                _flattenspd_pullback_batch!(view(ΔX, :, :, b), view(ΔY, :, b), offdiag_w)
            end
        else
            for b in axes(X, 3)
                _flattenspd_pullback_batch!(view(ΔX, :, :, b), view(ΔY, :, b), offdiag_w)
            end
        end

        return NoTangent(), NoTangent(), ΔX
    end

    return pullback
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
