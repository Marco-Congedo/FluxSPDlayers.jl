# ==============================================================
#   Power Normalization:
#
#   Y = Xᵖ = U Λᵖ Uᵀ,
#
#   where X = U Λ Uᵀ is the eigendecomposition of the input SPD
#   matrix X ∈ ℝⁿˣⁿ and p is a learnable scalar exponent.
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - July 2026
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct NorPow{T<:AbstractFloat} <: DomainAgnosticLayer
    p        :: Vector{T}   # one-element learnable scalar exponent
    threaded :: Bool        # multithread over the batch dimension (no effect yet)
end

# ------------------------------------------------------------------
#  Constructor
#  p is held in a vector of one element, so that it can be learnt
# ------------------------------------------------------------------
"""
```julia
NorPow(; type::Type{<:AbstractFloat} = Float64,
         init_p::Real = 1,
         threaded::Bool = false)
```

Power normalization layer for SPD matrices. It learns a scalar exponent ``p`` and raises each matrix of the batch to the
power ``p``. In the log-eigenvalue domain this amounts to scaling the logarithm of the eigenvalues by ``p``, that is, to a
shrinking (``|p|<1``) or a stretching (``|p|>1``) of the spectrum around the identity. In terms of Riemannian geometry,
the layers moves each matrix ``X_b`` along the geodesic from the identity matrix to ``X_b`` with step ``p``, which explains 
geometrically the aforementioned shrinking (``|p|<1``) or stretching (``|p|>1``).

The layer is dimension-preserving and [domain-agnostic](@ref "SPD Layers") ─ see also [`DA_NorPow`](@ref).

**Forward**

For each matrix ``X_b`` of the batch, let ``X_b=U\\Lambda U^T`` be its eigendecomposition. Then

``Y_b = X_b^p = U\\,\\Lambda^p\\,U^T``

where ``X_b`` is a ``n \\times n`` SPD matrix in the input batch, ``Y_b`` is the corresponding output, ``p`` is the learnable exponent
and ``\\Lambda^p`` is the diagonal matrix of the eigenvalues of ``X_b`` raised to the power ``p``. The operation is applied to each
matrix of the batch.

**Arguments**

None. 

**Optional Keyword Arguments**
- `type`: the floating-point number type of the layer parameter and of the input. The input must have the same element type. Default = Float64.
- `init_p`: initial value of ``p``. It is always converted to `type`. Default = 1 (do-nothing).
- `threaded`: if `true`, run some operations in multi-threading mode. At present it has no effect, because the spectral primitives do not support multi-threading yet; it is accepted for consistency with the other layers. Default = false.

!!! details "Constructed Structure"
    
    ```julia
    struct NorPow{T<:AbstractFloat} <: DomainAgnosticLayer
        p        :: Vector{T}   # one-element learnable scalar exponent
        threaded :: Bool        # multithread over the batch dimension (no effect yet)
    end
    ```

**Parametrization**

``p`` is learnable and unconstrained. It is held in a vector of one element, with default `init_p`.

**Comments**

- ``Y_b`` is SPD for any ``p`` if ``X_b`` is SPD, has eigenvalues ``\\lambda_i^p`` and its eigenvectors are those of ``X``.
- The eigenvalue ``\\lambda=1`` is a fixed point of the map. For ``p=1`` the layer is the identity and for ``p=0`` it returns the identity matrix.
  For ``p<0`` the order of the eigenvalues is reversed.
- The layer is invariant to orthogonal congruence: ``f(UX_bU^T)=Uf(X)U^T`` for ``U`` orthogonal.
- The exponent is unconstrained, hence training can drive ``p`` through zero or to negative values. For ``p<1`` the derivative
  ``p\\lambda^{p-1}`` diverges as ``\\lambda\\to 0``, so nearly singular inputs give large gradients.
- The backward pass depends on the eigengap: the divided differences ``\\Gamma_{ij}`` are ill-conditioned for nearly equal eigenvalues.
- Cost is ``O(n^3)`` per matrix, dominated by the eigendecomposition.
- The computation is delegated to the spectral primitive `powerr_p` (in `ChainRulesSPD.jl`), which implements its own
  ChainRules pullback.
- The primitive requires ``p`` to have the same type as the input, hence `type` must match the element type of the input.

!!! details "Backpropagation"

    In this section ``X`` and ``Y`` denote single matrices. Let ``\\bar{Y}`` be the gradient with respect to the output ``Y``, with symmetric part ``\\bar{Y}_s=\\tfrac{1}{2}(\\bar{Y}+\\bar{Y}^T)``.
    For each matrix of the batch, with ``X=U\\Lambda U^T`` and ``\\lambda_i`` the eigenvalues, let ``f(\\lambda)=\\lambda^p``.

    1. Gradient with respect to the input:

    ``\\bar{X} = U\\,\\big(\\Gamma\\circ(U^T\\bar{Y}_sU)\\big)\\,U^T``

    where ``\\circ`` is the Hadamard product and ``\\Gamma`` is the matrix of the divided differences of ``f``:

    ``\\Gamma_{ij}=\\dfrac{\\lambda_i^p-\\lambda_j^p}{\\lambda_i-\\lambda_j}\\ \\textrm{if}\\ \\lambda_i\\neq\\lambda_j,\\qquad \\Gamma_{ii}=p\\,\\lambda_i^{p-1}.``

    2. Gradient with respect to the exponent, using ``\\partial\\lambda^p/\\partial p=\\lambda^p\\log\\lambda``:

    ``\\bar{p}_{(1)} = \\sum_i \\lambda_i^p\\log(\\lambda_i)\\,\\big[U^T\\bar{Y}U\\big]_{ii}=\\big\\langle\\bar{Y},\\,X^p\\log X\\big\\rangle``

    3. ``p`` is shared by all matrices of the batch, hence the contributions are summed across the batch:

    ``\\bar{p}=\\sum_{\\textrm{batch}}\\bar{p}_{(1)}``

    The field `threaded` is not differentiable.

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
function NorPow(; type::Type{<:AbstractFloat} = Float64,
                  init_p::Real = 1,
                  threaded::Bool = false)

    return NorPow([type(init_p)], threaded)
end

# ------------------------------------------------------------------
#  Return the learnable(s) actually applied by the layer
# ------------------------------------------------------------------
learnable(l::NorPow) = (p = l.p[1],)

# ------------------------------------------------------------------
#  Return the in and out dimension as a tuple or string "agnostic"
#  if the layer is dimension-agnostic
# ------------------------------------------------------------------
dims(l::NorPow) = "agnostic"

# ------------------------------------------------------------------
#  Return the number of parameters learnt by the layer
# ------------------------------------------------------------------
parameters(l::NorPow) = 1

# ------------------------------------------------------------------
#  Forward pass
#  The backprop rule is implemented in the spectral primitive
#  `powerr_t` (ChainRulesSPD.jl)
# ------------------------------------------------------------------
(l::NorPow)(X::AbstractArray{T,3}) where {T<:AbstractFloat} =
    powerr_t(X, l.p[1])

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::NorPow{T}) where {T} =
    print(io, "NorPow{$T} layer performing Xᵖ with learnable scalar p=$(round(l.p[1], digits=3))")