# ==============================================================
#   ReLU Eigenvalue Rectification:
#
#   Y = U max(Λ, ϵ) Uᵀ,
#
#   where X = U Λ Uᵀ is the eigendecomposition of the input SPD
#   matrix X ∈ ℝⁿˣⁿ and the maximum is taken element-wise.
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - July 2026
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct ReEig{T<:AbstractFloat} <: DomainInvariantLayer
    ϵ        :: T       # lower bound for the eigenvalues (not trainable)
    threaded :: Bool    # multithread over the batch dimension (no effect yet)
end

# ------------------------------------------------------------------
#  Constructor
# ------------------------------------------------------------------
"""
```julia
ReEig(; type::Type{<:AbstractFloat} = Float64,
        ϵ::Real = 1e-3,
        threaded::Bool = false)
```

ReLU (rectified linear unit) non-linear activation for SPD matrices. This is the "ReEig" layer of SPDnet-like architectures [huang2017](@cite). 
It rectifies the eigenvalues of each matrix of the input batch, replacing those smaller than the threshold ``\\epsilon`` by ``\\epsilon``. 
The layer does not learn any parameter.

The layer is dimension-preserving and [domain-invariant](@ref "SPD Layers").

**Forward**

For each matrix ``X_b`` of the batch, let ``X_b=U\\Lambda U^T`` be its eigendecomposition. Then

``Y_b = U\\,\\max(\\Lambda,\\epsilon)\\,U^T``

where ``X_b`` is the ``n \\times n`` SPD matrix of input batch, ``Y_b`` is corresponding output and ``\\max(\\Lambda,\\epsilon)`` is the diagonal
matrix whose elements are ``\\max(\\lambda_i,\\epsilon)``. The operation is applied to each matrix of the batch.

**Arguments**

None. 

**Optional Keyword Arguments**
- `type`: the floating-point number type of the input. It is the type of ``\\epsilon``. The input must have the same element type. Default = Float64.
- `ϵ`: the threshold for the eigenvalues, which must be positive. It is always converted to `type`. Default = 1e-3.
- `threaded`: if `true`, run some operations in multi-threading mode. At present it has no effect, because the spectral primitives do not support multi-threading yet; it is accepted for consistency with the other layers. Default = false.

**Examples**

[SPDnet](@ref) ─ [DASPnet](@ref)

!!! details "Constructed Structure"

    ```julia
    struct ReEig{T<:AbstractFloat} <: DomainInvariantLayer
        ϵ        :: T       # lower bound for the eigenvalues (not trainable)
        threaded :: Bool    # multithread over the batch dimension (no effect yet)
    end
    ```

**Parametrization** None. 

**Comments**

- ``Y_b`` is SPD regardless ``X_b``, with all eigenvalues greater than or equal to ``\\epsilon>0``, and it has the same eigenvectors as ``X``.
- The layer is invariant to orthogonal congruence: ``f(UX_bU^T)=Uf(X)U^T`` for ``U`` orthogonal. It is idempotent, and it is the identity map for
  the matrices whose eigenvalues are all greater than or equal to ``\\epsilon``.
- The gradient is zero for the rectified eigenvalues (``\\lambda_i\\leq\\epsilon``). Once the spectrum of the inputs clears ``\\epsilon``, the layer is permanently inactive.
- The backward pass depends on the eigengap: the divided differences ``\\Gamma_{ij}`` are ill-conditioned for nearly equal eigenvalues.
- Cost is ``O(n^3)`` per matrix, dominated by the eigendecomposition.
- If this layer is followed by a [`LogEig`](@ref) layer, use instead `LogEig` with the keyword argument `robust=true`.
- The computation is delegated to the spectral primitive `relur` (in `ChainRulesSPD.jl`), which implements its own ChainRules pullback.
  The primitive requires ``\\epsilon`` to have the same type as the input, hence `type` must match the element type of the input.

!!! details "Backpropagation"

    In this section ``X`` and ``Y`` denote single matrices. Let ``\\bar{Y}`` be the gradient with respect to the output ``Y``, with symmetric part ``\\bar{Y}_s=\\tfrac{1}{2}(\\bar{Y}+\\bar{Y}^T)``, and let
    ``f(\\lambda)=\\max(\\lambda,\\epsilon)``. For each matrix of the batch, with ``X=U\\Lambda U^T`` and ``\\lambda_i`` the eigenvalues:

    ``\\bar{X} = U\\,\\big(\\Gamma\\circ(U^T\\bar{Y}_sU)\\big)\\,U^T``

    where ``\\circ`` is the Hadamard product and ``\\Gamma`` is the matrix of the divided differences of ``f``:

    ``\\Gamma_{ij}=\\dfrac{f(\\lambda_i)-f(\\lambda_j)}{\\lambda_i-\\lambda_j}\\ \\textrm{if}\\ \\lambda_i\\neq\\lambda_j,\\qquad \\Gamma_{ii}=f'(\\lambda_i),``

    with

    ``f'(\\lambda)=\\begin{cases}1 & \\lambda>\\epsilon\\\\ 0 & \\lambda\\leq\\epsilon\\end{cases}``

    The fields `ϵ` and `threaded` are not differentiable.

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
function ReEig(; type::Type{<:AbstractFloat} = Float64,
                 ϵ::Real = 1e-3,
                 threaded::Bool = false)

    ϵ > 0 || throw(ArgumentError("ReEig: `ϵ` must be positive"))

    return ReEig(type(ϵ), threaded)
end

# ------------------------------------------------------------------
#  Return the learnable(s) actually applied by the layer
# ------------------------------------------------------------------
learnable(l::ReEig) = nothing

# ------------------------------------------------------------------
#  Return the in and out dimension as a tuple or string "agnostic"
#  if the layer is dimension-agnostic
# ------------------------------------------------------------------
dims(l::ReEig) = "agnostic"

# ------------------------------------------------------------------
#  Return the number of parameters learnt by the layer
# ------------------------------------------------------------------
parameters(l::ReEig) = 0

# ------------------------------------------------------------------
#  Forward pass
#  The backprop rule is implemented in the spectral primitive
#  `relur` (ChainRulesSPD.jl)
# ------------------------------------------------------------------
(l::ReEig)(X::AbstractArray{T,3}) where {T<:AbstractFloat} =
    relur(X, l.ϵ)

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::ReEig) =
    print(io, "ReEig layer (ϵ = $(l.ϵ))")