# ==============================================================
#   Tangent Space Mapping at the Identity (Matrix Logarithm):
#
#   Y = log(X) = U log(Λ) Uᵀ,
#
#   where X = U Λ Uᵀ is the eigendecomposition of the input SPD
#   matrix X ∈ ℝⁿˣⁿ. The robust version applies log(max(Λ, ϵ)).
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - July 2026
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct LogEig{T<:AbstractFloat} <: DomainInvariantLayer
    robust   :: Bool    # if true, rectify the eigenvalues at ϵ before the logarithm
    ϵ        :: T       # lower bound for the eigenvalues (used only if robust is true)
    threaded :: Bool    # multithread over the batch dimension (no effect yet)
end

# ------------------------------------------------------------------
#  Constructor
# ------------------------------------------------------------------
"""
```julia
LogEig(; type::Type{<:AbstractFloat} = Float64,
         robust::Bool = false,
         ϵ::Real = sqrt(eps(type)),
         threaded::Bool = false)
```

Tangent space mapping of SPD matrices at the identity, that is, the matrix logarithm. It is the
"LogEig" layer of SPDnet-like architectures [huang2017](@cite). 
The robust version rectifies the eigenvalues below a threshold before
taking the logarithm, which avoids the divergence of the logarithm for (nearly) singular inputs;
this effectively amounts to prepending a [`ReEig`](@ref) layer.
The layer does not learn any parameter. 

The layer is dimension-preserving and [domain-invariant](@ref "SPD Layers").

**Forward**

For each matrix ``X_b`` of the batch, let ``X_b=U\\Lambda U^T`` be its eigendecomposition. Then

``Y_b = U\\,f(\\Lambda)\\,U^T``

where ``X_b`` is a ``n \\times n`` SPD matrix of the input batch, ``Y_b`` is the corresponding output and ``f(\\Lambda)``
is the diagonal matrix obtained by applying the scalar function ``f`` to the eigenvalues, with

``f(\\lambda)=\\log(\\lambda)`` if `robust` is `false`, ``\\qquad f(\\lambda)=\\log\\big(\\max(\\lambda,\\epsilon)\\big)`` if `robust` is `true`.

The operation is applied to each matrix of the batch.

**Arguments**

None. 

**Optional Keyword Arguments**
- `type`: the floating-point number type of the input. It is the type of ``\\epsilon``. The robust version requires it to be the same as the element type of the input. Default = Float64.
- `robust`: if `true`, the eigenvalues of the input are rectified at `ϵ` before the logarithm. Default = false.
- `ϵ`: lower bound for the eigenvalues, which must be positive. It is used only if `robust` is `true` and it is always converted to `type`. Default = ``\\sqrt{\\textrm{eps}(\\textrm{type})}``.
- `threaded`: if `true`, run some operations in multi-threading mode. At present it has no effect, because the spectral primitives do not support multi-threading yet; it is accepted for consistency with the other layers. Default = false.


**Examples**

[SPDnet](@ref) ─ [DASPnet](@ref)

!!! details "Constructed Structure"

    ```julia
    struct LogEig{T<:AbstractFloat} <: DomainInvariantLayer
        robust   :: Bool    # if true, rectify the eigenvalues at ϵ before the logarithm
        ϵ        :: T       # lower bound for the eigenvalues (used only if robust is true)
        threaded :: Bool    # multithread over the batch dimension (no effect yet)
    end
    ```

**Parametrization** None. 

**Comments**

- ``Y_b`` is symmetric, but in general not positive definite: the logarithm maps the SPD manifold onto the vector space
  of the symmetric matrices (tangent space at the identity). It is typically followed by vectorization ─ see [`FlattenSPD`](@ref) ─ and a Euclidean head.
  - The layer is invariant to orthogonal congruence: ``f(UXU^T)=Uf(X)U^T`` for ``Q`` orthogonal.
- If `robust` is `false`, the output diverges as the smallest eigenvalue of ``X_b`` approaches zero. If `robust` is `true`,
  the eigenvalues of ``Y_b`` are bounded below by ``\\log\\epsilon``, but the gradient is zero for the rectified eigenvalues
  (``\\lambda\\leq\\epsilon``).
- The backward pass depends on the eigengap: the divided differences ``\\Gamma_{ij}`` are ill-conditioned for nearly equal
  eigenvalues.
- Cost is ``O(n^3)`` per matrix, dominated by the eigendecomposition.
- The computation is delegated to the spectral primitives `logr` and `logr_relu` (in `ChainRulesSPD.jl`), which
  implement their own ChainRules pullbacks.
- The robust primitive requires ``\\epsilon`` to have the same type as the input, hence `type` must match the element type
  of the input.

!!! details "Backpropagation"

    In this section ``X`` and ``Y`` denote single matrices. Let ``\\bar{Y}`` be the gradient with respect to the output ``Y``, with symmetric part ``\\bar{Y}_s=\\tfrac{1}{2}(\\bar{Y}+\\bar{Y}^T)``.
    For each matrix of the batch, with ``X=U\\Lambda U^T`` and ``\\lambda_i`` the eigenvalues:

    ``\\bar{X} = U\\,\\big(\\Gamma\\circ(U^T\\bar{Y}_sU)\\big)\\,U^T``

    where ``\\circ`` is the Hadamard product and ``\\Gamma`` is the matrix of the divided differences of ``f``:

    ``\\Gamma_{ij}=\\dfrac{f(\\lambda_i)-f(\\lambda_j)}{\\lambda_i-\\lambda_j}\\ \\textrm{if}\\ \\lambda_i\\neq\\lambda_j,\\qquad \\Gamma_{ii}=f'(\\lambda_i),``

    with

    ``f'(\\lambda)=\\dfrac{1}{\\lambda}`` if `robust` is `false`, ``\\qquad f'(\\lambda)=\\begin{cases}1/\\lambda & \\lambda>\\epsilon\\\\ 0 & \\lambda\\leq\\epsilon\\end{cases}`` if `robust` is `true`.

    The fields `robust`, `ϵ` and `threaded` are not differentiable.

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
function LogEig(; type::Type{<:AbstractFloat} = Float64,
                  robust::Bool = false,
                  ϵ::Real = sqrt(eps(type)),
                  threaded::Bool = false)

    ϵ > 0 || throw(ArgumentError("LogEig: `ϵ` must be positive"))

    return LogEig(robust, type(ϵ), threaded)
end

# ------------------------------------------------------------------
#  Return the learnable(s) actually applied by the layer
# ------------------------------------------------------------------
learnable(::LogEig) = nothing

# ------------------------------------------------------------------
#  Return the in and out dimension as a tuple or string "agnostic"
#  if the layer is dimension-agnostic
# ------------------------------------------------------------------
dims(::LogEig) = "agnostic"

# ------------------------------------------------------------------
#   Return the number of parameters learnt by the layer
# ------------------------------------------------------------------
parameters(::LogEig) = 0

# ------------------------------------------------------------------
#  Forward pass
#  The backprop rules are implemented in the spectral primitives
#  `logr` and `logr_relu` (ChainRulesSPD.jl)
# ------------------------------------------------------------------
(l::LogEig)(X::AbstractArray{T,3}) where {T<:AbstractFloat} =
    l.robust ? logr_relu(X, l.ϵ) : logr(X)

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::LogEig) =
    print(io, "LogEig layer (robust=$(l.robust), ϵ=$(l.ϵ))")