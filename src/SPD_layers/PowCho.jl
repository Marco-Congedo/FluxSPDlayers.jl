# ==============================================================
#   Learnable Power-Cholesky Tangent Space Mapping:
#
#   Y_ij = L_ij        for i > j,
#   Y_ii = g_λᵢ(L_ii),
#   Y_ij = 0           for i < j,
#
#   where L Lᵀ = X is the Cholesky factorization of the input SPD
#   matrix X ∈ ℝⁿˣⁿ (X + ϵI if robust) and g_λ is the Box-Cox
#   power map g_λ(d) = (d^λ − 1)/λ, with g_0(d) = log(d).
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - Sept. 2026
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct PowCho{T<:AbstractFloat} <: DomainAgnosticLayer
    λ        :: Vector{T}   # one learnable Box-Cox exponent per diagonal element
    n        :: Int         # order of the input matrices (the length of λ is tied to it)
    robust   :: Bool        # if true, diagonal loading X + ϵI before the factorization
    ϵ        :: T           # diagonal loading (used only if robust is true)
    threaded :: Bool        # multithread over the batch dimension
end

# ------------------------------------------------------------------
#  Constructor
#  init_λ = 0 starts the layer as an exact log map on the diagonal,
#  so that training warm-starts from the ordinary logarithmic
#  behavior and departs from it only where this lowers the loss
# ------------------------------------------------------------------
"""
```julia
PowCho(n::Int;
       type::Type{<:AbstractFloat} = Float64,
       robust::Bool = true,
       ϵ::Real = sqrt(eps(type)),
       init_λ::Real = 0,
       threaded::Bool = false)
```

Learnable Power-Cholesky tangent space mapping for SPD matrices. This can be used as a replacement of the [`LogEig`](@ref) layer. 

Instead of an eigendecomposition followed by a fixed logarithm of the eigenvalues, this layer uses a Cholesky factorization and applies a
learnable Box-Cox power map to the (strictly positive) diagonal of the Cholesky factor, leaving its off-diagonal part untouched
(it is already an unconstrained Euclidean quantity). 

The layer is dimension-preserving (``n\\times n`` input, ``n\\times n`` output) and tied to the order ``n`` of the input matrices,
since it learns one exponent per diagonal element ─ see also [`DA_PowCho`](@ref).

**Forward**

For each matrix ``X_b`` of the batch, let ``LL^T=X_b`` be its Cholesky factorization, with ``L`` lower triangular and ``L_{ii}>0``
(``LL^T=X_b+\\epsilon I`` if `robust` is `true`). Then

``Y_{b, ij}=L_{ij}\\ \\ (i>j),\\qquad Y_{b, ii}=g_{\\lambda_i}(L_{ii}),\\qquad Y_{b, ij}=0\\ \\ (i<j)``

where ``X_b`` is a ``n \\times n`` SPD matrix of the input batch, ``Y_b`` is the **lower triangular** corresponding output,
and ``g_\\lambda`` is the Box-Cox power map

``g_\\lambda(d)=\\dfrac{d^\\lambda-1}{\\lambda}\\ \\ (\\lambda\\neq 0),\\qquad g_0(d)=\\log d.``

The operation is applied to each matrix of the batch.

!!! warning
    Since the output matrices are lower triangular, this layer can be placed only as the last in a SPD block
    and must be followed by [`FlattenSPD`](@ref).

**Arguments**
- `n`: the order of the input matrices, which is also the number of learnable exponents. It must be at least 1.
  Inputs of a different order throw a `DimensionMismatch`.

**Optional Keyword Arguments**
- `type`: the floating-point number type of the layer parameters and of the input. The input must have the same element type. Default = Float64.
- `robust`: if `true`, the diagonal loading ``X_b+\\epsilon I`` is applied before the Cholesky factorization. Default = true.
- `ϵ`: the diagonal loading, which must be positive. It is used only if `robust` is `true` and it is always converted to `type`. Default = ``\\sqrt{\\textrm{eps}(\\textrm{type})}``.
- `init_λ`: initial value of all the exponents ``\\lambda_i``. It is always converted to `type`. Default = 0.
- `threaded`: if `true`, run some operations in multi-threading mode. Default = false.

!!! details "Constructed Structure"
    
    ```julia
    struct PowCho{T<:AbstractFloat} <: DomainAgnosticLayer
        λ        :: Vector{T}   # one learnable Box-Cox exponent per diagonal element
        n        :: Int         # order of the input matrices (the length of λ is tied to it)
        robust   :: Bool        # if true, diagonal loading X + ϵI before the factorization
        ϵ        :: T           # diagonal loading (used only if robust is true)
        threaded :: Bool        # multithread over the batch dimension
    end
    ```

**Parametrization**

The exponents ``\\lambda_i``, ``i=1,\\ldots,n``, are learnable and unconstrained, held in a vector of ``n`` elements (one per diagonal
element of ``L``). They are all initialized to ``\\lambda_0`` = `init_λ`. With the default ``\\lambda_0=0``, the diagonal map is exactly the
logarithm, ``g_0=\\log``.

**Comments**

- ``Y_b`` is lower triangular, hence neither symmetric nor SPD. This layer can be followed only by [`FlattenSPD`](@ref).
- The map ``X_b\\mapsto L`` is a bijection between the SPD matrices and the lower triangular matrices with positive diagonal [lin2019](@cite),
  hence no assumption on the barycenter of the data is made. For ``\\lambda_i=0`` the diagonal map is the logarithm, so training is free
  to bend the nonlinearity of each diagonal element away from the logarithm if the data favour it (Power-Cholesky metric).
- The Cholesky factor depends on the order of the variables, hence the layer is not invariant to orthogonal congruence.
- Only the lower triangle of ``X_b`` is read by the factorization, and the gradient ``\\bar{X_b}`` returned by the pullback is symmetric.
- "Robust" here is not an eigenvalue clipping as in the `LogEig` layer: it is a diagonal loading ``X_b+\\epsilon I`` before the factorization. As this is
  a constant additive shift, the adjoint needs no special case: ``\\bar{X_b}`` passes straight through. If `robust` is `false` and the input
  is not numerically positive definite, the factorization throws an error.
- Cost is ``O(n^3)`` per matrix: one Cholesky factorization (about ``n^3/3`` flops, instead of a full symmetric eigendecomposition for
  `LogEig`) in the forward pass, and two triangular solves and one matrix product in the pullback, with no eigengap-dependent term.
  The pullback caches ``L`` of each matrix of the batch.
- Only the lower triangle of ``\\bar{Y_b}`` is used by the pullback, since the upper triangle of ``Y_b`` is constant.
- The Box-Cox map and its derivatives are evaluated without cancellation for ``\\lambda\\to 0``, where
  ``g_\\lambda\\to\\log d``, ``\\partial g_\\lambda/\\partial d\\to 1/d`` and ``\\partial g_\\lambda/\\partial\\lambda\\to\\tfrac{1}{2}(\\log d)^2``.
- If `threaded` is `true`, the loop over the matrices of the batch is multithreaded in both the forward pass and the pullback.
  The result does not depend on it, up to floating-point summation order. As the factorization and the triangular solves call LAPACK/BLAS,
  set `BLAS.set_num_threads(1)` with `threaded=true` to avoid oversubscription.

!!! details "Backpropagation"

    In this section ``X`` and ``Y`` denote single matrices. Let ``\\bar{Y}`` be the gradient with respect to the output ``Y``. For each matrix of the batch:

    1. Through the diagonal power map, using

    ``\\dfrac{\\partial g_\\lambda}{\\partial d}=d^{\\lambda-1},\\qquad \\dfrac{\\partial g_\\lambda}{\\partial\\lambda}=\\dfrac{d^\\lambda(\\lambda\\log d-1)+1}{\\lambda^2}\\ \\ \\Big(\\to\\tfrac{1}{2}(\\log d)^2\\ \\textrm{as}\\ \\lambda\\to 0\\Big):``

    ``\\bar{L}_{ij}=\\bar{Y}_{ij}\\ (i>j),\\qquad \\bar{L}_{ii}=\\bar{Y}_{ii}\\,L_{ii}^{\\lambda_i-1},\\qquad \\bar{\\lambda}_{i(1)}=\\bar{Y}_{ii}\\,\\dfrac{\\partial g_\\lambda}{\\partial\\lambda}(L_{ii};\\lambda_i)``

    2. Through the Cholesky factorization (Murray, 2016), with ``\\Phi`` the lower triangle with the diagonal halved:

    ``P=\\Phi(L^T\\bar{L}),\\qquad S=L^{-T}PL^{-1},\\qquad \\bar{X}=\\tfrac{1}{2}(S+S^T)``

    (two triangular solves, no explicit inverse is formed). The diagonal loading ``X+\\epsilon I`` does not change this expression.

    3. ``\\lambda`` is shared by all matrices of the batch, hence the contributions are summed across the batch:

    ``\\bar{\\lambda}=\\sum_{\\textrm{batch}}\\bar{\\lambda}_{(1)}``

    The fields `n`, `robust`, `ϵ` and `threaded` are not differentiable.

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
function PowCho(n::Int;
                type::Type{<:AbstractFloat} = Float64,
                robust::Bool = true,
                ϵ::Real = sqrt(eps(type)),
                init_λ::Real = 0,
                threaded::Bool = false)

    n >= 1 ||
        throw(ArgumentError("PowCho: `n` must be at least 1"))
    ϵ > 0 ||
        throw(ArgumentError("PowCho: `ϵ` must be positive"))

    T = type

    return PowCho(fill(T(init_λ), n), n, robust, T(ϵ), threaded)
end

# ------------------------------------------------------------------
#  Return the learnable(s) actually applied by the layer
# ------------------------------------------------------------------
learnable(l::PowCho) = (λ = l.λ,)

# ------------------------------------------------------------------
#  Return the in and out dimension as a tuple or string "agnostic"
#  if the layer is dimension-agnostic
# ------------------------------------------------------------------
dims(l::PowCho) = (l.n, l.n)   # NOT agnostic: λ is tied to n

# ------------------------------------------------------------------
#  Return the number of parameters learnt by the layer
# ------------------------------------------------------------------
parameters(l::PowCho) = length(l.λ)

# ------------------------------------------------------------------
#  Forward pass
#  The corresponding backprop rule is implemented below via
#  ChainRulesCore.rrule
# ------------------------------------------------------------------
(l::PowCho)(X::AbstractArray{T,3}) where {T<:AbstractFloat} =
    powcho_batch(X, l.λ, l.ϵ, l.robust, l.threaded)

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::PowCho) =
    print(io, "PowCho layer (n=$(l.n), robust=$(l.robust), ϵ=$(l.ϵ), ",
              "λ∈[$(round(minimum(l.λ), digits=3)), $(round(maximum(l.λ), digits=3))])")


# ------------------------------------------------------------------
#  Box-Cox power map g_λ(d) = (d^λ − 1)/λ, with g_0(d) = log(d).
#  With x = λ log d, expm1(x)/λ is accurate for any λ ≠ 0, including
#  λ → 0, so only the case x = 0 needs care.
# ------------------------------------------------------------------
@inline function _boxcox(d::T, λ::T) where {T<:AbstractFloat}
    ld = log(d)
    x  = λ * ld
    return iszero(x) ? ld : expm1(x) / λ
end

# ------------------------------------------------------------------
#  ∂g_λ/∂d = d^(λ−1). Accurate for any λ, including λ = 0.
# ------------------------------------------------------------------
@inline _dboxcox_dd(d::T, λ::T) where {T<:AbstractFloat} = d^(λ - one(T))

# ------------------------------------------------------------------
#  Coefficients cₘ = (m+1)/(m+2)!, m = 0,…,14, of the series of f below;
#  entry m of the tuple holds the coefficient of x^(m−1)
# ------------------------------------------------------------------
const _BOXCOX_DL_COEF = ntuple(m -> m / factorial(m + 1), 15)

# ------------------------------------------------------------------
#  ∂g_λ/∂λ = (log d)² f(x), with x = λ log d and
#     f(x) = (eˣ(x−1) + 1)/x² = Σₘ (m+1) xᵐ/(m+2)! = 1/2 + x/3 + x²/8 + …
#  so that f(x) → 1/2 as x → 0.
#  The closed form cancels for small x, hence the series (evaluated
#  by nested Horner, up to x¹⁴) is used for |x| < 1/2, where its
#  truncation error is about 1e-18.
# ------------------------------------------------------------------
@inline function _dboxcox_dλ(d::T, λ::T) where {T<:AbstractFloat}
    ld = log(d)
    x  = λ * ld
    if abs(x) < T(0.5)
        s = zero(T)
        for m in 15:-1:1
            s = muladd(s, x, T(_BOXCOX_DL_COEF[m]))
        end
        return ld * ld * s
    else
        return (exp(x) * (x - one(T)) + one(T)) / (λ * λ)
    end
end

# ------------------------------------------------------------------
#  Forward of the k-th matrix of the batch, written in place in the
#  slice k of Y (the output) and of Ls (the Cholesky factor, needed
#  by the adjoint). Both slices are lower triangular, the upper
#  triangle is set to zero. Different k touch disjoint memory, so it
#  is safe to call it from several threads.
# ------------------------------------------------------------------
function _powcho_forward_sample!(Y, Ls, X, k::Int, λ, ϵ, robust::Bool)

    Xk = @view X[:,:,k]
    A  = robust ? Xk + ϵ * I : Matrix(Xk)       # private copy, factorized in place
    L  = cholesky!(Symmetric(A, :L)).L
    n  = size(A, 1)
    z  = zero(eltype(Y))

    @inbounds for j in 1:n
        for i in 1:(j - 1)
            Y[i, j, k]  = z
            Ls[i, j, k] = z
        end
        d = L[j, j]
        Ls[j, j, k] = d
        Y[j, j, k]  = _boxcox(d, λ[j])
        for i in (j + 1):n
            v = L[i, j]
            Ls[i, j, k] = v
            Y[i, j, k]  = v
        end
    end

    return nothing
end

# ------------------------------------------------------------------
#  Batched forward pass - allocates the batch outputs once, stores
#  the per-matrix Cholesky factors needed by the adjoint. If
#  threaded is true the loop over the batch is multithreaded.
# ------------------------------------------------------------------
function _powcho_forward_batch(X::AbstractArray{T,3}, λ::AbstractVector{T}, ϵ::T,
                               robust::Bool, threaded::Bool) where {T<:AbstractFloat}

    size(X, 1) == length(λ) ||
        throw(DimensionMismatch("PowCho: the input matrices are of order $(size(X, 1)) but the layer has $(length(λ)) exponents"))

    Y  = similar(X)
    Ls = similar(X)

    if threaded
        Threads.@threads for k in axes(X, 3)
            _powcho_forward_sample!(Y, Ls, X, k, λ, ϵ, robust)
        end
    else
        for k in axes(X, 3)
            _powcho_forward_sample!(Y, Ls, X, k, λ, ϵ, robust)
        end
    end

    return Ls, Y
end

# ------------------------------------------------------------------
#  Pullback of the k-th matrix of the batch. It writes X̄ in the
#  slice k and the contribution to λ̄ in the column k of λ̄parts.
#  Chain rule through the diagonal power map, then through the
#  Cholesky factorization (Murray, 2016):
#     X̄ = sym( L⁻ᵀ Φ(Lᵀ L̄) L⁻¹ )
#  with two triangular solves and no explicit inverse. Different k
#  touch disjoint memory, so it is safe to call it from several
#  threads.
# ------------------------------------------------------------------
function _powcho_pullback_sample!(X̄, λ̄parts, Ls, Ȳ, λ, k::Int)

    Lk = @view Ls[:,:,k]
    Ȳk = @view Ȳ[:,:,k]
    T  = eltype(Lk)
    n  = size(Lk, 1)

    # --- through the diagonal power map (off-diagonal: identity)
    L̄ = zeros(T, n, n)
    @inbounds for j in 1:n
        d = Lk[j, j]
        for i in (j + 1):n
            L̄[i, j] = Ȳk[i, j]
        end
        L̄[j, j]      = Ȳk[j, j] * _dboxcox_dd(d, λ[j])
        λ̄parts[j, k] = Ȳk[j, j] * _dboxcox_dλ(d, λ[j])
    end

    # --- through A = L Lᵀ: Φ(Lᵀ L̄), Φ = lower triangle with the diagonal halved
    L = LowerTriangular(Lk)
    P = L' * L̄
    @inbounds for j in 1:n
        for i in 1:(j - 1)
            P[i, j] = zero(T)
        end
        P[j, j] /= 2
    end

    Z = L' \ P                                  # L⁻ᵀ P
    S = Z / L                                   # L⁻ᵀ P L⁻¹
    @views X̄[:,:,k] .= (S .+ S') ./ 2           # symmetrize the cotangent

    return nothing
end

# ------------------------------------------------------------------
#  Public batched forward function, with custom ChainRules adjoint
# ------------------------------------------------------------------
function powcho_batch(X::AbstractArray{T,3}, λ::AbstractVector{T}, ϵ::T,
                      robust::Bool, threaded::Bool) where {T<:AbstractFloat}

    _, Y = _powcho_forward_batch(X, λ, ϵ, robust, threaded)
    return Y
end

function ChainRulesCore.rrule(::typeof(powcho_batch),
                              X::AbstractArray{T,3},
                              λ::AbstractVector{T},
                              ϵ::T,
                              robust::Bool,
                              threaded::Bool) where {T<:AbstractFloat}

    Ls, Y = _powcho_forward_batch(X, λ, ϵ, robust, threaded)
    n = size(X, 1)
    B = size(X, 3)

    function powcho_batch_pullback(ΔY)
        Ȳ = ChainRulesCore.unthunk(ΔY)
        X̄ = similar(X)

        # per-matrix contributions to the gradient of the shared exponents
        λ̄parts = zeros(T, n, B)

        if threaded
            Threads.@threads for k in 1:B
                _powcho_pullback_sample!(X̄, λ̄parts, Ls, Ȳ, λ, k)
            end
        else
            for k in 1:B
                _powcho_pullback_sample!(X̄, λ̄parts, Ls, Ȳ, λ, k)
            end
        end

        # --- sum across the batch (shared parameters)
        λ̄ = vec(sum(λ̄parts; dims = 2))

        return NoTangent(), X̄, λ̄, NoTangent(), NoTangent(), NoTangent()
    end

    return Y, powcho_batch_pullback
end