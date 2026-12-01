# ==============================================================
#   Element-wise (Hadamard) Polynomial Non-Linear Activation:
#
#   Y = ∑ₖ aₖ/k! X∘ᵏ,   k = 1,…,K   (k = 0,…,K if zeroterm),
#
#   where X ∈ ℝⁿˣⁿ is the input SPD matrix, X∘ᵏ is the k-th
#   Hadamard (element-wise) power and aₖ = softexp(αₖ) > 0 are
#   learnable coefficients.
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - July 2026
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct PolyAct{T<:AbstractFloat} <: DomainAgnosticLayer
    α         :: Vector{T}   # unconstrained learnable parameters, aₖ = softexp(αₖ)
    K         :: Int         # maximum expansion order
    zeroterm  :: Bool        # whether the term k=0 is included
    oddonly   :: Bool        # whether the even terms k≥2 are initialized very small (initialization only)
    curvature :: T           # curvature of the softexp function (not trainable)
    c_min     :: T           # lower bound for the coefficients (not trainable)
    threaded  :: Bool        # multithread over the batch dimension
end


# ------------------------------------------------------------------
#  Inverse of softplus, y > 0, stable also for large y. Used to
#  initialize the raw parameters
# ------------------------------------------------------------------
_polyact_isoftplus(y::T) where {T<:AbstractFloat} = y + log(-expm1(-y))

# ------------------------------------------------------------------
#  Constructor
#  The raw parameters α are initialized through the inverse of softexp,
#  so that the effective coefficients aₖ = softexp(αₖ) start at
#     aₖ = c_min + (1-c_min) tₖ
#  with  t₀ = 0.01/K (if zeroterm), t₁ = 1/K, tₖ = 1/K² for k ≥ 2,
#  and tₖ = c_min for the even k ≥ 2 if oddonly.
# ------------------------------------------------------------------
"""
```julia
PolyAct(K::Int;
        type::Type{<:AbstractFloat} = Float64,
        zeroterm::Bool = false,
        oddonly::Bool = true,
        curvature::Real = 6,
        c_min::Real = sqrt(eps(type)),
        threaded::Bool = false)
```

Element-wise (Hadamard) polynomial non-linear activation for SPD matrices, with learnable strictly positive coefficients.
Each entry of the input matrix is passed through the same polynomial of order `K`. 

The layer is dimension-preserving and [domain-agnostic](@ref "SPD Layers") ─ see also [`DA_PolyAct`](@ref).

**Forward**

``Y_b = \\sum_{k=k_0}^{K}\\dfrac{a_k}{k!}\\,X_b^{\\circ k}``

where ``X_b`` is an SPD matrix of the input batch, ``Y_b`` is the corresponding output, ``X_b^{\\circ k}`` is the ``k``-th Hadamard
(element-wise) power of ``X_b``, ``a_k>0`` are the coefficients of the layer and ``k_0=0`` if `zeroterm` is `true`, ``k_0=1`` otherwise.
Entry-wise, ``Y_{b, ij}=P(X_{b, ij})`` with ``P(x)=\\sum_{k=k_0}^{K}a_kx^k/k!``. The operation is applied to each matrix of the batch.

**Arguments**
- `K`: the maximum order of the expansion, which must be at least 1.

**Optional Keyword Arguments**
- `type`: the floating-point number type of the layer parameters and of the input. The input must have the same element type. Default = Float64.
- `zeroterm`: if `true`, the term ``k=0`` is included in the sum. Default = false.
- `oddonly`: if `true`, the even terms ``k\\geq 2`` are initialized very small, so that the polynomial is initially dominated by the odd terms. It affects only the initialization. Default = true.
- `curvature`: curvature ``\\kappa`` of the `softexp` function that maps the unconstrained parameters to the positive coefficients. It must be positive and it is always converted to `type`. Default = 6.
- `c_min`: lower bound ``c_{min}`` of the coefficients, approached but never reached. It must be in the interval ``(0,1)`` and it is always converted to `type`. Default = ``\\sqrt{\\textrm{eps}(\\textrm{type})}``.
- `threaded`: if `true`, run some operations in multi-threading mode. Default = false.

!!! details "Constructed Structure"
    
    ```julia
    struct PolyAct{T<:AbstractFloat} <: DomainAgnosticLayer
        α         :: Vector{T}   # unconstrained learnable parameters, aₖ = softexp(αₖ)
        K         :: Int         # maximum expansion order
        zeroterm  :: Bool        # whether the term k=0 is included
        oddonly   :: Bool        # whether the even terms k≥2 are initialized very small (initialization only)
        curvature :: T           # curvature of the softexp function (not trainable)
        c_min     :: T           # lower bound for the coefficients (not trainable)
        threaded  :: Bool        # multithread over the batch dimension
    end
    ```

!!! details "Parametrization"

    The coefficients are constrained to be positive via the parametrization

    ``a_k = \\textrm{softexp}(\\alpha_k) = c_{min} + (1-c_{min})\\,\\dfrac{\\textrm{softplus}(\\kappa\\alpha_k)}{\\textrm{softplus}(\\kappa)},\\qquad \\textrm{softplus}(x)=\\log(1+e^x)``

    where ``\\alpha_k`` are the unconstrained learnable parameters, held in a vector of ``K`` elements (``K+1`` if `zeroterm` is `true`).
    They are initialized so that ``a_k=c_{min}+(1-c_{min})\\,t_k``, that is, ``\\alpha_k=\\textrm{softplus}^{-1}\\big(t_k\\,\\textrm{softplus}(\\kappa)\\big)/\\kappa``, with

    ``t_0=0.01/K\\ (\\textrm{if zeroterm}),\\qquad t_1=1/K,\\qquad t_k=1/K^2\\ (k\\geq 2),``

    except that ``t_k=c_{min}`` for the even ``k\\geq 2`` if `oddonly` is `true`. The higher weight on ``k=1`` gives the original data
    the largest initial weight.

**Comments**

- ``Y_b`` is SPD for any ``\\alpha`` if ``X_b`` is SPD: by the Schur product theorem, every Hadamard power ``X_b^{\\circ k}`` of an SPD matrix is positive
  semi-definite (the term ``k=0`` is a multiple of the all-ones matrix, also positive semi-definite), the coefficients are strictly positive,
  and the term ``k=1`` (``a_1X``, which is positive definite) is always present.
- ``\\textrm{softexp}`` is strictly increasing with ``a_k>c_{min}``, but it has no upper bound: as ``\\kappa`` grows it tends to
  ``c_{min}+(1-c_{min})\\max(\\alpha,0)``, a smooth rectifier. The gradient vanishes when ``\\kappa\\alpha_k`` is very negative, hence a coefficient
  pushed far below zero stays at ``c_{min}`` and cannot recover.
- With the default ``\\kappa=6``, ``\\textrm{softexp}`` is not close to linear: ``\\textrm{softexp}(0)\\approx c_{min}+0.115``, which is why
  the raw parameters are initialized through the inverse of ``\\textrm{softexp}``. ``\\textrm{softexp}(1)=1`` for any ``\\kappa`` and ``c_{min}``.
- The operation is element-wise, hence the layer is not invariant to orthogonal congruence. The powers grow quickly with the entries
  of ``X_b``, so the layer overflows for large inputs and large ``K``.
- Cost is ``O(Kn^2)`` per matrix. The polynomial is evaluated element by element with Horner's scheme: the forward pass reads ``X_b`` once and
  writes ``Y_b`` once. The pullback is a single pass over ``X_b`` and ``\\bar{Y_b}`` that writes ``\\bar{X_b}`` and accumulates the ``K+1`` sums of the
  gradient of the coefficients. The pullback stores the coefficients only.
- `type` must match the element type of the input.
- If `threaded` is `true`, the loop over the matrices of the batch is multithreaded in both the forward pass and the pullback;
  this is worthwhile only for large batches. In the pullback each matrix accumulates its own sums, which are added afterwards.
  The result does not depend on it.

!!! details "Backpropagation"

    In this section ``X`` and ``Y`` denote single matrices. Let ``\\bar{Y}`` be the gradient with respect to the output ``Y``, and ``P(x)=\\sum_{k=k_0}^{K}a_kx^k/k!``. Then:

    1. Gradient with respect to the input, applied entrywise:

    ``\\bar{X}=\\bar{Y}\\odot P'\\circ X,\\qquad P'(x)=\\sum_{k=\\max(k_0,1)}^{K}\\dfrac{a_k}{(k-1)!}\\,x^{k-1}``

    where ``\\odot`` is the Hadamard product.

    2. Gradient with respect to the coefficients, which are shared by all matrices of the batch and therefore summed across the batch:

    ``\\bar{a}_k=\\dfrac{1}{k!}\\sum_{\\textrm{batch}}\\sum_{ij}\\bar{Y}_{ij}\\,X_{ij}^k``

    3. Through the parametrization ``a_k=\\textrm{softexp}(\\alpha_k)``:

    ``\\bar{\\alpha}_k=\\bar{a}_k\\,\\textrm{softexp}'(\\alpha_k),\\qquad \\textrm{softexp}'(\\alpha)=(1-c_{min})\\,\\dfrac{\\kappa\\,\\sigma(\\kappa\\alpha)}{\\textrm{softplus}(\\kappa)}``

    where ``\\sigma`` is the sigmoid.

    The fields `K`, `zeroterm`, `oddonly`, `curvature`, `c_min` and `threaded` are not differentiable.

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
function PolyAct(K::Int;
                 type::Type{<:AbstractFloat} = Float64,
                 zeroterm::Bool = false,
                 oddonly::Bool = true,
                 curvature::Real = 6,
                 c_min::Real = sqrt(eps(type)),
                 threaded::Bool = false)

    T = type
    κ = T(curvature)
    ϵ = T(c_min)

    K >= 1 ||
        throw(ArgumentError("PolyAct: `K` must be at least 1"))
    κ > zero(T) ||
        throw(ArgumentError("PolyAct: `curvature` must be positive"))
    (zero(T) < ϵ < one(T)) ||
        throw(ArgumentError("PolyAct: `c_min` must be in the interval (0, 1)"))

    Lk = softplus(κ)
    k0 = zeroterm ? 0 : 1
    α  = Vector{T}(undef, K + 1 - k0)

    for k in k0:K
        t = k == 0 ? T(0.01) / K :
            k == 1 ? one(T) / K :
            (oddonly && iseven(k)) ? ϵ : one(T) / K^2
        α[k - k0 + 1] = _polyact_isoftplus(t * Lk) / κ
    end

    return PolyAct(α, K, zeroterm, oddonly, κ, ϵ, threaded)
end

# ------------------------------------------------------------------
#  Return the learnable(s) actually applied by the layer
# ------------------------------------------------------------------
learnable(l::PolyAct) = (α =softexp.(l.α; ϵ = l.c_min, c = l.curvature),)

# ------------------------------------------------------------------
#  Return the in and out dimension as a tuple or string "agnostic"
#  if the layer is dimension-agnostic
# ------------------------------------------------------------------
dims(l::PolyAct) = "agnostic"

# ------------------------------------------------------------------
#  Return the number of parameters learnt by the layer
# ------------------------------------------------------------------
parameters(l::PolyAct) = length(l.α)

# ------------------------------------------------------------------
#  Forward pass
#  The corresponding backprop rule is implemented below via
#  ChainRulesCore.rrule
# ------------------------------------------------------------------
(l::PolyAct)(X::AbstractArray{T,3}) where {T<:AbstractFloat} =
    polyact_batch(X, l.α, l.K, l.zeroterm, l.curvature, l.c_min, l.threaded)

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::PolyAct{T}) where {T} =
    print(io,
          "Polynomial Activation {$T} layer with K=$(l.K) terms, ",
          "zeroterm=$(l.zeroterm), learnable α=$(learnable(l))")


# ------------------------------------------------------------------
#  Coefficients of the polynomial, coef[k+1] = aₖ/k! for the powers
#  k = 0,…,K (zero where the term is not included), and of its
#  derivative, dcoef[j] = j coef[j+1] for j = 1,…,K, i.e. the
#  coefficient of x^(j-1) in P′(x). αp are the applied coefficients
#  (after softexp).
# ------------------------------------------------------------------
function _polyact_coeffs(αp::AbstractVector{T}, K::Int, zeroterm::Bool) where {T<:AbstractFloat}

    off  = zeroterm ? 1 : 0
    coef = zeros(T, K + 1)
    zeroterm && (coef[1] = αp[1])

    f = one(T)
    for k in 1:K
        f /= T(k)
        coef[k + 1] = αp[k + off] * f
    end

    dcoef = Vector{T}(undef, K)
    for j in 1:K
        dcoef[j] = T(j) * coef[j + 1]
    end

    return coef, dcoef
end

# ------------------------------------------------------------------
#  Horner evaluation of P(x) = Σₖ coef[k+1] x^k
# ------------------------------------------------------------------
@inline function _polyact_horner(x, coef, K::Int)
    y = coef[K + 1]
    for j in K:-1:1
        y = muladd(y, x, coef[j])
    end
    return y
end

# ------------------------------------------------------------------
#  Forward of the k-th matrix of the batch, written in place in the
#  slice k of Y. Different k touch disjoint memory, so it is safe to
#  call it from several threads.
# ------------------------------------------------------------------
function _polyact_forward_sample!(Y, X, coef, K::Int, k::Int)

    Xk = @view X[:,:,k]
    Yk = @view Y[:,:,k]

    @inbounds for idx in eachindex(Xk, Yk)
        Yk[idx] = _polyact_horner(Xk[idx], coef, K)
    end

    return nothing
end

# ------------------------------------------------------------------
#  Batched forward pass - allocates the batch output once. If
#  threaded is true the loop over the batch is multithreaded.
# ------------------------------------------------------------------
function _polyact_forward_batch(X::AbstractArray{T,3}, coef::AbstractVector{T},
                                K::Int, threaded::Bool) where {T<:AbstractFloat}

    Y = similar(X)

    if threaded
        Threads.@threads for k in axes(X, 3)
            _polyact_forward_sample!(Y, X, coef, K, k)
        end
    else
        for k in axes(X, 3)
            _polyact_forward_sample!(Y, X, coef, K, k)
        end
    end

    return Y
end

# ------------------------------------------------------------------
#  Pullback of the k-th matrix of the batch, in one pass over X and Ȳ.
#  It writes X̄ = Ȳ ⊙ P′(X) in the slice k and ADDS to S the sums
#     S[j+1] += Σᵢⱼ Ȳᵢⱼ Xᵢⱼʲ,   j = 0,…,K
#  (S is a vector of K+1 elements, private to the thread). Different
#  k touch disjoint memory, so it is safe to call it from several
#  threads, provided that each thread has its own S.
# ------------------------------------------------------------------
function _polyact_pullback_sample!(X̄, S, X, Ȳ, dcoef, K::Int, k::Int)

    Xk  = @view X[:,:,k]
    Ȳk  = @view Ȳ[:,:,k]
    X̄k  = @view X̄[:,:,k]

    @inbounds for idx in eachindex(Xk, Ȳk, X̄k)
        x = Xk[idx]
        y = Ȳk[idx]

        # P′(x) by Horner
        d = dcoef[K]
        for j in (K - 1):-1:1
            d = muladd(d, x, dcoef[j])
        end
        X̄k[idx] = y * d

        # power sums
        t = y
        S[1] += t
        for j in 1:K
            t *= x
            S[j + 1] += t
        end
    end

    return nothing
end

# ------------------------------------------------------------------
#  Public batched forward function, with custom ChainRules adjoint
# ------------------------------------------------------------------
function polyact_batch(X::AbstractArray{T,3}, α::AbstractVector{T}, K::Int, zeroterm::Bool,
                       curvature::T, c_min::T, threaded::Bool) where {T<:AbstractFloat}

    αp = softexp.(α; ϵ = c_min, c = curvature)
    coef, _ = _polyact_coeffs(αp, K, zeroterm)
    return _polyact_forward_batch(X, coef, K, threaded)
end

function ChainRulesCore.rrule(::typeof(polyact_batch),
                              X::AbstractArray{T,3},
                              α::AbstractVector{T},
                              K::Int,
                              zeroterm::Bool,
                              curvature::T,
                              c_min::T,
                              threaded::Bool) where {T<:AbstractFloat}

    αp = softexp.(α; ϵ = c_min, c = curvature)
    coef, dcoef = _polyact_coeffs(αp, K, zeroterm)
    Y = _polyact_forward_batch(X, coef, K, threaded)
    B = size(X, 3)

    function polyact_batch_pullback(ΔY)
        Ȳ = ChainRulesCore.unthunk(ΔY)
        X̄ = similar(X)

        if threaded
            # one accumulator per matrix to avoid data races, then reduce
            Sparts = zeros(T, K + 1, B)
            Threads.@threads for k in 1:B
                _polyact_pullback_sample!(X̄, view(Sparts, :, k), X, Ȳ, dcoef, K, k)
            end
            S = vec(sum(Sparts; dims = 2))
        else
            S = zeros(T, K + 1)
            for k in 1:B
                _polyact_pullback_sample!(X̄, S, X, Ȳ, dcoef, K, k)
            end
        end

        # --- gradient wrt the coefficients: āₖ = Sₖ/k!
        off = zeroterm ? 1 : 0
        ᾱ   = similar(α)
        zeroterm && (ᾱ[1] = S[1])
        f = one(T)
        for k in 1:K
            f /= T(k)
            ᾱ[k + off] = f * S[k + 1]
        end

        # --- through aₖ = softexp(αₖ)
        ᾱ .*= softexp′.(α; ϵ = c_min, c = curvature)

        return NoTangent(), X̄, ᾱ, NoTangent(), NoTangent(), NoTangent(), NoTangent(), NoTangent()
    end

    return Y, polyact_batch_pullback
end