# ==============================================================
#   Cholesky-based Learnable Sinh-Arcsinh SPD Non-Linear Activation
#
#   Y = M Mᵀ, where L Lᵀ = X + eI is the Cholesky factorization of
#   the shifted SPD input X, and M is the lower triangular matrix
#   obtained by warping L:
#      M_ij = s_b(L_ij)                    for i > j
#      M_ii = exp(μ + s_a(log L_ii − μ))   
#   with s_c(x) = c sinh(asinh(x)/c), c ≥ 1.
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - October 2026
# ==============================================================


# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct ChoAct{T<:AbstractFloat} <: DomainAgnosticLayer
    a_raw    :: Vector{T}   # one-element learnable, a = 1 + softplus(a_raw), diagonal function g
    b_raw    :: Vector{T}   # one-element learnable, b = 1 + softplus(b_raw), off-diagonal function f
    e_raw    :: Vector{T}   # one-element learnable, e = e_min + softplus(e_raw), shift of the input
    μ        :: Vector{T}   # one-element learnable, centre (fixed point) of the diagonal map in the log domain
    e_min    :: T           # lower bound for e (not trainable)
    threaded :: Bool        # multithread over the batch dimension
end


# ------------------------------------------------------------------
#  Constructor
# ------------------------------------------------------------------
"""
```julia
ChoAct(; type::Type{<:AbstractFloat} = Float64,
          init_a::Real = 1.05,
          init_b::Real = 1.05,
          init_μ::Real = 0,
          init_e::Real = sqrt(eps(type)),
          e_min::Real = eps(type),
          threaded::Bool = false)
```

Cholesky-based learnable sinh-arcsinh non-linear activation for SPD matrices. 

Instead of rectifying the eigenvalues through an eigendecomposition and a fixed hard threshold, as the [`ReEig`](@ref) layer does,
this layer maps each SPD matrix of the batch to the SPD matrix whose Cholesky factor is a smooth,
learnable, compressive warp of the Cholesky factor of the (shifted) input. 

The layer is dimension-preserving and [domain-agnostic](@ref "SPD Layers") ─ see also [`DA_ChoAct`](@ref).


**Forward**

For each matrix ``X_b`` of the batch:

``A = X_b + eI``

``LL^T = A``

``M_{ij} = s_b(L_{ij})`` for ``i>j``, ``\\quad M_{ii} = \\exp\\big(\\mu + s_a(\\log L_{ii} - \\mu)\\big)``, ``\\quad M_{ij}=0`` for ``i<j``

``Y_b = MM^T``

where ``L`` is the lower triangular Cholesky factor of ``A`` (``L_{ii}>0``), ``Y_b`` is symmetrized after the
product to remove rounding asymmetry, and

``s_c(x) = c\\,\\sinh\\big(\\textrm{asinh}(x)/c\\big),\\qquad c\\geq 1.``

The shift ``e>0`` is learnable, is shared by all matrices of the batch and is absolute (not relative to ``\\textrm{tr}(X_b)``).

**Arguments**

None. 

**Optional Keyword Arguments**
- `type`: the floating-point number type of the layer parameters and of the input. Default = Float64.
- `init_a`: initial value of ``a``, which must be greater than 1. Default = 1.05.
- `init_b`: initial value of ``b``, which must be greater than 1. Default = 1.05.
- `init_μ`: initial value of ``\\mu``. Default = 0.
- `init_e`: initial value of ``e``, which must be greater than `e_min`. Default = ``\\sqrt{\\textrm{eps}(\\textrm{type})}``.
- `e_min`: lower bound for ``e`` (not trainable), always converted to `type`. Default = ``\\textrm{eps}(\\textrm{type})``.
- `threaded`: if `true`, run some operations in multi-threading mode. Default = false.

!!! details "Constructed Structure"
    
    ```julia
    struct ChoAct{T<:AbstractFloat} <: DomainAgnosticLayer
        a_raw    :: Vector{T}   # one-element learnable, a = 1 + softplus(a_raw), diagonal function g
        b_raw    :: Vector{T}   # one-element learnable, b = 1 + softplus(b_raw), off-diagonal function f
        e_raw    :: Vector{T}   # one-element learnable, e = e_min + softplus(e_raw), shift of the input
        μ        :: Vector{T}   # one-element learnable, centre (fixed point) of the diagonal map in the log domain
        e_min    :: T           # lower bound for e (not trainable)
        threaded :: Bool        # multithread over the batch dimension
    end
    ```

!!! details "Parametrization"

    ``a``, ``b``, ``e`` and ``\\mu`` are learnable, each held in a vector of one element. ``a`` and ``b`` parametrize the diagonal function ``s_a`` and the
    off-diagonal function ``s_b`` respectively, ``e`` is the shift of the input and ``\\mu`` is the centre of
    the diagonal map in the log domain:

    ``a = 1 + \\textrm{softplus}(a_{raw}),\\qquad b = 1 + \\textrm{softplus}(b_{raw}),\\qquad e = e_{min} + \\textrm{softplus}(e_{raw}),``

    ``\\mu`` unconstrained, with ``\\textrm{softplus}(x) = \\log(1+e^x)``. With the default `init_a` and `init_b`, the map is
    close to the identity (exactly ``a=b=1`` is unreachable with softplus).

**Comments**

- ``Y_b`` is SPD for any admissible tuple ``(a,b,e,\\mu)`` if ``X_b`` is SPD: ``M`` is triangular with strictly positive diagonal, hence invertible,
  hence ``MM^T\\succ 0``. No eigendecomposition and no eigenvalue clipping are involved.
- ``s_c`` is odd, strictly increasing, 1-Lipschitz and ``|s_c(x)|\\leq|x|``. ``s_1`` is the identity and ``s_c\\to\\textrm{asinh}`` as
  ``c\\to\\infty``. As ``c\\geq 1`` the map is purely compressive, so there is no overflow (that is why ``a,b\\geq 1``).
- The diagonal acts multiplicatively, ``d\\mapsto\\exp\\big(\\mu+s_a(\\log d-\\mu)\\big)``, so positivity is automatic and ``d=e^{\\mu}``
  is its fixed point. Pivots above (below) the fixed point are pulled down (lifted).
- With ``a=b=1``: ``Y_b = X_b + eI``.
- Up to the shift ``e``, the map is a diffeomorphism of the SPD manifold (a pointwise bijection conjugated by the
  Cholesky chart), hence it never collapses information (`ReEig` does).
- Floor on the output. Each pivot satisfies ``L_{ii}^2\\geq\\lambda_{min}(A)\\geq e`` and the diagonal map only moves ``\\log L_{ii}``
  towards ``\\mu``, therefore ``M_{ii}\\geq\\min(\\sqrt{e},e^{\\mu})`` and ``\\det(Y_b)\\geq\\min(e,e^{2\\mu})^n`` (volume floor). However
  ``\\lambda_{min}(Y_b)\\geq e`` holds only if ``a=b=1``, because the off-diagonal and diagonal parts are warped differently and the
  conditioning of ``Y_b`` can change. If a `LogEig` layer follows, keep ``e`` (`e_min`) not too small.
- The Cholesky factor depends on the order of the variables, so the layer is not invariant to orthogonal congruence.
- Cost is ``O(n^3)`` per matrix (one Cholesky factorization, two triangular solves and two matrix products), without
  eigengap-dependent terms in the backward pass. The pullback caches ``L`` and ``M`` for each matrix of the batch.
- If `threaded` is `true`, the loop over the matrices of the batch is multithreaded in both the forward pass and the
  pullback. The result does not depend on it.

!!! details "Backpropagation"

    In this section ``X`` and ``Y`` denote single matrices. Let ``u=\\textrm{asinh}(x)`` and

    ``s_c'(x) = \\dfrac{\\cosh(u/c)}{\\sqrt{1+x^2}},\\qquad \\dfrac{\\partial s_c}{\\partial c}(x) = \\sinh(u/c) - \\dfrac{u}{c}\\cosh(u/c).``

    Let ``\\bar{Y}`` be the gradient with respect to the output ``Y``. For each matrix of the batch:

    1. Through ``Y=\\textrm{sym}(MM^T)``:

    ``\\bar{M} = (\\bar{Y}+\\bar{Y}^T)\\,M``

    (only the lower triangle of ``\\bar{M}`` is used, since the upper triangle of ``M`` is constant).

    2. Off-diagonal elements (``i>j``):

    ``\\bar{L}_{ij} = \\bar{M}_{ij}\\,s_b'(L_{ij}),\\qquad \\bar{b}_{(1)} = \\sum_{i>j}\\bar{M}_{ij}\\,\\dfrac{\\partial s_b}{\\partial b}(L_{ij})``

    3. Diagonal elements, with ``v_i=\\log L_{ii}-\\mu`` and ``g_i=\\bar{M}_{ii}M_{ii}``:

    ``\\bar{L}_{ii} = \\dfrac{g_i\\,s_a'(v_i)}{L_{ii}},\\qquad \\bar{a}_{(1)} = \\sum_i g_i\\,\\dfrac{\\partial s_a}{\\partial a}(v_i),\\qquad \\bar{\\mu}_{(1)} = \\sum_i g_i\\,\\big(1-s_a'(v_i)\\big)``

    4. Through the Cholesky factorization ``A=LL^T`` (Murray, 2016), with ``\\Phi`` the lower triangle with the diagonal halved:

    ``P = \\Phi(L^T\\bar{L}),\\qquad S = L^{-T}PL^{-1},\\qquad \\bar{A} = \\tfrac{1}{2}(S+S^T)``

    (two triangular solves, no explicit inverse is formed).

    5. Through ``A=X+eI``:

    ``\\bar{X} = \\bar{A},\\qquad \\bar{e}_{(1)} = \\textrm{tr}(\\bar{A})``

    6. ``a``, ``b``, ``e`` and ``\\mu`` are shared by all matrices of the batch, hence the contributions are summed across the batch,
    e.g. ``\\bar{a}=\\sum_{\\textrm{batch}}\\bar{a}_{(1)}``. Finally, through the softplus parametrizations (``\\sigma`` is the sigmoid):

    ``\\bar{a}_{raw} = \\bar{a}\\,\\sigma(a_{raw}),\\quad \\bar{b}_{raw} = \\bar{b}\\,\\sigma(b_{raw}),\\quad \\bar{e}_{raw} = \\bar{e}\\,\\sigma(e_{raw}),``

    while ``\\bar{\\mu}`` is already the gradient with respect to ``\\mu``. The field `e_min` and `threaded` are not differentiable.

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")    
"""
function ChoAct(; type::Type{<:AbstractFloat} = Float64,
                   init_a::Real = 1.05,
                   init_b::Real = 1.05,
                   init_μ::Real = 0,
                   init_e::Real = sqrt(eps(type)),
                   e_min::Real = eps(type),
                   threaded::Bool = false)

    (init_a > 1 && init_b > 1) ||
        throw(ArgumentError("ChoAct: `init_a` and `init_b` must be greater than 1"))
    e_min >= 0 ||
        throw(ArgumentError("ChoAct: `e_min` must be non-negative"))
    init_e > e_min ||
        throw(ArgumentError("ChoAct: `init_e` must be greater than `e_min`"))

    T = type

    return ChoAct([_isoftplus(T(init_a) - one(T))],
                   [_isoftplus(T(init_b) - one(T))],
                   [_isoftplus(T(init_e) - T(e_min))],
                   [T(init_μ)],
                   T(e_min),
                   threaded)
end

# ------------------------------------------------------------------
#  Map the raw parameters to the values actually applied by the layer
#  (`softplus` is exported by ChainRulesSPD.jl)
# ------------------------------------------------------------------
_choact_params(a_raw::AbstractVector{T}, b_raw::AbstractVector{T}, e_raw::AbstractVector{T},
                e_min::T) where {T<:AbstractFloat} =
    (one(T) + softplus(a_raw[1]), one(T) + softplus(b_raw[1]), e_min + softplus(e_raw[1]))

# ------------------------------------------------------------------
#  Return the learnable(s) actually applied by the layer
# ------------------------------------------------------------------
function learnable(l::ChoAct)
    a, b, e = _choact_params(l.a_raw, l.b_raw, l.e_raw, l.e_min)
    return (a = a, b = b, e = e, μ = l.μ[1])
end

# ------------------------------------------------------------------
#  Return the in and out dimension as a tuple or string "agnostic"
#  if the layer is dimension-agnostic
# ------------------------------------------------------------------
dims(l::ChoAct) = "agnostic"

# ------------------------------------------------------------------
#   Return the number of parameters learnt by the layer
# ------------------------------------------------------------------
parameters(l::ChoAct) = 4

# ------------------------------------------------------------------
#  Forward pass
#  The corresponding backprop rule is implemented below via
#  ChainRulesCore.rrule
# ------------------------------------------------------------------
(l::ChoAct)(X::AbstractArray{T,3}) where {T<:AbstractFloat} =
    choact_batch(X, l.a_raw, l.b_raw, l.e_raw, l.μ, l.e_min, l.threaded)

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::ChoAct) =
    print(io, "ChoAct layer (a=$(round(learnable(l).a, digits=3)), ",
              "b=$(round(learnable(l).b, digits=3)), ",
              "e=$(round(learnable(l).e, sigdigits=3)), ",
              "μ=$(round(learnable(l).μ, digits=3)))")


# ------------------------------------------------------------------
#  The function s_c(x) = c sinh(asinh(x)/c), c ≥ 1, applied to the
#  off-diagonal elements of L (c = b) and to the centred log-pivots
#  (c = a). It is the identity for c = 1 and it tends to asinh for
#  c → ∞. Since |s_c(x)| ≤ |x| it cannot overflow.
# ------------------------------------------------------------------
_sasinh(x::T, c::T) where {T<:AbstractFloat} = c * sinh(asinh(x) / c)

# ------------------------------------------------------------------
#  Derivatives of s_c(x) with respect to x and with respect to c,
#  returned as a tuple (∂s_c/∂x, ∂s_c/∂c). Both share the same
#  hyperbolic functions, which are evaluated once.
#     ∂s_c/∂x = cosh(u/c) / √(1+x²)
#     ∂s_c/∂c = sinh(u/c) − (u/c) cosh(u/c)         with u = asinh(x)
# ------------------------------------------------------------------
function _sasinh_grads(x::T, c::T) where {T<:AbstractFloat}

    u  = asinh(x) / c
    ch = cosh(u)

    return ch / hypot(one(T), x), sinh(u) - u * ch
end

# ------------------------------------------------------------------
#  Single-matrix forward kernel, used as the per-sample building
#  block inside the batched forward pass. a, b, e are the applied
#  values (after softplus). Returns the Cholesky factor L and the
#  transformed factor M alongside Y, since both are needed by the
#  adjoint. The input is never modified.
# ------------------------------------------------------------------
function _choact_kernel(Xb::AbstractMatrix{T}, a::T, b::T, e::T, μ::T) where {T<:AbstractFloat}

    n = size(Xb, 1)

    # --- A = X + eI (new array), then A = L Lᵀ
    A = Xb + e * I
    L = Matrix(cholesky(Symmetric(A, :L)).L)

    # --- M: s_b on the off-diagonal, exp(μ + s_a(log(•) − μ)) on the diagonal
    M = zeros(T, n, n)
    @inbounds for j in 1:n
        for i in (j + 1):n
            M[i, j] = _sasinh(L[i, j], b)
        end
        M[j, j] = exp(μ + _sasinh(log(L[j, j]) - μ, a))
    end

    # --- Y = M Mᵀ, symmetrized
    Y = M * M'
    Y = (Y + Y') / 2

    return L, M, Y
end

# ------------------------------------------------------------------
#  Forward of the k-th matrix of the batch, written in place in the
#  slices k of Ls, Ms, Y. Different k touch disjoint memory, so it
#  is safe to call it from several threads.
# ------------------------------------------------------------------
function _choact_forward_sample!(Y, Ls, Ms, X, k::Int, a, b, e, μ)

    Lk, Mk, Yk = _choact_kernel(@view(X[:,:,k]), a, b, e, μ)

    @views Ls[:,:,k] .= Lk
    @views Ms[:,:,k] .= Mk
    @views Y[:,:,k]  .= Yk

    return nothing
end

# ------------------------------------------------------------------
#  Batched forward pass - allocates the batch outputs once, stores
#  the per-sample factors (L, M) needed by the adjoint. If threaded
#  is true the loop over the batch is multithreaded.
# ------------------------------------------------------------------
function _choact_forward_batch(X::AbstractArray{T,3}, a::T, b::T, e::T,
                                μ::T, threaded::Bool) where {T<:AbstractFloat}

    Y  = similar(X)
    Ls = similar(X)
    Ms = similar(X)

    if threaded
        Threads.@threads for k in axes(X, 3)
            _choact_forward_sample!(Y, Ls, Ms, X, k, a, b, e, μ)
        end
    else
        for k in axes(X, 3)
            _choact_forward_sample!(Y, Ls, Ms, X, k, a, b, e, μ)
        end
    end

    return Ls, Ms, Y
end

# ------------------------------------------------------------------
#  Per-sample adjoint. Chain rule through:
#    Y = sym(M Mᵀ) -> M = (s_b(L_ij), exp(μ + s_a(log L_ii − μ)))
#                  -> L = chol(X + eI)
#  assembled analytically, with the Cholesky adjoint of Murray (2016)
#  (two triangular solves, no explicit inverse is formed).
#  ā, b̄, μ̄, ē are the contributions of this sample to the gradients
#  of the shared parameters a, b, μ, e. They are summed across the
#  batch by the caller. They are the gradients with respect to the
#  APPLIED values; the chain through the softplus parametrizations
#  is done by the caller.
# ------------------------------------------------------------------
function _choact_pullback(L::AbstractMatrix{T}, M::AbstractMatrix{T}, a::T, b::T, μ::T,
                           Ȳ::AbstractMatrix{T}) where {T<:AbstractFloat}

    n = size(L, 1)

    # --- through Y = sym(M Mᵀ): only the lower triangle of M̄ is used
    M̄ = (Ȳ + Ȳ') * M

    # --- through M = (s_b(L_ij), exp(μ + s_a(log L_ii − μ)))
    L̄ = zeros(T, n, n)
    ā = zero(T)
    b̄ = zero(T)
    μ̄ = zero(T)

    @inbounds for j in 1:n

        for i in (j + 1):n
            dx, dc = _sasinh_grads(L[i, j], b)
            L̄[i, j] = M̄[i, j] * dx
            b̄ += M̄[i, j] * dc
        end

        v      = log(L[j, j]) - μ
        dx, dc = _sasinh_grads(v, a)
        g      = M̄[j, j] * M[j, j]

        L̄[j, j] = g * dx / L[j, j]
        ā += g * dc
        μ̄ += g * (one(T) - dx)
    end

    # --- through A = L Lᵀ: Ā = sym(L⁻ᵀ Φ(Lᵀ L̄) L⁻¹), Φ = lower triangle
    #     with the diagonal halved
    P = L' * L̄
    @inbounds for j in 1:n
        for i in 1:(j - 1)
            P[i, j] = zero(T)
        end
        P[j, j] /= 2
    end

    Z = LowerTriangular(L)' \ P         # L⁻ᵀ P
    S = Z / LowerTriangular(L)          # L⁻ᵀ P L⁻¹
    Ā = (S + S') / 2                    # symmetrize the cotangent

    # --- through A = X + eI: X̄ = Ā, ē = tr(Ā)
    ē = tr(Ā)

    return Ā, ā, b̄, μ̄, ē
end

# ------------------------------------------------------------------
#  Pullback of the k-th matrix of the batch. It writes X̄ in the
#  slice k and the scalar contributions in the position k of the
#  vectors āv, b̄v, μ̄v, ēv. Different k touch disjoint memory, so
#  it is safe to call it from several threads.
# ------------------------------------------------------------------
function _choact_pullback_sample!(X̄, āv, b̄v, μ̄v, ēv, Ls, Ms, Ȳ, k::Int, a, b, μ)

    X̄k, āk, b̄k, μ̄k, ēk = _choact_pullback(@view(Ls[:,:,k]), @view(Ms[:,:,k]),
                                              a, b, μ, @view(Ȳ[:,:,k]))
    @views X̄[:,:,k] .= X̄k
    āv[k] = āk
    b̄v[k] = b̄k
    μ̄v[k] = μ̄k
    ēv[k] = ēk

    return nothing
end

# ------------------------------------------------------------------
#  Public batched forward function, with custom ChainRules adjoint
# ------------------------------------------------------------------
function choact_batch(X::AbstractArray{T,3}, a_raw::AbstractVector{T}, b_raw::AbstractVector{T},
                       e_raw::AbstractVector{T}, μ::AbstractVector{T}, e_min::T,
                       threaded::Bool) where {T<:AbstractFloat}

    a, b, e = _choact_params(a_raw, b_raw, e_raw, e_min)
    _, _, Y = _choact_forward_batch(X, a, b, e, μ[1], threaded)
    return Y
end

function ChainRulesCore.rrule(::typeof(choact_batch), X::AbstractArray{T,3}, a_raw::AbstractVector{T},
                              b_raw::AbstractVector{T}, e_raw::AbstractVector{T},
                              μ::AbstractVector{T}, e_min::T,
                              threaded::Bool) where {T<:AbstractFloat}

    a, b, e = _choact_params(a_raw, b_raw, e_raw, e_min)
    μ1 = μ[1]
    Ls, Ms, Y = _choact_forward_batch(X, a, b, e, μ1, threaded)
    B = size(X, 3)

    function choact_batch_pullback(ΔY)
        Ȳ = ChainRulesCore.unthunk(ΔY)
        X̄ = similar(X)

        # per-sample contributions to the gradients of the shared parameters
        āv = zeros(T, B)
        b̄v = zeros(T, B)
        μ̄v = zeros(T, B)
        ēv = zeros(T, B)

        if threaded
            Threads.@threads for k in 1:B
                _choact_pullback_sample!(X̄, āv, b̄v, μ̄v, ēv, Ls, Ms, Ȳ, k, a, b, μ1)
            end
        else
            for k in 1:B
                _choact_pullback_sample!(X̄, āv, b̄v, μ̄v, ēv, Ls, Ms, Ȳ, k, a, b, μ1)
            end
        end

        # --- sum across the batch (shared parameters)
        ā = sum(āv)
        b̄ = sum(b̄v)
        μ̄ = sum(μ̄v)
        ē = sum(ēv)

        # --- through the softplus parametrizations (d softplus / dx = σ)
        ā_raw = ā * softplus′(a_raw[1])
        b̄_raw = b̄ * softplus′(b_raw[1])
        ē_raw = ē * softplus′(e_raw[1])

        return (ChainRulesCore.NoTangent(), X̄, [ā_raw], [b̄_raw], [ē_raw], [μ̄],
                ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent())
    end

    return Y, choact_batch_pullback
end