# ==============================================================
#   Shrinkage and Hyperbolic Squashing (Ledoit-Wolf-style
#   learnable shrinkage fused with a learnable tanh):
#
#   R = (1-α) X + α T(X),   α = σ(w U(X) + b),
#   U(X) = n tr(X²)/tr(X)² − 1,
#   Y = (1/a) tanh∘(a R),
#
#   where X ∈ ℝⁿˣⁿ is the input SPD matrix, T(X) is either
#   (tr(X)/n) I or diag(X), tanh∘ is applied element-wise and
#   a > 0 is a learnable slope shared by all entries.
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - July 2026
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct Stanh{T<:AbstractFloat} <: DomainAgnosticLayer
    w           :: Vector{T}   # one-element learnable slope on the anisotropy statistic U(X)
    b           :: Vector{T}   # one-element learnable bias (logit of the base shrinkage intensity)
    raw_a       :: Vector{T}   # one-element learnable, a = a_min + softplus(raw_a), slope of the tanh
    a_min       :: T           # lower bound for a (not trainable)
    diag_target :: Bool        # true: shrink towards diag(X); false: towards (tr(X)/n)I
    threaded    :: Bool        # multithread over the batch dimension
end

# ------------------------------------------------------------------
#  Constructor
#  b is the logit of init_α, so that at U=0 (isotropic input) the
#  shrinkage intensity is init_α. raw_a is the softplus pre-image of
#  init_a − a_min, so that a starts at init_a and stays above a_min
#  during training. w, b and raw_a are held in vectors of one element,
#  so that they can be learnt
# ------------------------------------------------------------------
"""
```julia
Stanh(; type::Type{<:AbstractFloat} = Float64,
        diag_target::Bool = false,
        init_α::Real = 0.01,
        init_a::Real = 0.1,
        a_min::Real = 1e-3,
        threaded::Bool = false)
```

Fused Ledoit-Wolf-style learnable shrinkage and learnable hyperbolic squashing for SPD matrices. It can replace a [`ReEig`](@ref) layer followed by a
[`LogEig`](@ref) layer with a single layer that needs no eigendecomposition. 

First, each matrix of the batch is shrunk towards a well-conditioned
target with a learnable, input-dependent intensity ``\\alpha(X_b)\\in(0,1)`` computed from traces only (as in the [`LedWol`](@ref) layer). Then
the shrunk matrix is passed element-wise through a single learnable hyperbolic gate, shared by every entry. 

The layer is dimension-preserving and [domain-invariant](@ref "SPD Layers") ─ see also [`DA_Stanh`](@ref).

!!! warning
    This layer is not SPDness-preserving, thus it should be the last before calling [`FlattenSPD`](@ref),
    or should be followed only by layers not requiring an SPD input.

**Forward**

For each matrix ``X_b`` of the batch:

``u(X_b) = \\dfrac{n\\,\\textrm{tr}(X_b^2)}{\\textrm{tr}(X_b)^2} - 1,\\qquad \\alpha(X_b) = \\sigma\\big(w\\,u(X_b)+b\\big),``

``R_b = (1-\\alpha)\\,X_b + \\alpha\\,T(X_b),``

``Y_b = \\dfrac{1}{a}\\tanh\\circ(aR_b)``

where ``X_b`` is a ``n \\times n`` SPD matrix of the input batch, ``Y_b`` is the corresponding output,
``\\sigma(x)=1/(1+e^{-x})`` is the sigmoid,
``\\tanh\\circ`` denotes the element-wise (Hadamard) application, ``a>0`` is the slope of the hyperbolic gate, ``u(X_b)`` is an
eigendecomposition-free anisotropy statistic (``u=0`` if and only if ``X_b=cI``, and it grows as ``X_b`` becomes more ill-conditioned) and
``T(X_b)`` is the shrinkage target:

- ``T(X_b)=\\dfrac{\\textrm{tr}(X_b)}{n}I`` if `diag_target` is `false`: it shrinks the whole matrix towards isotropy;
- ``T(X_b)=\\textrm{diag}(X_b)`` if `diag_target` is `true`: it shrinks the correlations only and leaves the variance of each channel intact.

Since ``\\textrm{tr}(X_b^2)=\\|X\\|^2`` for symmetric ``X_b``, the statistic ``u`` is computed from the trace and the squared Frobenius norm.
The operation is applied to each matrix of the batch.

**Arguments**

None. 

**Optional Keyword Arguments**
- `type`: the floating-point number type of the layer parameters and of the input. The input must have the same element type. Default = Float64.
- `diag_target`: if `true`, the shrinkage target is ``\\textrm{diag}(X_b)``; if `false`, it is ``(\\textrm{tr}(X_b)/n)I``. Default = false.
- `init_α`: initial shrinkage intensity at ``u=0``, which must be in the interval ``(0,1)``. It is always converted to `type`. Default = 0.01.
- `init_a`: initial value of the slope ``a`` of the hyperbolic gate, which must be greater than `a_min`. It is always converted to `type`. Default = 0.1.
- `a_min`: lower bound for ``a``, approached but never reached. It must be positive and it is always converted to `type`. Default = 1e-3.
- `threaded`: if `true`, run some operations in multi-threading mode. Default = false.

**Structure**

!!! details "Constructed Structure"

    ```julia
    struct Stanh{T<:AbstractFloat} <: DomainAgnosticLayer
        w           :: Vector{T}   # one-element learnable slope on the anisotropy statistic u(X)
        b           :: Vector{T}   # one-element learnable bias (logit of the base shrinkage intensity)
        raw_a       :: Vector{T}   # one-element learnable, a = a_min + softplus(raw_a), slope of the tanh
        a_min       :: T           # lower bound for a (not trainable)
        diag_target :: Bool        # true: shrink towards diag(X); false: towards (tr(X)/n)I
        threaded    :: Bool        # multithread over the batch dimension
    end
    ```

!!! details "Parametrization"

    ``w``, ``b`` and ``a_{raw}`` are learnable, each held in a vector of one element. ``w`` and ``b`` define the shrinkage
    gate ``\\alpha(X_b)=\\sigma(wu(X_b)+b)``, where ``w`` is the slope on the anisotropy statistic and ``b`` is the bias. The slope of the hyperbolic gate is
    constrained to be greater than ``a_{min}`` via

    ``a = a_{min} + \\textrm{softplus}(a_{raw}),\\qquad \\textrm{softplus}(x)=\\log(1+e^x).``

    The parameters are initialized as

    ``w = 0,\\qquad b = \\log\\dfrac{\\alpha_0}{1-\\alpha_0},\\qquad a_{raw} = \\log\\big(e^{a_0-a_{min}}-1\\big),``

    where ``\\alpha_0`` is `init_α` and ``a_0`` is `init_a`. Therefore, at initialization ``\\alpha=\\alpha_0`` for every input (``w=0``, i.e.,
    input-independent) and ``a=a_0``: the layer starts as a mild, fixed, always-on shrinkage followed by a gentle squashing, letting training discover
    whether, and how strongly, the shrinkage should react to the conditioning of ``X_b``.

**Comments**

- ``R_b`` is SPD for any admissible pair ``(w,b)``, as in layer [`LedWol`](@ref): it is a convex combination of ``X_b`` and of the target, which is SPD. The trace is preserved,
  ``\\textrm{tr}(R_b)=\\textrm{tr}(X_b)``, and ``0\\leq u(X_b)<n-1``.
- ``Y_b`` is symmetric with a strictly positive diagonal, since ``R_{b, ii}>0`` and ``\\tanh`` is odd and increasing. The off-diagonal entries keep their sign.
  All entries are damped, ``|Y_{b, ij}|\\leq|R_{b, ij}|``, and bounded, ``|Y_{b, ij}|<1/a``, so the layer cannot overflow.
- ``Y_b`` is in general not positive definite (like the output of the [`LogEig`](@ref)), because an element-wise ``\\tanh`` does not preserve positive definiteness.
  For example, with ``a=1`` the SPD matrix ``\\begin{pmatrix}1&9.9\\\\9.9&100\\end{pmatrix}`` is mapped to approximately
  ``\\begin{pmatrix}0.76&1\\\\1&1\\end{pmatrix}``, which has a negative determinant. The output is typically followed by the vectorization ─ see [`FlattenSPD`](@ref) of its upper
  triangle and a Euclidean head.
- For small ``a``, ``\\tfrac{1}{a}\\tanh(ar)\\approx r``, so the squashing is close to the identity for entries much smaller than ``1/a``. For large ``a``
  the entries saturate at ``\\pm 1/a``.
- The layer is not invariant to orthogonal congruence, since the hyperbolic gate acts element-wise (and so does the target ``\\textrm{diag}(X_b)``).
- Cost is ``O(n^2)`` per matrix (two traces and one element-wise pass), versus ``O(n^3)`` for the two eigendecompositions that the layer replaces,
  and there is no eigengap-dependent term in the backward pass.
- The pullback caches only the output ``Y_b`` and the scalars ``t``, ``f``, ``u`` and ``\\alpha`` of each matrix of the batch. Since ``Y_b=Q/a``, the array
  ``Q=\\tanh\\circ(aR_b)`` is recovered as ``Q=aY_b``, and ``R_b`` is recomputed from ``X_b`` and ``\\alpha``, so no other batch-sized array is stored.
- The cotangent ``\\bar{X_b}`` is symmetrized, i.e., projected onto the symmetric matrices, as ``X_b`` is SPD.
- If `threaded` is `true`, the loop over the matrices of the batch is multithreaded in both the forward pass and the pullback; this is worthwhile only
  for large batches. The result does not depend on it.

!!! details "Backpropagation"

    In this section ``X`` and ``Y`` denote single matrices. Let ``\\bar{Y}`` be the gradient with respect to the output ``Y``. For each matrix of the batch, let ``t=\\textrm{tr}(X)``, ``f=\\|X\\|^2`` (so that
    ``u=nf/t^2-1``), ``c=t/n`` and ``Q=\\tanh\\circ(aR)=aY``:

    1. Through the hyperbolic gate ``Y=Q/a``, using ``\\dfrac{d}{dx}\\tanh(x)=1-\\tanh^2(x)``:

    ``\\bar{R}=\\bar{Y}\\odot\\big(1-Q^{\\circ 2}\\big),\\qquad \\bar{a}_{(1)}=\\sum_{ij}\\bar{Y}_{ij}\\Big(\\dfrac{R_{ij}\\,(1-Q_{ij}^2)}{a}-\\dfrac{Q_{ij}}{a^2}\\Big)``

    where ``\\odot`` is the Hadamard product.

    2. Through the shrinkage ``R=(1-\\alpha)X+\\alpha T(X)``, gradient with respect to ``\\alpha`` and, if the target is ``(\\textrm{tr}(X)/n)I``,
    the extra dependence of the target on ``t``:

    ``\\bar{\\alpha} = -\\sum_{i\\neq j}\\bar{R}_{ij}X_{ij}`` and ``\\bar{t}_c = 0`` if the target is ``\\textrm{diag}(X)``,

    ``\\bar{\\alpha} = \\langle\\bar{R},\\,cI-X\\rangle`` and ``\\bar{t}_c = \\dfrac{\\alpha}{n}\\textrm{tr}(\\bar{R})`` if the target is ``(\\textrm{tr}(X)/n)I``.

    3. Through the gate ``\\alpha=\\sigma(wu+b)``, with ``\\bar{z}=\\bar{\\alpha}\\,\\alpha(1-\\alpha)``:

    ``\\bar{w}_{(1)} = \\bar{z}\\,u,\\qquad \\bar{b}_{(1)} = \\bar{z},\\qquad \\bar{u} = \\bar{z}\\,w``

    4. Through ``u=nf/t^2-1``:

    ``\\bar{t} = -\\dfrac{2nf}{t^3}\\,\\bar{u} + \\bar{t}_c,\\qquad \\bar{f} = \\dfrac{n}{t^2}\\,\\bar{u}``

    5. Assemble ``\\bar{X}``: the direct term (holding ``\\alpha``, ``t`` and ``f`` fixed) plus the indirect term through
    ``t=\\textrm{tr}(X)`` and ``f=\\|X\\|^2``, then symmetrize:

    ``\\bar{X} = \\tfrac{1}{2}\\big(G+G^T\\big),\\qquad G = D + 2\\bar{f}\\,X + \\bar{t}\\,I,``

    where ``D=(1-\\alpha)\\bar{R}+\\alpha\\,\\textrm{diag}(\\bar{R})`` if the target is ``\\textrm{diag}(X)``
    and ``D=(1-\\alpha)\\bar{R}`` if the target is ``(\\textrm{tr}(X)/n)I``.

    6. ``w``, ``b`` and ``a`` are shared by all matrices of the batch, hence the contributions are summed across the batch, e.g.
    ``\\bar{a}=\\sum_{\\textrm{batch}}\\bar{a}_{(1)}``. Finally, through ``a=a_{min}+\\textrm{softplus}(a_{raw})`` (``\\sigma`` is the sigmoid):

    ``\\bar{a}_{raw}=\\bar{a}\\,\\sigma(a_{raw})``

    while ``\\bar{w}`` and ``\\bar{b}`` are already the gradients with respect to ``w`` and ``b``. The fields `a_min`, `diag_target` and `threaded` are not differentiable.

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")    
"""
function Stanh(; type::Type{<:AbstractFloat} = Float64,
                 diag_target::Bool = false,
                 init_α::Real = 0.01,
                 init_a::Real = 0.1,
                 a_min::Real = 1e-3,
                 threaded::Bool = false)

    T  = type
    α0 = T(init_α)
    a0 = T(init_a)
    ϵ  = T(a_min)

    (zero(T) < α0 < one(T)) ||
        throw(ArgumentError("Stanh: `init_α` must be in the interval (0, 1)"))
    ϵ > zero(T) ||
        throw(ArgumentError("Stanh: `a_min` must be positive"))
    a0 > ϵ ||
        throw(ArgumentError("Stanh: `init_a` must be greater than `a_min`"))

    return Stanh([zero(T)],
                 [log(α0 / (one(T) - α0))],
                 [_isoftplus(a0 - ϵ)],
                 ϵ,
                 diag_target,
                 threaded)
end

# ------------------------------------------------------------------
#  Return the learnable(s) actually applied by the layer
# ------------------------------------------------------------------
learnable(l::Stanh) = (w = l.w[1], b = l.b[1], a = l.a_min + softplus(l.raw_a[1]))

# ------------------------------------------------------------------
#  Return the in and out dimension as a tuple or string "agnostic"
#  if the layer is dimension-agnostic
# ------------------------------------------------------------------
dims(l::Stanh) = "agnostic"

# ------------------------------------------------------------------
#  Return the number of parameters learnt by the layer
# ------------------------------------------------------------------
parameters(l::Stanh) = 3

# ------------------------------------------------------------------
#  Forward pass
#  The corresponding backprop rule is implemented below via
#  ChainRulesCore.rrule
# ------------------------------------------------------------------
(l::Stanh)(X::AbstractArray{T,3}) where {T<:AbstractFloat} =
    stanh_batch(X, l.w, l.b, l.raw_a, l.a_min, l.diag_target, l.threaded)

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::Stanh) =
    print(io, "Stanh layer (target=$(l.diag_target ? "diag(X)" : "scaled I"), ",
              "w=$(round(l.w[1], digits=3)), b=$(round(l.b[1], digits=3)), ",
              "α(u=0)=$(round(softplus′(l.b[1]), digits=3)), ",
              "a=$(round(learnable(l).a, digits=3)))")


# ------------------------------------------------------------------
#  Entry of the shrunk matrix R = (1-α)X + αT(X) for the entry x of
#  X, where ondiag tells whether the entry is on the diagonal,
#  β = 1-α and c = tr(X)/n. It is used by both the forward pass and
#  the pullback (which recomputes R instead of storing it), so that
#  the two always agree.
# ------------------------------------------------------------------
@inline _stanh_shrunk(x::T, ondiag::Bool, α::T, β::T, c::T,
                      diag_target::Bool) where {T<:AbstractFloat} =
    (ondiag && diag_target) ? x : β * x + (ondiag ? α * c : zero(T))

# ------------------------------------------------------------------
#  Forward of the k-th matrix of the batch, written in place in the
#  slice k of Y (the output). The scalars (t, f, U, α) are stored in
#  the position k of ts, fs, Us, αs (they are needed by the adjoint).
#  w, b, a are the applied scalar values. Nothing is allocated, and
#  different k touch disjoint memory, so it is safe to call it from
#  several threads.
# ------------------------------------------------------------------
function _stanh_forward_sample!(Y, ts, fs, Us, αs, X, k::Int,
                                w, b, a, diag_target::Bool)

    Xk = @view X[:,:,k]
    T  = eltype(Xk)
    n  = size(Xk, 1)

    t = tr(Xk)
    f = sum(abs2, Xk)                   # = ‖X‖² = tr(X²) for symmetric X
    U = n * f / (t * t) - one(T)        # cheap, EVD-free anisotropy statistic
    α = softplus′(w * U + b)              # may use NNlib.sigmoid_fast(x)
    β = one(T) - α
    c = t / n

    @inbounds for j in 1:n
        for i in 1:n
            r = _stanh_shrunk(Xk[i, j], i == j, α, β, c, diag_target)
            Y[i, j, k] = tanh(a * r) / a
        end
    end

    ts[k] = t
    fs[k] = f
    Us[k] = U
    αs[k] = α

    return nothing
end

# ------------------------------------------------------------------
#  Batched forward pass - allocates the batch output once, stores
#  the per-matrix scalars (t, f, U, α) needed by the adjoint. If
#  threaded is true the loop over the batch is multithreaded.
# ------------------------------------------------------------------
function _stanh_forward_batch(X::AbstractArray{T,3}, w::T, b::T, a::T,
                              diag_target::Bool, threaded::Bool) where {T<:AbstractFloat}

    B = size(X, 3)

    Y  = similar(X)
    ts = Vector{T}(undef, B)
    fs = Vector{T}(undef, B)
    Us = Vector{T}(undef, B)
    αs = Vector{T}(undef, B)

    if threaded
        Threads.@threads for k in 1:B
            _stanh_forward_sample!(Y, ts, fs, Us, αs, X, k, w, b, a, diag_target)
        end
    else
        for k in 1:B
            _stanh_forward_sample!(Y, ts, fs, Us, αs, X, k, w, b, a, diag_target)
        end
    end

    return ts, fs, Us, αs, Y
end

# ------------------------------------------------------------------
#  Pullback of the k-th matrix of the batch. Chain rule through:
#    Y = tanh(aR)/a  ->  R = (1-α)X + αT(X)  ->  α = σ(wU+b)
#    ->  U = n f/t² - 1
#  with t = tr(X), f = ‖X‖², assembled analytically (as in LedWol,
#  with the tanh stage prepended). Q = tanh(aR) is recovered as aY
#  and R is recomputed from X and α, so only Y is read. It writes X̄
#  in the slice k and the contributions to the gradients of the
#  shared parameters w, b, a in the position k of w̄v, b̄v, āv. They
#  are summed across the batch by the caller. Nothing is allocated:
#  the slice k of X̄ holds R̄ after the first pass and X̄ after the
#  second. Different k touch disjoint memory, so it is safe to call
#  it from several threads.
# ------------------------------------------------------------------
function _stanh_pullback_sample!(X̄, w̄v, b̄v, āv, X, Y, Ȳ, ts, fs, Us, αs,
                                 k::Int, w, a, diag_target::Bool)

    Xk  = @view X[:,:,k]
    X̄k  = @view X̄[:,:,k]
    T   = eltype(Xk)
    n   = size(Xk, 1)

    t = ts[k]
    f = fs[k]
    U = Us[k]
    α = αs[k]
    β = one(T) - α
    c = t / n
    a² = a * a

    ā  = zero(T)
    ᾱ  = zero(T)
    t̄c = zero(T)

    # --- first pass: through the tanh gate, and gradient w.r.t. α
    #     (for the target (tr(X)/n)I, also the direct dependence of the
    #     target on t through c = t/n)
    @inbounds for j in 1:n
        for i in 1:n
            r  = _stanh_shrunk(Xk[i, j], i == j, α, β, c, diag_target)
            q  = a * Y[i, j, k]                   # Q = tanh(aR) = aY
            s  = one(T) - q * q                   # sech²(aR)
            y  = Ȳ[i, j, k]
            r̄  = y * s
            X̄k[i, j] = r̄
            ā += y * (r * s / a - q / a²)

            if i == j
                if !diag_target
                    ᾱ  += r̄ * (c - Xk[i, j])
                    t̄c += r̄ * α / n
                end
            else
                ᾱ -= r̄ * Xk[i, j]
            end
        end
    end

    # --- chain rule through α = σ(wU + b)
    z̄ = ᾱ * α * β
    Ū = z̄ * w

    # --- chain rule through U = n f / t² - 1
    t̄ = Ū * (-2n * f / t^3) + t̄c
    f̄ = Ū * (n / t^2)

    # --- second pass: assemble X̄ = direct term (holding α, t, f fixed)
    #     plus the indirect term through (t, f) -> U -> α
    @inbounds for j in 1:n
        for i in 1:n
            r̄ = X̄k[i, j]
            d = (i == j && diag_target) ? r̄ : β * r̄
            X̄k[i, j] = d + 2f̄ * Xk[i, j] + (i == j ? t̄ : zero(T))
        end
    end

    # --- symmetrize the cotangent in place
    @inbounds for j in 1:n
        for i in 1:(j - 1)
            m = (X̄k[i, j] + X̄k[j, i]) / 2
            X̄k[i, j] = m
            X̄k[j, i] = m
        end
    end

    w̄v[k] = z̄ * U
    b̄v[k] = z̄
    āv[k] = ā

    return nothing
end

# ------------------------------------------------------------------
#  Public batched forward function, with custom ChainRules adjoint
# ------------------------------------------------------------------
function stanh_batch(X::AbstractArray{T,3}, w::AbstractVector{T}, b::AbstractVector{T},
                     raw_a::AbstractVector{T}, a_min::T, diag_target::Bool,
                     threaded::Bool) where {T<:AbstractFloat}

    a = a_min + softplus(raw_a[1])
    _, _, _, _, Y = _stanh_forward_batch(X, w[1], b[1], a, diag_target, threaded)
    return Y
end

function ChainRulesCore.rrule(::typeof(stanh_batch),
                              X::AbstractArray{T,3},
                              w::AbstractVector{T},
                              b::AbstractVector{T},
                              raw_a::AbstractVector{T},
                              a_min::T,
                              diag_target::Bool,
                              threaded::Bool) where {T<:AbstractFloat}

    w1 = w[1]
    a  = a_min + softplus(raw_a[1])
    ts, fs, Us, αs, Y = _stanh_forward_batch(X, w1, b[1], a, diag_target, threaded)
    B = size(X, 3)

    function stanh_batch_pullback(ΔY)
        Ȳ = ChainRulesCore.unthunk(ΔY)
        X̄ = similar(X)

        # per-matrix contributions to the gradients of the shared parameters
        w̄v = zeros(T, B)
        b̄v = zeros(T, B)
        āv = zeros(T, B)

        if threaded
            Threads.@threads for k in 1:B
                _stanh_pullback_sample!(X̄, w̄v, b̄v, āv, X, Y, Ȳ, ts, fs, Us, αs,
                                        k, w1, a, diag_target)
            end
        else
            for k in 1:B
                _stanh_pullback_sample!(X̄, w̄v, b̄v, āv, X, Y, Ȳ, ts, fs, Us, αs,
                                        k, w1, a, diag_target)
            end
        end

        # --- sum across the batch (shared parameters)
        w̄ = sum(w̄v)
        b̄ = sum(b̄v)
        ā = sum(āv)

        # --- through a = a_min + softplus(raw_a) (d softplus / dx = σ)
        raw_ā = ā * softplus′(raw_a[1])

        return (NoTangent(), X̄, [w̄], [b̄], [raw_ā],
                NoTangent(), NoTangent(), NoTangent())
    end

    return Y, stanh_batch_pullback
end