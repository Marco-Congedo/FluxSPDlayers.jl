# ==============================================================
#   Ledoit-Wolf-style Learnable Shrinkage:
#
#   Y = (1-α) X + α T(X),   α = σ(w U(X) + b),
#   U(X) = n tr(X²)/tr(X)² − 1,
#
#   where X ∈ ℝⁿˣⁿ is the input SPD matrix and T(X) is either
#   diag(X) or (tr(X)/n) I.
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - July 2026
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct LedWol{T<:AbstractFloat} <: DomainAgnosticLayer
    w           :: Vector{T}   # one-element learnable slope on the anisotropy statistic U(X)
    b           :: Vector{T}   # one-element learnable bias (logit of the base shrinkage intensity)
    diag_target :: Bool        # true: shrink towards diag(X); false: towards (tr(X)/n)I
    threaded    :: Bool        # multithread over the batch dimension
end

# ------------------------------------------------------------------
#  Constructor
#  b is the logit of init_α, so that at U=0 (isotropic input) the
#  layer starts as a fixed, always-on shrinkage of intensity init_α
# ------------------------------------------------------------------
"""
```julia
LedWol(; type::Type{<:AbstractFloat} = Float64,
         diag_target::Bool = true,
         init_α::Real = 0.01,
         threaded::Bool = false)
```

Ledoit-Wolf-style learnable shrinkage ─ see [ledoitWolf2020](@cite) and [ledoitWolf2004](@cite). 
It is used as a non-linear activation for SPD matrices, for instance, it can replace the usual [`ReEig`](@ref) layer.

Instead of rectifying the eigenvalues through an eigendecomposition and a fixed hard threshold, this layer shrinks each
SPD matrix of the batch towards a well-conditioned target with a learnable, input-dependent intensity
``\\alpha(X_b)\\in(0,1)``, computed from traces only: no eigendecomposition and no factorization of any kind are involved.

The layer is dimension-preserving and [domain-agnostic](@ref "SPD Layers") ─ see also [`DA_LedWol`](@ref).

**Forward**

For each matrix ``X_b`` of the batch:

``u(X_b) = \\dfrac{n\\,\\textrm{tr}(X_b^2)}{\\textrm{tr}(X_b)^2} - 1,\\qquad \\alpha(X) = \\sigma\\big(w\\,u(X_b)+b\\big),``

``Y_b = (1-\\alpha)\\,X_b + \\alpha\\,T(X_b)``

 where ``X_b`` is a ``n \\times n`` SPD matrix of the input batch, ``Y_b`` is the corresponding output,
``\\sigma(x)=1/(1+e^{-x})`` is the sigmoid, ``u(X_b)`` is an eigendecomposition-free anisotropy statistic
(``u=0`` if and only if ``X_b=cI``, and it grows as ``X_b`` becomes more ill-conditioned) and ``T(X_b)`` is the shrinkage target:

- ``T(X_b)=\\textrm{diag}(X_b)`` if `diag_target` is `true`: it shrinks the correlations only and leaves the variance of each
  channel intact;
- ``T(X_b)=\\dfrac{\\textrm{tr}(X_b)}{n}I`` if `diag_target` is `false`: it shrinks the whole matrix towards isotropy.

Since ``\\textrm{tr}(X_b^2)=\\|X\\|^2`` for symmetric ``X_b``, the statistic ``u`` is computed from the trace and the
squared Frobenius norm. The operation is applied to each matrix of the batch.

**Arguments**

None.

**Optional Keyword Arguments**
- `type`: the floating-point number type of the layer parameters and of the input. Default = Float64.
- `diag_target`: if `true`, the shrinkage target is ``\\textrm{diag}(X_b)``; if `false`, it is ``(\\textrm{tr}(X_b)/n)I``. Default = true.
- `init_α`: initial shrinkage intensity at ``u=0``, which must be in the interval ``(0,1)``. It is always converted to `type`. Default = 0.01.
- `threaded`: if `true`, run some operations in multi-threading mode. Default = false.

!!! details "Constructed Structure"
    
    ```julia
    struct LedWol{T<:AbstractFloat} <: DomainAgnosticLayer
        w           :: Vector{T}   # one-element learnable slope on the anisotropy statistic u(X)
        b           :: Vector{T}   # one-element learnable bias (logit of the base shrinkage intensity)
        diag_target :: Bool        # true: shrink towards diag(X); false: towards (tr(X)/n)I
        threaded    :: Bool        # multithread over the batch dimension
    end
    ```

!!! details "Parametrization"

    ``w`` and ``b`` are learnable, each held in a vector of one element.
    They define the gate ``\\alpha(X_b)=\\sigma(wu(X_b)+b)``, where ``w`` is the slope on the anisotropy statistic and ``b`` is the
    bias. They are initialized as

    ``w = 0,\\qquad b = \\log\\dfrac{\\alpha_0}{1-\\alpha_0},``

    where ``\\alpha_0`` is `init_α`. Therefore, at initialization ``\\alpha=\\alpha_0`` for every input: the layer starts as a mild,
    fixed, always-on shrinkage of intensity ``\\alpha_0`` (``w=0``, i.e., input-independent), letting training discover whether,
    and how strongly, the shrinkage should react to the conditioning of ``X_b``.

**Comments**

- ``Y_b`` is SPD for any admissible pair ``(w,b)`` if ``X_b`` is SPD: it is a convex combination of ``X_b`` and of the target, which is also SPD
  (``\\textrm{diag}(X_b)`` has positive entries and ``\\textrm{tr}(X_b)/n>0``).
- Shrinking towards either target raises the smallest eigenvalue and lowers the largest one, which is also what the hard threshold
  of the [`ReEig`](@ref) layer tries to achieve, but continuously, rather than only below a cutoff (ReEig is easily left
  permanently inactive once the spectrum clears its threshold once). The trace is preserved: ``\\textrm{tr}(Y_b)=\\textrm{tr}(X_b)``.
- ``0\\leq u(X)<n-1``, with ``u=0`` if and only if ``X_b=cI``. ``u`` is invariant to the scale of ``X_b``, hence the layer is
  homogeneous of degree one: ``f(cX_b)=cf(X_b)`` for any ``c>0``.
- If `diag_target` is `false`, the layer is invariant to orthogonal congruence: ``f(UX_bU^T)=Uf(X_b)U^T``, for  ``U`` orthogonal. This does not hold
  for the target ``\\textrm{diag}(X_b)``.
- Cost is ``O(n^2)`` per matrix (two traces), versus ``O(n^3)`` for the eigendecomposition required by `ReEig`, and there is
  no eigengap-dependent term in the backward pass. The pullback caches ``t``, ``f``, ``u`` and ``\\alpha`` of each matrix of
  the batch.
- The cotangent ``\\bar{X_b}`` is symmetrized, i.e., projected onto the symmetric matrices, as ``X_b`` is SPD.
- If `threaded` is `true`, the loop over the matrices of the batch is multithreaded in both the forward pass and the
  pullback; this is worthwhile only for large batches. The result does not depend on it.

!!! details "Backpropagation"

    In this section ``X`` and ``Y`` denote single matrices. For a single matrix, let ``t=\\textrm{tr}(X)``, ``f=\\|X\\|^2`` (so that ``u=nf/t^2-1``) and ``c=t/n``. Let ``\\bar{Y}`` be the
    gradient with respect to the output ``Y``. The chain rule goes through ``Y=(1-\\alpha)X+\\alpha T(X)``, ``\\alpha=\\sigma(wu+b)``
    and ``u=nf/t^2-1``:

    1. Gradient with respect to ``\\alpha`` and, if the target is ``(\\textrm{tr}(X)/n)I``, the extra dependence of the target on ``t``:

    ``\\bar{\\alpha} = -\\sum_{i\\neq j}\\bar{Y}_{ij}X_{ij}`` and ``\\bar{t}_c = 0`` if the target is ``\\textrm{diag}(X)``,

    ``\\bar{\\alpha} = \\langle\\bar{Y},\\,cI-X\\rangle`` and ``\\bar{t}_c = \\dfrac{\\alpha}{n}\\textrm{tr}(\\bar{Y})`` if the target is ``(\\textrm{tr}(X)/n)I``.

    2. Through the gate, with ``\\bar{z}=\\bar{\\alpha}\\,\\alpha(1-\\alpha)``:

    ``\\bar{w}_{(1)} = \\bar{z}\\,u,\\qquad \\bar{b}_{(1)} = \\bar{z},\\qquad \\bar{u} = \\bar{z}\\,w``

    3. Through ``u=nf/t^2-1``:

    ``\\bar{t} = -\\dfrac{2nf}{t^3}\\,\\bar{u} + \\bar{t}_c,\\qquad \\bar{f} = \\dfrac{n}{t^2}\\,\\bar{u}``

    4. Assemble ``\\bar{X}``: the direct term (holding ``\\alpha``, ``t`` and ``f`` fixed) plus the indirect term through
    ``t=\\textrm{tr}(X)`` and ``f=\\|X\\|^2``, then symmetrize:

    ``\\bar{X} = \\tfrac{1}{2}\\big(G+G^T\\big),\\qquad G = D + 2\\bar{f}\\,X + \\bar{t}\\,I,``

    where ``D=(1-\\alpha)\\bar{Y}+\\alpha\\,\\textrm{diag}(\\bar{Y})`` if the target is ``\\textrm{diag}(X)``
    and ``D=(1-\\alpha)\\bar{Y}`` if the target is ``(\\textrm{tr}(X)/n)I``.

    5. ``w`` and ``b`` are shared by all matrices of the batch, hence the contributions are summed across the batch:

    ``\\bar{w}=\\sum_{\\textrm{batch}}\\bar{w}_{(1)},\\qquad \\bar{b}=\\sum_{\\textrm{batch}}\\bar{b}_{(1)}``

    They are already the gradients with respect to ``w`` and ``b``. The fields `diag_target` and `threaded` are not differentiable.

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
function LedWol(; type::Type{<:AbstractFloat} = Float64,
                  diag_target::Bool = true,
                  init_α::Real = 0.01,
                  threaded::Bool = false)

    T  = type
    α0 = T(init_α)

    (zero(T) < α0 < one(T)) ||
        throw(ArgumentError("LedWol: `init_α` must be in the interval (0, 1)"))

    return LedWol([zero(T)], [log(α0 / (one(T) - α0))], diag_target, threaded)
end

# ------------------------------------------------------------------
#  Return the learnable(s) actually applied by the layer
# ------------------------------------------------------------------
learnable(l::LedWol) = (w = l.w, b = l.b)

# ------------------------------------------------------------------
#  Return the in and out dimension as a tuple or string "agnostic"
#  if the layer is dimension-agnostic
# ------------------------------------------------------------------
dims(l::LedWol) = "agnostic"

# ------------------------------------------------------------------
#   Return the number of parameters learnt by the layer
# ------------------------------------------------------------------
parameters(l::LedWol) = 2

# ------------------------------------------------------------------
#  Forward pass
#  The corresponding backprop rule is implemented below via
#  ChainRulesCore.rrule
# ------------------------------------------------------------------
(l::LedWol)(X::AbstractArray{T,3}) where {T<:AbstractFloat} =
    ledwol_batch(X, l.w, l.b, l.diag_target, l.threaded)

# ------------------------------------------------------------------
#  Nice printing on the REPL
#  (`softplus′` is the sigmoind function, exported by ChainRulesSPD.jl)
# ------------------------------------------------------------------
Base.show(io::IO, l::LedWol) =
    print(io, "LedWol layer (target=$(l.diag_target ? "diag(X)" : "scaled I"), ",
              "w=$(round(l.w[1], digits=3)), b=$(round(l.b[1], digits=3)), ",
              "α(u=0)=$(round(softplus′(l.b[1]), digits=3)))")


# ------------------------------------------------------------------
#  Single-matrix forward kernel, used as the per-sample building
#  block inside the batched forward pass. w and b are the applied
#  scalar values. Returns the trace, squared Frobenius norm,
#  anisotropy statistic and gate value alongside Y, since all four
#  are needed by the adjoint. The input is never modified.
# ------------------------------------------------------------------
function _ledwol_kernel(Xb::AbstractMatrix{T}, w::T, b::T,
                        diag_target::Bool) where {T<:AbstractFloat}

    n = size(Xb, 1)
    t = tr(Xb)
    f = sum(abs2, Xb)                   # = ‖X‖² = tr(X²) for symmetric X
    U = n * f / (t * t) - one(T)        # cheap, EVD-free anisotropy statistic
    α = softplus′(w * U + b)              # may use NNlib.sigmoid_fast(x)

    Y = similar(Xb)
    if diag_target
        @inbounds for j in 1:n, i in 1:n
            Y[i, j] = i == j ? Xb[i, j] : (one(T) - α) * Xb[i, j]
        end
    else
        c = t / n
        @inbounds for j in 1:n, i in 1:n
            Y[i, j] = (one(T) - α) * Xb[i, j] + (i == j ? α * c : zero(T))
        end
    end

    return t, f, U, α, Y
end

# ------------------------------------------------------------------
#  Forward of the k-th matrix of the batch, written in place in the
#  slice k of Y. The scalars (t, f, U, α) are stored in the position
#  k of ts, fs, Us, αs (they are needed by the adjoint). Different k
#  touch disjoint memory, so it is safe to call it from several
#  threads.
# ------------------------------------------------------------------
function _ledwol_forward_sample!(Y, ts, fs, Us, αs, X, k::Int, w, b, diag_target)

    t, f, U, α, Yk = _ledwol_kernel(@view(X[:,:,k]), w, b, diag_target)

    ts[k] = t
    fs[k] = f
    Us[k] = U
    αs[k] = α
    @views Y[:,:,k] .= Yk

    return nothing
end

# ------------------------------------------------------------------
#  Batched forward pass - allocates the batch output once, stores
#  the per-sample scalars (t, f, U, α) needed by the adjoint. If
#  threaded is true the loop over the batch is multithreaded.
# ------------------------------------------------------------------
function _ledwol_forward_batch(X::AbstractArray{T,3}, w::T, b::T,
                               diag_target::Bool, threaded::Bool) where {T<:AbstractFloat}

    B = size(X, 3)

    Y  = similar(X)
    ts = Vector{T}(undef, B)
    fs = Vector{T}(undef, B)
    Us = Vector{T}(undef, B)
    αs = Vector{T}(undef, B)

    if threaded
        Threads.@threads for k in 1:B
            _ledwol_forward_sample!(Y, ts, fs, Us, αs, X, k, w, b, diag_target)
        end
    else
        for k in 1:B
            _ledwol_forward_sample!(Y, ts, fs, Us, αs, X, k, w, b, diag_target)
        end
    end

    return ts, fs, Us, αs, Y
end

# ------------------------------------------------------------------
#  Per-sample adjoint. Chain rule through:
#    Y = (1-α)X + αT(X)  ->  α = σ(wU+b)  ->  U = n f/t² - 1
#  with t = tr(X), f = ‖X‖², assembled analytically (no implicit
#  factorization is involved, so no linear solves are needed here).
#  w̄, b̄ are the contributions of this sample to the gradients of
#  the shared parameters w and b. They are summed across the batch
#  by the caller.
# ------------------------------------------------------------------
function _ledwol_pullback(Xb::AbstractMatrix{T}, t::T, f::T, U::T, α::T, w::T,
                          Ȳ::AbstractMatrix{T}, diag_target::Bool) where {T<:AbstractFloat}

    n = size(Xb, 1)

    # --- gradient w.r.t. α, plus (identity target only) the extra
    #     direct dependence of the target itself on t through c = t/n
    ᾱ  = zero(T)
    t̄c = zero(T)

    if diag_target
        @inbounds for j in 1:n, i in 1:n
            i == j || (ᾱ += Ȳ[i, j] * (-Xb[i, j]))
        end
    else
        c = t / n
        @inbounds for j in 1:n, i in 1:n
            if i == j
                ᾱ  += Ȳ[i, j] * (c - Xb[i, j])
                t̄c += Ȳ[i, j] * α / n
            else
                ᾱ  += Ȳ[i, j] * (-Xb[i, j])
            end
        end
    end

    # --- chain rule through α = σ(wU + b)
    z̄ = ᾱ * α * (one(T) - α)
    w̄ = z̄ * U
    b̄ = z̄
    Ū = z̄ * w

    # --- chain rule through U = n f / t² - 1
    t̄ = Ū * (-2n * f / t^3) + t̄c
    f̄ = Ū * (n / t^2)

    # --- assemble X̄: direct term (holding α, t, f fixed) plus the
    #     indirect term flowing back through (t, f) -> U -> α
    X̄ = similar(Xb)
    @inbounds for j in 1:n, i in 1:n
        direct = if diag_target
            i == j ? Ȳ[i, j] : (one(T) - α) * Ȳ[i, j]
        else
            (one(T) - α) * Ȳ[i, j]
        end
        X̄[i, j] = direct + 2f̄ * Xb[i, j] + (i == j ? t̄ : zero(T))
    end
    X̄ = (X̄ + X̄') / 2                   # symmetrize the cotangent

    return X̄, w̄, b̄
end

# ------------------------------------------------------------------
#  Pullback of the k-th matrix of the batch. It writes X̄ in the
#  slice k and the scalar contributions in the position k of the
#  vectors w̄v, b̄v. Different k touch disjoint memory, so it is
#  safe to call it from several threads.
# ------------------------------------------------------------------
function _ledwol_pullback_sample!(X̄, w̄v, b̄v, X, Ȳ, ts, fs, Us, αs, k::Int, w, diag_target)

    X̄k, w̄k, b̄k = _ledwol_pullback(@view(X[:,:,k]), ts[k], fs[k], Us[k], αs[k], w,
                                    @view(Ȳ[:,:,k]), diag_target)
    @views X̄[:,:,k] .= X̄k
    w̄v[k] = w̄k
    b̄v[k] = b̄k

    return nothing
end

# ------------------------------------------------------------------
#  Public batched forward function, with custom ChainRules adjoint
# ------------------------------------------------------------------
function ledwol_batch(X::AbstractArray{T,3}, w::AbstractVector{T}, b::AbstractVector{T},
                      diag_target::Bool, threaded::Bool) where {T<:AbstractFloat}

    _, _, _, _, Y = _ledwol_forward_batch(X, w[1], b[1], diag_target, threaded)
    return Y
end

function ChainRulesCore.rrule(::typeof(ledwol_batch),
                              X::AbstractArray{T,3},
                              w::AbstractVector{T},
                              b::AbstractVector{T},
                              diag_target::Bool,
                              threaded::Bool) where {T<:AbstractFloat}

    w1 = w[1]
    ts, fs, Us, αs, Y = _ledwol_forward_batch(X, w1, b[1], diag_target, threaded)
    B = size(X, 3)

    function ledwol_batch_pullback(ΔY)
        Ȳ = ChainRulesCore.unthunk(ΔY)
        X̄ = similar(X)

        # per-sample contributions to the gradients of the shared parameters
        w̄v = zeros(T, B)
        b̄v = zeros(T, B)

        if threaded
            Threads.@threads for k in 1:B
                _ledwol_pullback_sample!(X̄, w̄v, b̄v, X, Ȳ, ts, fs, Us, αs, k, w1, diag_target)
            end
        else
            for k in 1:B
                _ledwol_pullback_sample!(X̄, w̄v, b̄v, X, Ȳ, ts, fs, Us, αs, k, w1, diag_target)
            end
        end

        # --- sum across the batch (shared parameters)
        w̄ = sum(w̄v)
        b̄ = sum(b̄v)

        return (NoTangent(), X̄, [w̄], [b̄], NoTangent(), NoTangent())
    end

    return Y, ledwol_batch_pullback
end