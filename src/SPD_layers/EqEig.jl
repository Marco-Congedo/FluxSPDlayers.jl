# ==============================================================
#   Equalization:
#
#   Y = (tr(X)/‖X‖²) X,
#
#   where X ∈ ℝⁿˣⁿ is the input SPD matrix and ‖X‖² = ∑ᵢⱼ Xᵢⱼ²
#   is its squared Frobenius norm.
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - Nov 2025
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct EqEig <: DomainInvariantLayer
    threaded :: Bool    # multithread over the batch dimension
end

# ------------------------------------------------------------------
#  Constructor
# ------------------------------------------------------------------
"""
```julia
EqEig(; type::Type{<:AbstractFloat} = Float64,
        threaded::Bool = false)
```

Equalization layer for SPD matrices. Rescale each matrix of the batch
by the ratio of its trace to its squared Frobenius norm. The scaling minimizes the Euclidean distance 
of each input matrix to the identity matrix, thus it is a form of regularization
for the eigenvalues [congedo2026](@cite).

The layer is dimension-preserving and [domain-invariant](@ref "SPD Layers"); it does not learn any parameter.

**Forward**

``Y_b = \\dfrac{\\textrm{tr}(X_b)}{\\|X_b\\|^2}\\,X_b``

where ``X_b`` is each SPD matrix in the batch, ``Y_b`` is the corresponding output and
``\\|X_b\\|^2=\\langle X_b,X_b\\rangle=\\sum_{ij}X_{b, ij}^2`` is the squared Frobenius norm. 
The operation is applied to each matrix of the batch.

**Arguments**

None. 

**Optional Keyword Arguments**
- `type`: the floating-point number type of the input. The layer has no parameters, hence this argument has no effect and it is accepted for consistency with the other layers. Default = Float64.
- `threaded`: if `true`, run some operations in multi-threading mode. Default = false.

!!! details "Constructed Structure"

    Construct structure

    ```julia
    struct EqEig <: DomainInvariantLayer
        threaded :: Bool    # multithread over the batch dimension
    end
    ```

**Parametrization** None. 

**Comments**

- ``Y_b`` is SPD if ``X_b`` is SPD, since the trace and the Frobenius norm of an SPD matrix are both positive.
- ``Y_b`` has the same eigenvectors as ``X_b``, and its eigenvalues are ``\\lambda_i\\,\\sum_k\\lambda_k/\\sum_k\\lambda_k^2``.
- The layer is invariant to the scale of the input: ``f(cX_b)=f(X_b)`` for any ``c>0``.
- The layer is idempotent: applying it twice gives the same result as applying it once.
- ``\\textrm{tr}`` and ``\\|\\cdot\\|`` are invariant to orthogonal congruence, hence ``f(UX_bU^T)=Uf(X)U^T`` for ``U`` orthogonal.
- Cost is ``O(n^2)`` per matrix. The pullback caches the trace and Frobenius norm of each matrix of the batch.
- If `threaded` is `true`, the loop over the matrices of the batch is multithreaded in both the forward pass and the
  pullback; this is worthwhile only for large batches. The result does not depend on it.

!!! details "Backpropagation"

    In this section ``X`` and ``Y`` denote single matrices. With ``s=\\textrm{tr}(X)=\\langle I,X\\rangle``, ``q=\\langle X,X\\rangle`` and ``e=s/q``,
    the differentials are

    ``ds=\\langle I,dX\\rangle,\\qquad dq=2\\langle X,dX\\rangle,``

    ``de=\\dfrac{ds}{q}-\\dfrac{s}{q^2}\\,dq=\\Big\\langle\\dfrac{1}{q}\\big(I-2eX\\big),\\,dX\\Big\\rangle,``

    ``dY=e\\,dX+X\\,de=e\\,dX+X\\,\\Big\\langle\\dfrac{1}{q}\\big(I-2eX\\big),\\,dX\\Big\\rangle.``

    Let ``\\bar{Y}`` be the gradient with respect to the output ``Y`` (``\\bar{Y}`` is not assumed to be symmetric).
    The gradient ``\\bar{X}`` is such that ``\\langle\\bar{Y},dY\\rangle=\\langle\\bar{X},dX\\rangle`` for all ``dX``:

    ``\\langle\\bar{Y},dY\\rangle=\\Big\\langle e\\bar{Y}+\\dfrac{\\langle\\bar{Y},X\\rangle}{q}\\big(I-2eX\\big),\\,dX\\Big\\rangle.``

    Hence, with ``t=\\langle\\bar{Y},X\\rangle/q=\\big(\\sum_{a,b}\\bar{Y}_{ab}X_{ab}\\big)/q``:

    ``\\bar{X}=e\\,\\bar{Y}+t\\,I-2et\\,X``

    This is applied to each matrix of the batch. The field `threaded` is not differentiable.

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
EqEig(; type::Type{<:AbstractFloat} = Float64,
        threaded::Bool = false) = EqEig(threaded)

# ------------------------------------------------------------------
#   Return the learnable(s) actually applied by the layer
# ------------------------------------------------------------------
learnable(l::EqEig) = nothing

# ------------------------------------------------------------------
#  Return the in and out dimension as a tuple or string "agnostic"
#  if the layer is dimension-agnostic
# ------------------------------------------------------------------
dims(l::EqEig) = "agnostic"

# ------------------------------------------------------------------
#   Return the number of parameters learnt by the layer
# ------------------------------------------------------------------
parameters(l::EqEig) = 0

# ------------------------------------------------------------------
#  Forward pass
#  The corresponding backprop rule is implemented below via
#  ChainRulesCore.rrule
# ------------------------------------------------------------------
(l::EqEig)(X::AbstractArray{T,3}) where {T<:AbstractFloat} =
    eqeig_batch(X, l.threaded)

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::EqEig) =
    print(io, "EqEig layer: equalization Y = (tr(X)/‖X‖²) X, no learnable parameters")


# ------------------------------------------------------------------
#  Forward of the k-th matrix of the batch: Y_k = e X_k, with
#  e = tr(X_k)/‖X_k‖². It is written in place in the slice k of Y,
#  and e and q = ‖X_k‖² are stored in the position k of es and qs
#  (they are needed by the adjoint). Different k touch disjoint
#  memory, so it is safe to call it from several threads.
# ------------------------------------------------------------------
function _eqeig_forward_sample!(Y, es, qs, X, k::Int)

    V = @view X[:,:,k]
    q = sum(abs2, V)
    e = tr(V) / q

    @views Y[:,:,k] .= e .* V
    es[k] = e
    qs[k] = q

    return nothing
end

# ------------------------------------------------------------------
#  Batched forward pass - allocates the batch output once and stores
#  e and q of each matrix. If threaded is true the loop over the
#  batch is multithreaded.
# ------------------------------------------------------------------
function _eqeig_forward_batch(X::AbstractArray{T,3}, threaded::Bool) where {T<:AbstractFloat}

    B  = size(X, 3)
    Y  = similar(X)
    es = Vector{T}(undef, B)
    qs = Vector{T}(undef, B)

    if threaded
        Threads.@threads for k in 1:B
            _eqeig_forward_sample!(Y, es, qs, X, k)
        end
    else
        for k in 1:B
            _eqeig_forward_sample!(Y, es, qs, X, k)
        end
    end

    return es, qs, Y
end

# ------------------------------------------------------------------
#  Pullback of the k-th matrix of the batch, written in place in the
#  slice k of X̄:
#     t = ⟨Ȳ, X⟩ / q,   X̄ = e Ȳ − 2 e t X + t I
#  Same thread-safety as above.
# ------------------------------------------------------------------
function _eqeig_pullback_sample!(X̄, X, Ȳ, es, qs, k::Int)

    V  = @view X[:,:,k]
    Ȳk = @view Ȳ[:,:,k]
    X̄k = @view X̄[:,:,k]
    e  = es[k]
    q  = qs[k]

    # t = ⟨Ȳ, X⟩ / q
    t = zero(e)
    @simd for idx in eachindex(V, Ȳk)
        @inbounds t += Ȳk[idx] * V[idx]
    end
    t /= q

    # X̄ = e Ȳ − 2 e t X  (+ t on the diagonal)
    c = 2 * e * t
    @simd for idx in eachindex(X̄k, V, Ȳk)
        @inbounds X̄k[idx] = e * Ȳk[idx] - c * V[idx]
    end
    @inbounds for d in axes(X̄k, 1)
        X̄k[d, d] += t
    end

    return nothing
end

# ------------------------------------------------------------------
#  Public batched forward function, with custom ChainRules adjoint
# ------------------------------------------------------------------
function eqeig_batch(X::AbstractArray{T,3}, threaded::Bool) where {T<:AbstractFloat}

    _, _, Y = _eqeig_forward_batch(X, threaded)
    return Y
end

function ChainRulesCore.rrule(::typeof(eqeig_batch),
                              X::AbstractArray{T,3},
                              threaded::Bool) where {T<:AbstractFloat}

    es, qs, Y = _eqeig_forward_batch(X, threaded)
    B = size(X, 3)

    function eqeig_batch_pullback(ΔY)
        Ȳ = ChainRulesCore.unthunk(ΔY)
        X̄ = similar(X)

        if threaded
            Threads.@threads for k in 1:B
                _eqeig_pullback_sample!(X̄, X, Ȳ, es, qs, k)
            end
        else
            for k in 1:B
                _eqeig_pullback_sample!(X̄, X, Ȳ, es, qs, k)
            end
        end

        return NoTangent(), X̄, NoTangent()
    end

    return Y, eqeig_batch_pullback
end