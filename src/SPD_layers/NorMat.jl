# ==============================================================
#   Matrix Normalization (Congruence Transformation):
#
#   Y = G X G,
#
#   where X ∈ ℝⁿˣⁿ is the input SPD matrix and G is n x n and
#   constrained to be SPD via parametrization G = exp((M+Mᵀ)/2).
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - July 2026
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct NorMat{T<:AbstractFloat} <: DomainAgnosticLayer
    M        :: Matrix{T}   # unconstrained factor matrix (learnable), G = exp((M+Mᵀ)/2)
    threaded :: Bool        # multithread over the batch dimension
end

# ------------------------------------------------------------------
#  Constructor
#  M = 0 gives G = I; M = log(G₀) gives G = G₀
# ------------------------------------------------------------------
"""
```julia
NorMat(n::Int;
       type::Type{<:AbstractFloat} = Float64,
       init = :eye,
       threaded::Bool = false)
```

Matrix normalization layer for SPD matrices. It learns a congruence (affine, bilinear) transformation of the input,
scaling and rotating the matrices of the batch by the same SPD matrix ``G``.

The layer is dimension-preserving and [domain-agnostic](@ref "SPD Layers") ─ see also [`DA_NorMat`](@ref).

**Forward**

``Y_b = G X_b G``

where ``X_b`` is a ``n \\times b`` matrix of the input, ``Y_b`` is the corresponding output and
``G`` is the ``n \\times n`` SPD matrix learnt by the layer. The operation is applied to each matrix of the batch.

**Arguments**
- `n`: the order of ``G``, that is, of the input matrices.

**Optional Keyword Arguments**
- `type`: the floating-point number type of the layer parameters and of the input. The input must have the same element type. Default = Float64.
- `init`: the initialization of ``G``. It can be the symbol `:eye`, in which case ``G=I``, or an SPD matrix flagged as `Hermitian` or `Symmetric`, in which case ``G`` is initialized to this matrix. In the latter case, if its size does not match `n`, an error is thrown. All the eigenvalues of the initialization matrix must be greater than or equal to `eps(type)`, since ``\\log(G_0)`` is needed to initialize the layer, otherwise an error is thrown. A plain `Matrix` is rejected. Default = `:eye` (do-nothing).
- `threaded`: if `true`, run some operations in multi-threading mode. Default = false.

!!! details "Constructed Structure"
    
    ```julia
    struct NorMat{T<:AbstractFloat} <: DomainAgnosticLayer
        M        :: Matrix{T}   # unconstrained factor matrix (learnable), G = exp((M+Mᵀ)/2)
        threaded :: Bool        # multithread over the batch dimension
    end
    ```

!!! details "Parametrization"

    ``G`` is ``n \\times n`` and constrained to be SPD via the parametrization

    ``G = \\exp\\Big(\\dfrac{M+M^T}{2}\\Big)``

    where ``M\\in\\mathbb{R}^{n\\times n}`` is the matrix of unconstrained learnable parameters and ``\\exp`` is the matrix
    exponential, computed through the eigendecomposition of the symmetric matrix ``(M+M^T)/2``. With `init=:eye`, ``M=0`` and ``G=I``.
    With `init` an SPD matrix ``G_0``, ``M=\\log(G_0)``, computed through the eigendecomposition of ``G_0``.

**Comments**

- ``Y_b`` is SPD for any invertible ``M`` if ``X_b`` is SPD: ``M`` is SPD by parametrization.
- The congruence by an invertible matrix is an isometry of the affine-invariant Riemannian metric of the SPD manifold.
- Only the symmetric part of ``M`` matters. The gradient with respect to ``M`` is symmetric, hence the antisymmetric part of ``M`` never
  receives a gradient; the number of effectively learnable parameters is ``n(n+1)/2``, while the number of stored parameters is ``n^2``.
- The symmetrization of the output is treated as the identity in the backpropagation, since it only removes rounding asymmetry.
- The matrix exponential is computed once per call of the layer (one eigendecomposition of order ``n``, independent of the
  batch size) by the spectral primitive `expr` (in `ChainRulesSPD.jl`), which implements its own ChainRules pullback.
  The cost of the rest is ``O(n^3)`` per matrix of the batch (two matrix products in the forward pass and five in the pullback).
  The pullback stores ``G`` only.
- If `threaded` is `true`, the loops over the matrices of the batch are multithreaded in both the forward pass and the pullback.
  The eigendecomposition is not multithreaded. The result does not depend on it, up to floating-point summation order.
  With `threaded=true`, set `BLAS.set_num_threads(1)` to avoid oversubscription.

!!! details "Backpropagation"

    In this section ``X`` and ``Y`` denote single matrices. Let ``\\bar{Y}`` be the gradient with respect to the output ``Y`` (``\\bar{Y}`` is not assumed to be symmetric). Differentiating both
    occurrences of ``G`` in ``Y=GXG^T`` gives, for each matrix of the batch,

    ``dY = dG\\,XG^T + G\\,dX\\,G^T + GX\\,dG^T.``

    Matching ``\\langle\\bar{Y},dY\\rangle`` with ``\\langle\\bar{X},dX\\rangle+\\langle\\bar{G},dG\\rangle``
    term by term, where ``\\langle A,B\\rangle=\\textrm{tr}(A^TB)`` is the Frobenius inner product:

    1. Gradient with respect to the input:

    ``\\bar{X}_k = G^T\\bar{Y}_k\\,G``

    2. Gradient with respect to ``G``, which is shared by all matrices of the batch and therefore summed across the batch:

    ``\\bar{G} = \\sum_{k}\\big(\\bar{Y}_k\\,G\\,X_k^T + \\bar{Y}_k^T\\,G\\,X_k\\big)``

    3. Through ``G=\\exp(A)``, with ``A=(M+M^T)/2``, using the pullback of the matrix exponential of the spectral primitive `expr`. With
    ``A=U\\Lambda U^T`` it is ``\\bar{A}=U\\big(\\Gamma\\circ(U^T\\bar{G}U)\\big)U^T``, where ``\\circ`` is the Hadamard product and
    ``\\Gamma`` is the matrix of the divided differences of the exponential,
    ``\\Gamma_{ij}=\\dfrac{e^{\\lambda_i}-e^{\\lambda_j}}{\\lambda_i-\\lambda_j}`` if ``\\lambda_i\\neq\\lambda_j`` and ``\\Gamma_{ii}=e^{\\lambda_i}``.

    4. Through the symmetrization ``A=(M+M^T)/2``, which is self-adjoint:

    ``\\bar{M} = \\tfrac{1}{2}\\big(\\bar{A}+\\bar{A}^T\\big)``

    The field `threaded` is not differentiable.

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
function NorMat(n::Int;
                type::Type{<:AbstractFloat} = Float64,
                init = :eye,
                threaded::Bool = false)

    T = type

    if init isa Matrix
        throw(ArgumentError("NorMat layer constructor: the `init` matrix must be flagged as Hermitian or Symmetric"))
    elseif init isa Hermitian || init isa Symmetric
        size(init) == (n, n) ||
            throw(ArgumentError("The size of the matrix passed as `init` to the NorMat layer constructor does not match the dimension `n` given as first argument. The actual matrix dimension will be used"))
        # n = size(init, 1) # overwrite
        # M is the log of the layer matrix G: compute it with a check on the eigenvalues
        λ, U = eigen(Hermitian(init))
        all(λ .>= eps(T)) ||
            throw(ArgumentError("NorMat layer constructor: all eigenvalues of the matrix passed as `init` must be greater than or equal to eps(type), since its logarithm is needed to initialize the layer"))
        return NorMat(T.(U * Diagonal(log.(λ)) * U'), threaded) 
    elseif init isa Symbol
        init === :eye ||
            throw(ArgumentError("unknown `init` symbol passed to NorMat layer constructor as argument"))
        return NorMat(zeros(T, n, n), threaded) # the exponential of the zero matrix is the identity
    else
        throw(ArgumentError("invalid `init` argument passed to NorMat layer constructor"))
    end
end

# ------------------------------------------------------------------
#  Return the learnable(s) actually applied by the layer
# ------------------------------------------------------------------
learnable(l::NorMat{T}) where {T} = (G = expr((l.M + l.M') / T(2)),)

# ------------------------------------------------------------------
#  Return the in and out dimension as a tuple or string "agnostic"
#  if the layer is dimension-agnostic
# ------------------------------------------------------------------
dims(l::NorMat) = (size(l.M, 1), size(l.M, 1))

# ------------------------------------------------------------------
#  Return the number of parameters learnt by the layer
# ------------------------------------------------------------------
parameters(l::NorMat) = length(l.M)

# ------------------------------------------------------------------
#  Forward pass
#  The corresponding backprop rule is implemented below via
#  ChainRulesCore.rrule
# ------------------------------------------------------------------
(l::NorMat)(X::AbstractArray{T,3}) where {T<:AbstractFloat} =
    normat_batch(X, l.M, l.threaded)

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::NorMat{T}) where {T} =
    print(io, "NorMat{$T} layer with an SPD matrix G = exp((M+Mᵀ)/2) of order $(size(l.M, 1))")


# ------------------------------------------------------------------
#  Forward of the k-th matrix of the batch: Y_k = G X_k Gᵀ, written
#  in place in the slice k of Y and symmetrized (the upper triangle
#  is mirrored onto the lower one). Different k touch disjoint
#  memory, so it is safe to call it from several threads.
# ------------------------------------------------------------------
function _normat_forward_sample!(Y, X, G, k::Int)

    Yk = @view Y[:,:,k]
    mul!(Yk, G * @view(X[:,:,k]), G')

    @inbounds for j in axes(Yk, 2), i in (j + 1):size(Yk, 1)
        Yk[i, j] = Yk[j, i]
    end

    return nothing
end

# ------------------------------------------------------------------
#  Batched forward pass - allocates the batch output once.
#  If threaded is true the loop over the batch is multithreaded.
# ------------------------------------------------------------------
function _normat_forward_batch(X::AbstractArray{T,3}, G::AbstractMatrix{T},
                               threaded::Bool) where {T<:AbstractFloat}

    Y = similar(X)

    if threaded
        Threads.@threads for k in axes(X, 3)
            _normat_forward_sample!(Y, X, G, k)
        end
    else
        for k in axes(X, 3)
            _normat_forward_sample!(Y, X, G, k)
        end
    end

    return Y
end

# ------------------------------------------------------------------
#  Pullback of the k-th matrix of the batch. It writes X̄ in the
#  slice k and ADDS the contribution of the matrix to Ḡ (an n x n
#  accumulator, private to the thread):
#     X̄ₖ = Gᵀ Ȳₖ G
#     Ḡ += Ȳₖ G Xₖᵀ + Ȳₖᵀ G Xₖ
#  The product W = Ȳₖ G is shared by the two terms.
#  Different k touch disjoint memory, so it is safe to call it from
#  several threads, provided that each thread has its own Ḡ.
# ------------------------------------------------------------------
function _normat_pullback_sample!(X̄, Ḡ, X, Ȳ, G, k::Int)

    Xk = @view X[:,:,k]
    Ȳk = @view Ȳ[:,:,k]

    W = Ȳk * G                                  # Ȳ G
    mul!(@view(X̄[:,:,k]), G', W)                # X̄ = Gᵀ Ȳ G
    mul!(Ḡ, W, Xk', true, true)                 # Ḡ += Ȳ G Xᵀ
    mul!(Ḡ, Ȳk', G * Xk, true, true)            # Ḡ += Ȳᵀ G X

    return nothing
end

# ------------------------------------------------------------------
#  Public batched forward function, with custom ChainRules adjoint
# ------------------------------------------------------------------
function normat_batch(X::AbstractArray{T,3}, M::AbstractMatrix{T},
                      threaded::Bool) where {T<:AbstractFloat}

    G = expr((M + M') / T(2))
    return _normat_forward_batch(X, G, threaded)
end

function ChainRulesCore.rrule(::typeof(normat_batch),
                              X::AbstractArray{T,3},
                              M::AbstractMatrix{T},
                              threaded::Bool) where {T<:AbstractFloat}

    # forward through the reparametrization, keeping the pullback of `expr`
    # (implemented via EVD in ChainRulesSPD.jl) so we don't re-derive it here
    A = (M + M') / T(2)
    G, expr_pullback = ChainRulesCore.rrule(expr, A)

    Y = _normat_forward_batch(X, G, threaded)
    n = size(X, 1)
    B = size(X, 3)

    function normat_batch_pullback(ΔY)
        Ȳ = ChainRulesCore.unthunk(ΔY)
        X̄ = similar(X)

        if threaded
            # one accumulator per matrix to avoid data races, then reduce
            Ḡparts = zeros(T, n, n, B)
            Threads.@threads for k in 1:B
                _normat_pullback_sample!(X̄, view(Ḡparts, :, :, k), X, Ȳ, G, k)
            end
            Ḡ = dropdims(sum(Ḡparts; dims = 3); dims = 3)
        else
            Ḡ = zeros(T, n, n)
            for k in 1:B
                _normat_pullback_sample!(X̄, Ḡ, X, Ȳ, G, k)
            end
        end

        # chain through G = expr(A) using the existing EVD-based rrule
        _, Ā = expr_pullback(Ḡ)
        Ā = ChainRulesCore.unthunk(Ā)

        # chain through the (self-adjoint) symmetrization A = (M+Mᵀ)/2
        M̄ = (Ā + Ā') / T(2)

        return NoTangent(), X̄, M̄, NoTangent()
    end

    return Y, normat_batch_pullback
end