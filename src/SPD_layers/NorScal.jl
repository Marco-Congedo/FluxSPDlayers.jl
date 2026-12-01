# ==============================================================
#   Scalar Normalization:
#
#   Y = c X,
#
#   where X ∈ ℝⁿˣⁿ is the input SPD matrix and c is a learnable
#   scalar constrained to be positive.
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - July 2026
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct NorScal{T<:AbstractFloat} <: DomainAgnosticLayer
    c_raw     :: Vector{T}   # one-element learnable (unconstrained), c = softexp(c_raw)
    curvature :: T           # curvature of the softexp function (not trainable)
    c_min     :: T           # lower bound for c (not trainable)
    threaded  :: Bool        # multithread over the batch dimension
end

# ------------------------------------------------------------------
#  Constructor
#  c_raw is held in a vector of one element, so that it can be learnt
#  and is initialized at 1, for which c = softexp(1) = 1 (identity)
# ------------------------------------------------------------------
"""
```julia
NorScal(; type::Type{<:AbstractFloat} = Float64,
          curvature::Real = 6,
          c_min::Real = 1e-4,
          threaded::Bool = false)
```

Scalar normalization layer for SPD matrices. It learns a strictly positive scalar ``c`` and multiplies each matrix of the batch by it.
This scales all the eigenvalues by the same factor, leaving the eigenvectors and the condition number unchanged.

The layer is dimension-preserving and [domain-agnostic](@ref "SPD Layers") ─ see also [`DA_NorScal`](@ref).

**Forward**

``Y_b = c\\,X_b``

where ``X_b`` is a matrix in the input batch, ``Y_b`` is the corresponding output and ``c>0`` is the learnable scalar of the layer.
The operation is applied to each matrix of the batch.

**Arguments**

None. 

**Optional Keyword Arguments**
- `type`: the floating-point number type of the layer parameter and of the input. The input must have the same element type. Default = Float64.
- `curvature`: curvature ``\\kappa`` of the `softexp` function that maps the unconstrained parameter to the positive scalar ``c``. It must be positive and it is always converted to `type`. Default = 6.
- `c_min`: lower bound ``c_{min}`` for ``c``, approached but never reached. It must be in the interval ``(0,1)`` and it is always converted to `type`. Default = 1e-4.
- `threaded`: if `true`, run some operations in multi-threading mode. Default = false.

!!! details "Constructed Structure"

    ```julia
    struct NorScal{T<:AbstractFloat} <: DomainAgnosticLayer
        c_raw     :: Vector{T}   # one-element learnable (unconstrained), c = softexp(c_raw)
        curvature :: T           # curvature of the softexp function (not trainable)
        c_min     :: T           # lower bound for c (not trainable)
        threaded  :: Bool        # multithread over the batch dimension
    end
    ```

!!! details "Parametrization"

    ``c`` is constrained to be positive via the parametrization

    ``c = \\textrm{softexp}(\\alpha) = c_{min} + (1-c_{min})\\,\\dfrac{\\textrm{softplus}(\\kappa\\alpha)}{\\textrm{softplus}(\\kappa)},\\qquad \\textrm{softplus}(x)=\\log(1+e^x)``

    where ``\\alpha`` is the unconstrained learnable parameter,
    ``\\kappa`` is the curvature and ``c_{min}`` is the lower bound. ``\\alpha`` is initialized to 1. Since ``\\textrm{softexp}(1)=1`` for any
    ``\\kappa`` and ``c_{min}``, the layer starts as the identity map ``f(X_b)=X_b``.

**Comments**

- ``Y_b`` is SPD for any ``\\alpha`` if ``X_b`` is SPD, since ``c>c_{min}>0``.
- ``\\textrm{softexp}`` is strictly increasing, with ``c\\to c_{min}`` as ``\\alpha\\to-\\infty``. As ``\\kappa`` grows it tends to
  ``c_{min}+(1-c_{min})\\max(\\alpha,0)``, that is, a smooth rectifier with floor ``c_{min}``: for ``\\alpha>0`` the scalar ``c`` is
  approximately ``\\alpha`` and the layer starts at ``c=1``.
- The layer multiplies all the eigenvalues by ``c``. The eigenvectors and the condition number are unchanged, and
  the layer is equivariant to orthogonal congruence: ``f(UX_bU^T)=Uf(X_b)U^T`` for ``U`` orthogonal.
- Cost is ``O(n^2)`` per matrix and the layer is memory-bound. The pullback stores nothing but ``c``.
- `type` must match the element type of the input.
- If `threaded` is `true`, the loop over the matrices of the batch is multithreaded in both the forward pass and the
  pullback; this is worthwhile only for large batches. The result does not depend on it.

!!! details "Backpropagation"

    In this section ``X`` and ``Y`` denote single matrices.
    Let ``\\bar{Y}`` be the gradient with respect to the output ``Y``. For each matrix of the batch:

    1. Gradient with respect to the input:

    ``\\bar{X} = c\\,\\bar{Y}``

    2. Gradient with respect to ``c``, which is shared by all matrices of the batch and therefore summed across the batch,
    where ``\\langle A,B\\rangle=\\textrm{tr}(A^TB)=\\sum_{ij}A_{ij}B_{ij}`` is the Frobenius inner product:

    ``\\bar{c}=\\sum_{\\textrm{batch}}\\langle\\bar{Y},X\\rangle``

    3. Through the parametrization ``c=\\textrm{softexp}(\\alpha)``:

    ``\\bar{\\alpha}=\\bar{c}\\;\\textrm{softexp}'(\\alpha),\\qquad \\textrm{softexp}'(\\alpha)=(1-c_{min})\\,\\dfrac{\\kappa\\,\\sigma(\\kappa\\alpha)}{\\textrm{softplus}(\\kappa)}``

    where ``\\sigma`` is the sigmoid.

    The fields `curvature`, `c_min` and `threaded` are not differentiable.

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
function NorScal(; type::Type{<:AbstractFloat} = Float64,
                   curvature::Real = 6,
                   c_min::Real = 1e-4,
                   threaded::Bool = false)

    κ = type(curvature)
    ϵ = type(c_min)

    κ > zero(type) ||
        throw(ArgumentError("NorScal: `curvature` must be positive"))
    (zero(type) < ϵ < one(type)) ||
        throw(ArgumentError("NorScal: `c_min` must be in the interval (0, 1)"))

    return NorScal(ones(type, 1), κ, ϵ, threaded)
end

# ------------------------------------------------------------------
#  Return the learnable(s) actually applied by the layer
# ------------------------------------------------------------------
learnable(l::NorScal) = (c = softexp.(l.c_raw; ϵ = l.c_min, c = l.curvature),)

# ------------------------------------------------------------------
#  Return the in and out dimension as a tuple or string "agnostic"
#  if the layer is dimension-agnostic
# ------------------------------------------------------------------
dims(l::NorScal) = "agnostic"

# ------------------------------------------------------------------
#  Return the number of parameters learnt by the layer
# ------------------------------------------------------------------
parameters(l::NorScal) = 1

# ------------------------------------------------------------------
#  Forward pass
#  The corresponding backprop rule is implemented below via
#  ChainRulesCore.rrule
# ------------------------------------------------------------------
(l::NorScal)(X::AbstractArray{T,3}) where {T<:AbstractFloat} =
    norscal_batch(X, l.c_raw, l.curvature, l.c_min, l.threaded)

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::NorScal{T}) where {T} =
    print(io, "NorScal{$T} layer with a domain-agnostic positive scalar")


# ------------------------------------------------------------------
#  Forward of the k-th matrix of the batch: Y_k = c X_k, written in
#  place in the slice k of Y. Different k touch disjoint memory, so
#  it is safe to call it from several threads.
# ------------------------------------------------------------------
function _norscal_forward_sample!(Y, X, c, k::Int)
    @views Y[:,:,k] .= c .* X[:,:,k]
    return nothing
end

# ------------------------------------------------------------------
#  Batched forward pass, given the applied scalar c. If threaded is
#  true the loop over the batch is multithreaded; otherwise a single
#  fused broadcast is used.
# ------------------------------------------------------------------
function _norscal_forward_batch(X::AbstractArray{T,3}, c::T,
                                threaded::Bool) where {T<:AbstractFloat}

    threaded || return c .* X

    Y = similar(X)
    Threads.@threads for k in axes(X, 3)
        _norscal_forward_sample!(Y, X, c, k)
    end
    return Y
end

# ------------------------------------------------------------------
#  Pullback of the k-th matrix of the batch. It writes X̄ in the
#  slice k and the contribution ⟨Ȳ, X⟩ to c̄ in the position k of
#  c̄v. Different k touch disjoint memory, so it is safe to call it
#  from several threads.
# ------------------------------------------------------------------
function _norscal_pullback_sample!(X̄, c̄v, X, Ȳ, c, k::Int)

    Yk = @view Ȳ[:,:,k]
    @views X̄[:,:,k] .= c .* Yk
    c̄v[k] = dot(Yk, @view(X[:,:,k]))

    return nothing
end

# ------------------------------------------------------------------
#  Public batched forward function, with custom ChainRules adjoint
# ------------------------------------------------------------------
function norscal_batch(X::AbstractArray{T,3}, c_raw::AbstractVector{T},
                       curvature::T, c_min::T, threaded::Bool) where {T<:AbstractFloat}

    c = softexp(c_raw[1]; ϵ = c_min, c = curvature)
    return _norscal_forward_batch(X, c, threaded)
end

function ChainRulesCore.rrule(::typeof(norscal_batch),
                              X::AbstractArray{T,3},
                              c_raw::AbstractVector{T},
                              curvature::T,
                              c_min::T,
                              threaded::Bool) where {T<:AbstractFloat}

    α = c_raw[1]
    c = softexp(α; ϵ = c_min, c = curvature)
    Y = _norscal_forward_batch(X, c, threaded)
    B = size(X, 3)

    function norscal_batch_pullback(ΔY)
        Ȳ = ChainRulesCore.unthunk(ΔY)

        if threaded
            X̄  = similar(X)
            c̄v = zeros(T, B)       # per-matrix contributions, summed afterwards
            Threads.@threads for k in 1:B
                _norscal_pullback_sample!(X̄, c̄v, X, Ȳ, c, k)
            end
            c̄ = sum(c̄v)
        else
            X̄ = c .* Ȳ
            c̄ = dot(Ȳ, X)
        end

        # --- through c = softexp(α)
        ᾱ = c̄ * softexp′(α; ϵ = c_min, c = curvature)

        return NoTangent(), X̄, [ᾱ], NoTangent(), NoTangent(), NoTangent()
    end

    return Y, norscal_batch_pullback 
end