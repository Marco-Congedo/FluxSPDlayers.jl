# ==============================================================
#   Element-wise (Hadamard) Hyperbolic Cosine Activation:
#
#   Y = cosh ∘ X,
#
#   where X ∈ ℝⁿˣⁿ is the input SPD matrix and ∘ denotes the
#   element-wise (Hadamard) composition.
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - July 2026
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct CoshAct <: DomainInvariantLayer
    threaded :: Bool    # multithread over the batch dimension
end


# ------------------------------------------------------------------
#  Constructor
# ------------------------------------------------------------------
"""
```julia
CoshAct(; type::Type{<:AbstractFloat} = Float64,
          threaded::Bool = false)
```

Element-wise (Hadamard) hyperbolic cosine activation for SPD matrices [dosSantos2026](@cite).
It is a fixed non-linear transformation: the layer does not learn any parameter. It is dimension-agnostic
and it preserves the order of the input matrices.

The layer is dimension-preserving and [domain-invariant](@ref "SPD Layers").

**Forward**

``Y_b = \\cosh\\circ X_b``

where ``X_b`` is an SPD matrix of the input batch, ``Y_b`` is the corresponding output and ``\\circ`` denotes the
element-wise (Hadamard) composition, that is, ``Y_{b,ij} = \\cosh(X_{b,ij})``. The operation is applied to each matrix of the batch.

**Arguments**

None. 

**Optional Keyword Arguments**
- `type`: the floating-point number type of the input. The layer has no parameters, hence this argument has no effect and it is accepted for consistency with the other layers. Default = Float64.
- `threaded`: if `true`, run some operations in multi-threading mode. Default = false.

!!! details "Constructed Structure"

    ```julia
    struct CoshAct <: DomainInvariantLayer
        threaded :: Bool    # multithread over the batch dimension
    end
    ```

**Parametrization** None. 

**Comments**

- ``Y_b`` is SPD if ``X_b`` is SPD. Since ``\\cosh(x)=\\sum_{k\\geq 0}x^{2k}/(2k)!``, we have
  ``Y = J + \\tfrac{1}{2!}X^{\\circ 2} + \\tfrac{1}{4!}X^{\\circ 4} + \\cdots``, where ``J`` is the all-ones matrix (positive
  semi-definite) and ``X^{\\circ m}`` is the ``m``-th Hadamard power of ``X``, which is positive definite by the Schur
  product theorem [dosSantos2026](@cite).
- ``\\cosh`` grows exponentially, so the layer overflows if some element of ``X_b`` is large in absolute value
  (about 710 for Float64 and 89 for Float32). All elements of ``Y_b`` are greater than or equal to 1.
- The operation is element-wise, hence it is cheap and memory-bound. If `threaded` is `true`, the loop over the
  matrices of the batch is multithreaded in both the forward pass and the pullback; this is worthwhile only for large
  batches. The result does not depend on it.

!!! details "Backpropagation"

    In this section ``X`` and ``Y`` denote single matrices. Let ``\\bar{Y}`` be the gradient with respect to the output ``Y``. By the chain rule, since
    ``\\dfrac{d}{dx}\\cosh(x)=\\sinh(x)``:

    ``\\bar{X}_{ij} = \\bar{Y}_{ij}\\,\\sinh(X_{ij})``

    that is,

    ``\\bar{X} = \\bar{Y}\\odot\\sinh\\circ X``

    where ``\\odot`` denotes the Hadamard product. The field `threaded` is not differentiable.

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
CoshAct(; type::Type{<:AbstractFloat} = Float64,
          threaded::Bool = false) = CoshAct(threaded)

# ------------------------------------------------------------------
#   Return the learnable(s) actually applied by the layer
# ------------------------------------------------------------------
learnable(l::CoshAct) = nothing

# ------------------------------------------------------------------
#  Return the in and out dimension as a tuple or string "agnostic"
#  if the layer is dimension-agnostic
# ------------------------------------------------------------------
dims(l::CoshAct) = "agnostic"

# ------------------------------------------------------------------
#   Return the number of parameters learnt by the layer
# ------------------------------------------------------------------
parameters(l::CoshAct) = 0

# ------------------------------------------------------------------
#  Forward pass
#  The corresponding backprop rule is implemented below via
#  ChainRulesCore.rrule
# ------------------------------------------------------------------
(l::CoshAct)(X::AbstractArray{T,3}) where {T<:AbstractFloat} =
    coshact_batch(X, l.threaded)

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::CoshAct) =
    print(io, "CoshAct layer: element-wise hyperbolic cosine activation, no learnable parameters")


# ------------------------------------------------------------------
#  Forward of the k-th matrix of the batch, written in place in the
#  slice k of Y. Different k touch disjoint memory, so it is safe to
#  call it from several threads.
# ------------------------------------------------------------------
function _coshact_forward_sample!(Y, X, k::Int)
    @views Y[:,:,k] .= cosh.(X[:,:,k])
    return nothing
end

# ------------------------------------------------------------------
#  Pullback of the k-th matrix of the batch, written in place in the
#  slice k of X̄. Same thread-safety as above.
# ------------------------------------------------------------------
function _coshact_pullback_sample!(X̄, X, Ȳ, k::Int)
    @views X̄[:,:,k] .= Ȳ[:,:,k] .* sinh.(X[:,:,k])
    return nothing
end

# ------------------------------------------------------------------
#  Public batched forward function, with custom ChainRules adjoint.
#  If threaded is true the loop over the batch is multithreaded.
# ------------------------------------------------------------------
function coshact_batch(X::AbstractArray{T,3}, threaded::Bool) where {T<:AbstractFloat}

    threaded || return cosh.(X)

    Y = similar(X)
    Threads.@threads for k in axes(X, 3)
        _coshact_forward_sample!(Y, X, k)
    end
    return Y
end

function ChainRulesCore.rrule(::typeof(coshact_batch),
                              X::AbstractArray{T,3},
                              threaded::Bool) where {T<:AbstractFloat}

    Y = coshact_batch(X, threaded)

    function coshact_batch_pullback(ΔY)
        Ȳ = ChainRulesCore.unthunk(ΔY)

        # ∂L/∂X = ∂L/∂Y ⊙ sinh ∘ X
        if threaded
            X̄ = similar(X)
            Threads.@threads for k in axes(X, 3)
                _coshact_pullback_sample!(X̄, X, Ȳ, k)
            end
        else
            X̄ = Ȳ .* sinh.(X)
        end

        return NoTangent(), X̄, NoTangent()
    end

    return Y, coshact_batch_pullback
end