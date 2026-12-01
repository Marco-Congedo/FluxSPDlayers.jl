# ==============================================================
#   Identity (Do-Nothing) Layer:
#
#   Y = X,
#
#   where X ∈ ℝⁿˣⁿ is the input SPD matrix.
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - Nov 2025
# ==============================================================

# ------------------------------------------------------------------
#  Layer definition
# ------------------------------------------------------------------
struct IdEig <: DomainInvariantLayer
    threaded :: Bool    # multithread over the batch dimension (no effect for this layer)
end

# ------------------------------------------------------------------
#  Constructor
# ------------------------------------------------------------------
"""
```julia
IdEig(; type::Type{<:AbstractFloat} = Float64,
        threaded::Bool = false)
```

Identity (do-nothing) layer for SPD matrices. It returns its input unchanged. It is used to test a network
featuring only the head, when at least one layer needs to be included in the SPD block of an SPDnet-like architecture.
It is a fixed transformation: the layer does not learn any parameter. 

The layer is dimension-preserving and [domain-invariant](@ref "SPD Layers").

**Forward**

``Y_b = X_b``

where ``X_b`` is an SPD matrix of the input batch, ``Y_b`` is the corresponding output, which is identical to the input.

**Arguments**

None. 

**Optional Keyword Arguments**
- `type`: the floating-point number type of the input. The layer has no parameters, hence this argument has no effect and it is accepted for consistency with the other layers. Default = Float64.
- `threaded`: if `true`, run some operations in multi-threading mode. The layer performs no operation, hence this argument has no effect and it is accepted for consistency with the other layers. Default = false.

!!! details "Constructed Structure"

    Construct structure

    ```julia
    struct IdEig <: DomainInvariantLayer
        threaded :: Bool    # multithread over the batch dimension (no effect for this layer)
    end
    ```

**Parametrization** None. 

**Comments**

- ``Y`` is SPD if ``X`` is SPD.
- The output is the input array itself, not a copy: no memory is allocated and the cost is ``O(1)``. As a consequence,
  modifying the output in place also modifies the input.
- No custom backpropagation rule is needed, since automatic differentiation handles the identity natively.

!!! details "Backpropagation"
    **Backpropagation**

    In this section ``X`` and ``Y`` denote single matrices. Let ``\\bar{Y}`` be the gradient with respect to the output ``Y``. Since ``Y=X``,

    ``\\bar{X} = \\bar{Y}``

    The field `threaded` is not differentiable.

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
IdEig(; type::Type{<:AbstractFloat} = Float64,
        threaded::Bool = false) = IdEig(threaded)

# ------------------------------------------------------------------
#  Return the learnable(s) actually applied by the layer
# ------------------------------------------------------------------
learnable(l::IdEig) = nothing

# ------------------------------------------------------------------
#  Return the in and out dimension as a tuple or string "agnostic"
#  if the layer is dimension-agnostic
# ------------------------------------------------------------------
dims(l::IdEig) = "agnostic"

# ------------------------------------------------------------------
#   Return the number of parameters learnt by the layer
# ------------------------------------------------------------------
parameters(l::IdEig) = 0

# ------------------------------------------------------------------
#  Forward pass (no operation: the input is returned as is)
# ------------------------------------------------------------------
(l::IdEig)(X::AbstractArray{T,3}) where {T<:AbstractFloat} = X

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::IdEig) =
    print(io, "IdEig layer: identity (no operation), no learnable parameters")