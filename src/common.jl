# ------------------------------------------------------------------
#  Return the in and out dimension as a vector of tuples or 
#  string "agnostic" if the layer is dimension-agnostic 
# ------------------------------------------------------------------
"""
```julia
function dims(layer::Layer)
```

Return the input and output dimension of a `layer` (see [Layer](@ref "Types")) as a 2-tuple.

If the layer is [domain-invariant](@ref "SPD Layers"), return string "agnostic"

!!! details "Examples"

    ```julia
    using FluxSPDLayers

    spd_layers=(b=BiMap(10 => 5), r=ReEig(), i=LogEig());
    #=  Or,
        spd_layers=(BiMap(10 => 5), ReEig(), LogEig());
        Or,
        using Flux
        spd_layers=Chain(BiMap(10 => 5), ReEig(), LogEig());
    =#

    for l in spd_layers println(dims(l)) end
    ```
    *Output you will see:*
    ```REPL
    (10, 5)
    agnostic
    agnostic
    ```
"""
dims(l::T) where T<:DomainAwareLayer = [dims(d) for d ∈ l.domains]

# ------------------------------------------------------------------
#   Return the number of parameters learnt by the layer
# ------------------------------------------------------------------
"""
```julia
function parameters(layer::Layer)
```

Return the number of parameters learnt by `layer` (see [Layer](@ref "Types")) as an integer.

This is `0` if `layer` is a [domain-invariant](@ref "SPD Layers") layer.

!!! details "Examples"

    ```julia
    using FluxSPDlayers

    ndomains = 10

    spd_layers = (
        DA_BiMap(ndomains, 10 => 5),
        Stanh(),
        BiMap(5 => 2),
        LogEig(robust=true, ϵ=1e-3)
    );

    for layer in spd_layers 
        println("Parameters: ", parameters(layer), "; ", layer) 
    end

    println("Total number of parameters: ", sum(parameters(l) for l in spd_layers))

    # The same work for a named tuple or a Flux.Chain.
    ```

    *Output you will see:*
    ```REPL
    Parameters: 500; DA_BiMap{Float64} domain-aware layer with 10 BiMap components
    Parameters: 3; Stanh layer (target=scaled I, w=0.0, b=-4.595, α(u=0)=0.01, a=0.1)
    Parameters: 10; BiMap layer (ALCP: T=1.5, τ=1, θ=1) with matrix U on Stiefel (5, 2)
    Parameters: 0; LogEig layer (robust=true, ϵ=0.001)

    Total number of parameters: 513
    ```
"""
parameters(l::T) where T<:DomainAwareLayer = sum(parameters(d) for d ∈ l.domains)


# ------------------------------------------------------------------
# Return the learnable(s) actually applied by the layer
# ------------------------------------------------------------------
"""
```julia
function learnable(layer::Layer)
```

Return the parameters learnt by `layer` as a named tuple, `nothing` if the layer is [domain-invariant](@ref "SPD Layers").

Whatever parametrization is used by the layer, return the parametrized variables.

!!! tip "Exemplification"
    For example, the layer [`NorMat`](@ref) learns an SPD matrix ``G`` so as to transform all SPD matrices ``X_b``
    in the batch as ``Y_b = G X_b G``. The layer is parametrized as ``G = \\exp\\Big(\\dfrac{M+M^T}{2}\\Big)``; 
    the layer learns ``M``, but `learnable` returns ``G``. Note that parametrizations are available as fields of the layer;
    for instance, if `layer` is a `NorMat` layer, then `layer.M` returns the matrix ``M``. 

!!! details "Examples"

    ```julia
    using FluxSPDlayers

    spd_layers=(b=BiMap(3 => 2), w=LedWol(), l=LogEig());

    # Return the orthonormal 3x2 matrix of the BiMap, named U, in a named tuple
    # As there has been no training, this is the initialization
    learnable(spd_layers.b) 

    # Equivalently
    learnable(spd_layers[1])

    # collect the learnables for all domain-agnostic layers
    params = [learnable(l) for l ∈ spd_layers if l isa DomainAgnosticLayer]
    ```

    *Output you will see for the line `params = ...:*
    ```REPL
    2-element Vector{NamedTuple}:
    (U = [0.6862519942797523 -0.7114711630858024; 0.06144319809998966 0.26385974555851655; -0.7247640538508437 -0.6512962603693735],)
    (w = [0.0], b = [-4.59511985013459])
    ```
"""
learnable(l::T) where T<:DomainAwareLayer = [learnable(d) for d ∈ l.domains]


# Helper fixing the problem of code crushing beginning 2026
"""
```julia
function forward(layer::Layer, x, d)
function forward(layers::Union{Tuple, NamedTuple, Flux.Chain}, x, d)
```

Apply the forward pass through a specific `layer` ‒ see [Layer](@ref "Types") ‒ or through a sequence `layers`
given as a tuple, a named tuple or a [Flux.Chain](https://fluxml.ai/Flux.jl/stable/reference/models/layers/#Flux.Chain).

This is useful when a model is encapsulated in a `Struct` ‒ see [DASPnet example](@ref "DASPnet example").
"""
forward(layer::DomainAgnosticLayer, x, d) = layer(x)
forward(layer::DomainInvariantLayer, x, d) = layer(x)
forward(layer::DomainAwareLayer, x, d) = layer(x, d)

# return the forward pass of x through all SPD layers, executed one after the other
# Avoid creating a copy (directly compute the forward pass through the first layer,
# as all networks have at least one SPD layer, even if it is just the identity.
# It works as such for layers a Flux.Chain object.
function forward(layers, x, d)
    x_curr = forward(layers[1], x, d)
    for l ∈ 2:length(layers) #    if length(layers)>1
        x_curr = forward(layers[l], x_curr, d)
    end
    return x_curr
end

"""
```julia
isstiefel(layer::Layer)
```

Return true if the original parameters of `layer` live onto the Stiefel manifold, false otherwise.
Currently, such layers are [`BiMap`](@ref) and [`DA_BiMap`](@ref).

Return false if `layer` is not a [Layer](@ref "Types") type.

"""
isstiefel(l::L) where L<:Layer = l isa BiMap || l isa DA_BiMap
isstiefel(l) = false


recenter_stiefel!(layers::Union{Tuple, NamedTuple}) = 
    foreach(l -> isstiefel(l) && recenter_stiefel!(l), layers)
   
recenter_stiefel!(layer) = nothing

# Export recset_stiefel! from Flux extension (FluxSPDlayersFluxExt)
"""
```julia
function recset_stiefel!(net, opt_state)
```

!!! tip
    This function is not needed in general as it is called by [`alcp!`](@ref) and [`update_alcp!`](@ref). It can be useful only 
    to force a restart after loading a checkpoint or after changing the learning rate.

Performs [`recenter_stiefel!`](@ref) and also reset the optimiser for the
`.A` and `.B` field of any [`BiMap`](@ref) layer in model `net`.
It applies as well to all BiMap layers in any [`DA_BiMap`](@ref) layer in the model.

It has effect only on the [`BiMap`](@ref) and [`DA_BiMap`](@ref) layers
constructed with keyword `optim=:trivialization` (default). 

See [SPDnet example](@ref "SPDnet example") and [DASPnet example](@ref "DASPnet example").
"""
function recset_stiefel! end          
recset_stiefel!(m, st) = nothing      # fallback: layers with no BiMap (moved here from the extension)


# Export update_alcp! from Flux extension (FluxSPDlayersFluxExt)
"""
```julia
function update_alcp!(tree, model, gradient; 
    alcp::Bool = true, 
    domain::Union{Nothing, Integer, AbstractVector{<:Integer}} = nothing)
```

Wrapper of Flux.jl [update!](https://fluxml.ai/Flux.jl/stable/reference/training/reference/#Optimisers.update!)
including a call to [`alcp!`](@ref) with argument `domain`.
If `alcp=false` is passed, it amounts to a standard call to `Flux.update!`.

The inclusion of a call to `alcp!` has effect only on the [`BiMap`](@ref) and [`DA_BiMap`](@ref) layers
constructed with keyword `optim=:trivialization` (default). 

!!! tip
    Replacing the calls to `Flux.update!` by calls to this function is the simplest way to automatically apply 
    the **Adaptive Localized Cayley Parametrization** (ALCP) strategy [kume2024](@cite)
    for all layers in `model` optimizing parameters on the Stiefel manifold.
    The `domain` argument allows to apply the ALCP to a specific domain only, a subset of domains only
    or to all of them ‒ see [`alcp!`](@ref).

!!! warning
    The call to `Flux.update!` applies the optimiser to every leaf for which the gradient tree has an entry.
    If the `domain` argument is a specific domain (an integer) or a subset of domains (a vector of integers),
    it is assumed that the other domains have not received a gradient, that is, that no forward pass
    has been executed for them. 

!!! details "Examples"

    For domain-agnostic models:    

    ```julia
    using Flux, Zygote, SPDLayers

    l, grads = Flux.withgradient(m -> loss(m, x, y), net) 
    update_alcp!(opt_state, net, grads[1])      
    ```

    For domain-aware models:    

    ```julia
    using Flux, Zygote, SPDLayers

    # training of domain d
    l, grads = Flux.withgradient(model -> loss(model, x, y, d), net) 
    update_alcp!(opt_state, net, grads[1]; domain=d)        
    ```

See [SPDnet example](@ref "SPDnet") ─ [DASPnet example](@ref "DASPnet")
"""
function update_alcp! end
