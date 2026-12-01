# =====================================================================
#  Macro to create blocks of SPD layers
#  Also performs runtime dimension checker
# =====================================================================

# ------------------------------------------------------------------
#  check_dims(layers...)
#
#  Checks compatibility of consecutive SPD layers.
#
#  dims(layer) must return one of:
#    "agnostic"                           the layer keeps the input dimension
#    (din, dout)                          single-domain layer
#    [(din1,dout1), (din2,dout2), ...]    multi-domain layer
#
#  Each domain of a multi-domain layer may also be "agnostic".
#
#  It also warns if a Stanh or DA_Stanh layer is neither followed by
#  a FlattenSPD layer nor in the last position.
# ------------------------------------------------------------------
function check_dims(layers...)

    isempty(layers) && return nothing

    nlayers    = length(layers)
    prev_out   = nothing
    prev_layer = nothing

    # --------------------------------------------------------------
    #  Normalize the output of dims. Always returns the input and the
    #  output dimension, which are vectors for multi-domain layers.
    # --------------------------------------------------------------
    function normalize_dims(d, previous_out)

        if d == "agnostic"                       # single-domain agnostic
            return previous_out, previous_out

        elseif d isa Tuple                       # single-domain explicit
            return d[1], d[2]

        elseif d isa AbstractVector              # multi-domain
            input_dims  = Any[]
            output_dims = Any[]

            for (k, domain) in enumerate(d)
                if domain == "agnostic"
                    push!(input_dims, previous_out[k])
                    push!(output_dims, previous_out[k])
                elseif domain isa Tuple
                    push!(input_dims, domain[1])
                    push!(output_dims, domain[2])
                else
                    error("""
                    Unsupported multi-domain dims specification:

                    domain $k = $(repr(domain))

                    Expected "agnostic" or (din,dout)
                    """)
                end
            end

            return input_dims, output_dims

        else
            error("""
            dims returned an unsupported object.

            Got: $(repr(d))

            Expected "agnostic", (din,dout) or [(din,dout), ...]
            """)
        end
    end

    # --------------------------------------------------------------
    #  Throw a mismatch error between layerA and layerB
    # --------------------------------------------------------------
    mismatch(layerA, layerB, detail, previous, current) =
        error("""
        SPDblock dimension mismatch

        Between

            $(nameof(typeof(layerA)))

        and

            $(nameof(typeof(layerB)))

        $detail
        Previous output = $(repr(previous))
        Current input   = $(repr(current))
        """)

    # --------------------------------------------------------------
    #  Compare the output dimension of the previous layer with the
    #  input dimension of the current layer
    # --------------------------------------------------------------
    function check_connection(previous, current, layerA, layerB)

        pvec = previous isa AbstractVector
        cvec = current  isa AbstractVector

        if !pvec && !cvec                        # scalar -> scalar
            previous != current &&
                mismatch(layerA, layerB, "", previous, current)

        elseif pvec && cvec                      # vector -> vector
            length(previous) != length(current) &&
                mismatch(layerA, layerB, "Different number of domains.\n",
                         previous, current)
            for k in eachindex(previous)
                previous[k] != current[k] &&
                    mismatch(layerA, layerB, "Domain $k differs.\n",
                             previous[k], current[k])
            end

        elseif !pvec && cvec                     # scalar -> vector
            for k in eachindex(current)
                previous != current[k] &&
                    mismatch(layerA, layerB,
                             "Scalar output cannot feed domain $k.\n",
                             previous, current[k])
            end

        else                                     # vector -> scalar
            for k in eachindex(previous)
                previous[k] != current &&
                    mismatch(layerA, layerB,
                             "Domain $k cannot collapse to scalar.\n",
                             previous[k], current)
            end
        end

        return nothing
    end

    # --------------------------------------------------------------
    #  Main loop
    # --------------------------------------------------------------
    for (i, layer) in enumerate(layers)

        T = typeof(layer)

        # Stanh / DA_Stanh must be followed by FlattenSPD or be in the
        # last position, otherwise warn. The || is lazy: if the next
        # layer is FlattenSPD the position is not tested. This check
        # comes first because the dims test below may `continue`.
        if nameof(T) in (:Stanh, :DA_Stanh)
            followed_by_flatten = i < nlayers &&
                                  nameof(typeof(layers[i+1])) == :FlattenSPD
            (followed_by_flatten || i == nlayers) ||
                @warn "The $(nameof(T)) layer (position $i) is not followed by a FlattenSPD layer or it is not in the last position; this may cause an error in ensuing computations"
        end

        # Check dims existence
        if !hasmethod(dims, Tuple{T})
            @warn "No dims(::$(nameof(T))) method has been declared. Dimension compatibility cannot be checked for this layer."
            prev_layer = layer
            prev_out   = nothing
            continue
        end

        din, dout = normalize_dims(dims(layer), prev_out)

        # Check connection with previous layer
        (i > 1 && prev_out !== nothing) &&
            check_connection(prev_out, din, prev_layer, layer)

        prev_out   = dout
        prev_layer = layer
    end

    return nothing
end

# =====================================================================
#  Macro
# =====================================================================

"""
    @SPDblock layer1 layer2 ...
    @SPDblock layer1 → layer2 → ...

Build a NamedTuple of SPD layers while checking the compatibility of
their input and output dimensions using [`dims`](@ref).

For building a block of SPD layers, this is equivalent to using Flux.Chain, 
but includes a check of the dimensions.
It also warns if a [`Stanh`](@ref) or [`DA_Stanh`](@ref) layer is neither followed
by a [`FlattenSPD`](@ref) layer nor in the last position.

**Examples**

```julia
using FluxSPDlayers

spd_layers = @SPDblock  BiMap(32 => 16) → ChoAct() → LogEig(; robust=false)

# or

spd_layers = @SPDblock  BiMap(32 => 16) ChoAct() LogEig(; robust=false)

ndomains = 10
spd_layers = @SPDblock  DA_BiMap(ndomains, 32, 16) →
                        DA_ChoAct(ndomains) →
                        BiMap(16, 8) →
                        LogEig(; robust=true, ϵ=1e-4)

# or

spd_layers = @SPDblock  DA_BiMap(ndomains, 32, 16)
                        DA_ChoAct(ndomains)
                        BiMap(16, 8)
                        LogEig(; robust=true, ϵ=1e-4)

# This throws an error as the input dimension of the second layer is 
# not equal to the output dimension of the first:
spd_layers = @SPDblock  BiMap(32 => 16) → BiDMap(15)                         
```
"""
macro SPDblock(args...)

    # --------------------------------------------------------------
    #  Flatten expressions separated by →
    # --------------------------------------------------------------
    layers = Any[]

    function collect_layers(ex)
        if ex isa Expr && ex.head == :call && ex.args[1] === Symbol("→")
            foreach(collect_layers, ex.args[2:end])
        else
            push!(layers, ex)
        end
    end

    foreach(collect_layers, args)

    # --------------------------------------------------------------
    #  Create temporary variables
    # --------------------------------------------------------------
    tmpvars = [gensym(:layer) for _ in layers]
    assigns = Expr[]

    for (v, ex) in zip(tmpvars, layers)
        ex isa Expr && ex.head == :call ||
            error("@SPDblock expects constructor calls.")
        push!(assigns, :($v = $(esc(ex))))
    end

    # --------------------------------------------------------------
    #  NamedTuple fields, named after the lowercase constructor name
    #  followed by a counter (e.g. bimap1, choact1, bimap2)
    # --------------------------------------------------------------
    counts = Dict{String,Int}()
    fields = Expr[]

    for (v, ex) in zip(tmpvars, layers)

        ctor = ex.args[1]

        ctorname =
            ctor isa Symbol ? String(ctor) :
            ctor isa Expr && ctor.head == :. ? String(ctor.args[end]) :
            error("Cannot determine constructor name from $ctor")

        base = lowercase(ctorname)
        n    = get(counts, base, 0) + 1
        counts[base] = n

        push!(fields, Expr(:kw, Symbol(base * string(n)), v))
    end

    # --------------------------------------------------------------
    #  Expansion
    # --------------------------------------------------------------
    return quote
        $(assigns...)
        check_dims($(tmpvars...))
        (; $(fields...))
    end
end