#=
```julia
abstract type Layer end
```
Common ancestor type to all layers
=#
abstract type Layer end

abstract type DomainAgnosticLayer <: Layer end 

abstract type DomainAwareLayer <: Layer end 

abstract type DomainInvariantLayer <: Layer end

# ------------------------------------------------------------------
# Include several files at once
# ------------------------------------------------------------------
includes(dir, prefix, files...) = 
    for f in files 
        include(dir*"/"*f*".jl") 
        isempty(prefix) || include(dir*"/"*prefix*f*".jl") 
    end

# ------------------------------------------------------------------
#  Inverse of softplus, used to initialize the raw parameters
# ------------------------------------------------------------------
_isoftplus(y::T) where {T<:AbstractFloat} = log(expm1(y))

# ------------------------------------------------------------------
#  Return a vector of ndomains elements of type T from the argument x
#  of the constructor of a domain-aware layer: a vector is checked
#  for its length and converted, a single real is repeated for all the
#  domains. Shared by all the domain-aware layers.
# ------------------------------------------------------------------
function _da_expand(x, ndomains::Int, ::Type{T}, layer::AbstractString,
                    name::AbstractString) where {T<:AbstractFloat}

    if x isa AbstractVector
        length(x) == ndomains ||
            throw(ArgumentError("$layer: the vector `$name` has $(length(x)) elements but `ndomains` is $ndomains"))
        return T[T(v) for v in x]
    else
        return fill(T(x), ndomains)
    end
end

# ------------------------------------------------------------------
#  Return a vector with one initialization per domain: a vector
#  argument is checked for its length, a single symbol or matrix
#  is repeated for all the domains
# ------------------------------------------------------------------
function _da_inits(init, ndomains::Int)

    if init isa AbstractVector
        length(init) == ndomains ||
            throw(ArgumentError("DA_BiMap: the vector `init` has $(length(init)) elements but `ndomains` is $ndomains"))
        return Any[init[d] for d in 1:ndomains]
    else
        return Any[init for _ in 1:ndomains]
    end
end

# ------------------------------------------------------------------
# Relative matrix mean square error and squared norm deviancy
# ------------------------------------------------------------------
#relmse(X, Y) = sum(abs2, X-Y) / ((sum(abs2, X)+sum(abs2, Y))/2) #||X-Y||²/((||X||²+||Y||²)/2)
#relmse(X) = sum(abs2, X'*X - I) / size(X, 2) # ||X'X-I||²/||I||²


# exported to be used by Documenter.jl to
# - extract the julia code blocks from example markdown file given ad `mdfile` (with extension .md)
# - print the code in a @example block in the tutorials file
# this allow the user to copy the whole example code
function parseExample(folder::String, mdfile::String)
    # Construct path
    path = joinpath(
        abspath(@__DIR__, ".."),
        "docs", "src", 
        folder, mdfile
    )

    isfile(path) || throw(ArgumentError(
        "Function parseExample: File not found: $path. Please check the spelling."))

    # Read raw markdown
    text = read(path, String)

    # Regex: ```julia ... ```
    julia_fence = r"```julia\s*(?s)(.*?)```"

    blocks = String[]
    block_separator_added = false
    
    for m in eachmatch(julia_fence, text)
        # Get raw code content and normalize line endings
        raw_code = m.captures[1]
        lines = split(replace(raw_code, "\r\n" => "\n"), "\n", keepempty=false)
        
        # Add separator if this is not the first block
        if !isempty(blocks) && !block_separator_added
            push!(blocks, "")  # blank line
            block_separator_added = true
        end
        
        # Preserve ALL original whitespace - just split by lines
        for line in lines
            push!(blocks, line * "\n")
        end
        
        block_separator_added = false  # reset for next block
    end

    for block in blocks
        isempty(block) ? println() : print(block)
    end
    return nothing
end

