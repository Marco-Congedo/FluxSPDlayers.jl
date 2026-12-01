## Examples

| Architecture  | Description | Domain-Aware |
|:--------------|:-----------:|:-----------:|
| **[SPDnet](@ref)** | The prototype of all SPD networks | No  | 
| **[DASPnet](@ref)** | The prototype of a domain-aware SPD network | Yes | 

---

### SPDnet 

See the [example code](@ref "SPDnet example").

The prototypical **SPDnet** [huang2017](@cite) is composed of five layers, three of which are SPD:
- [`BiMap`](@ref): orthonormal bilinear map (dimensionality reduction, noise reduction)
- [`ReEig`](@ref): spectral ReLU (eigenvalue floor, non-linear activation)
- [`LogEig`](@ref): tangent space mapping at the Identity (linearization, eigenvalue squashing)
- [`FlattenSPD`](@ref): flattening of the lower triangle 
- [Dense](https://fluxml.ai/Flux.jl/stable/reference/models/layers/#Flux.Dense): fully-connected

*SPDnet architecture*
![SPDnet Architecture](assets/Fig_SPDnet.png)

---

### DASPnet 

See the [example code](@ref "DASPnet example").

The prototypical **DASPnet** is composed of seven layers, five of which are SPD:
- [`DA_BiMap`](@ref): domain-aware orthonormal bilinear map (dimensionality reduction, noise reduction)
- [`ReEig`](@ref): spectral ReLU (eigenvalue floor, non-linear activation)
- [`BiMap`](@ref): shared orthonormal bilinear map (dimensionality reduction, noise reduction)
- [`ReEig`](@ref): spectral ReLU (eigenvalue floor, non-linear activation)
- [`LogEig`](@ref): tangent space mapping at the identity (linearization, eigenvalue squashing)
- [`FlattenSPD`](@ref): flattening of the lower triangle 
- [Dense](https://fluxml.ai/Flux.jl/stable/reference/models/layers/#Flux.Dense): fully-connected

*DASPnet architecture*
![DASPnet Architecture](assets/Fig_DASPnet.png)
