# API

!!! tip
    To browse layers, scroll the [tables](@ref "Domain-agnostic and Domain-invariant") and use the links there. 
    From within the documentation of a layer, use links [📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers") to go back to the tables.


## Types

All layers have the common ancestor  
```julia
abstract type Layer end
```
and belong to one of the following ─ read the [description](@ref "SPD Layers").

```julia
abstract type DomainAgnosticLayer <: Layer end 
abstract type DomainAwareLayer <: Layer end 
abstract type DomainInvariantLayer <: Layer end
```

---

## Utilities

```@docs
dims
parameters
learnable
forward
```

---

## Domain-agnostic layers

![](assets/banner_conv.png)

```@docs
BiMap
```

![](assets/banner_nor.png)

```@docs
EqEig
NorScal
BiDMap
NorPow
NorMat
```

![](assets/banner_nla.png)

```@docs
ReEig
CoshAct
PolyAct
```

![](assets/banner_squash.png)

```@docs
LogEig
LedWol
PowCho
```

![](assets/banner_hybrid.png)

```@docs
ChoAct
Stanh
```

![](assets/banner_others.png)

```@docs
IdEig
```

---

## Domain-aware layers

```@docs
DA_BiMap
DA_NorScal
DA_BiDMap
DA_NorPow
DA_NorMat
DA_ChoAct
DA_PolyAct
DA_PowCho
DA_LedWol
DA_Stanh
```

---

## Extra layers
```@docs
FlattenSPD
```

---

## Macros
```@docs
@SPDblock
```

---

## Optimization on the Stiefel manifold
```@docs
isstiefel
update_alcp!
alcp!
recenter_stiefel!
recset_stiefel!
retract_stiefel!
```
