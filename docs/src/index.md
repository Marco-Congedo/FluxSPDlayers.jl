# Documentation

This is a light-weight package implementing layers for building **neural networks acting on the manifold of symmetric positive-definite (SPD) matrices** using the [Flux.jl](https://github.com/fluxml/flux.jl) framework.

*Example architecture*
![Example of SPD Architecture](assets/Fig1.png)

All SPD layers supports **batches** of ``B`` SPD matrices of dimension ``n \times n``  in the form of a ``n \times n \times B`` tensor, that is, a Julia type `AbstractArray{T,3} where T<:AbstractFloat`.

All SPD layers implement a **custom backpropagation rule** through [ChainRulesCore.jl](https://github.com/JuliaDiff/ChainRulesCore.jl). For spectral operations on the SPD manifold, this package uses the highly-specialized package [ChainRulesSPD.jl](https://github.com/Marco-Congedo/ChainRulesSPD.jl).

The natural companion **autodifferentiation (AD) engine** is [Zygote.jl](https://github.com/fluxml/zygote.jl). Support for [Enzyme.jl](https://github.com/EnzymeAd/Enzyme.jl) is currently only sketched for a few layers.

---

## 🧩 Requirements 

**Julia**: version ≥ 1.13

---

## ⚙️ Installation

```julia
using Pkg
Pkg.add("FluxSPDlayers")
```

---

## —͟͟͞͞★ Quick Start
Take a look at [next page](@ref "FluxSPDlayers"), then check the [examples](@ref "Examples").

---
## 🛠️ TroubleShoothing

| Problem   | Solution |
|:----------|:----------|
| none so far | |

---

## ✍️ About the Author

[Marco Congedo](https://sites.google.com/site/marcocongedo), corresponding author, is a Research Director of [CNRS](http://www.cnrs.fr/en) (Centre National de la Recherche Scientifique), working at [UGA](https://www.univ-grenoble-alpes.fr/english/) (University of Grenoble Alpes). 

Core parts of this package, the tests and the [API](@ref) documentation have been largely written with the help of an AI.

---

## 🧑‍💻 Contributors

---

## 🧪 Package Test

```julia
using Pkg
Pkg.test()
```
---

## 🧭 Index

```@index
```
