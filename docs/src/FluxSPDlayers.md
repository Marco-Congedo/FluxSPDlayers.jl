
# FluxSPDlayers

The package implements [SPD layers](@ref "SPD Layers"), whose input and output are SPD matrices, and [extra layers](@ref "Extra Layers"), whose input, output or both are not SPD matrices.

---

## SPD Layers

SPD layers are divided in three types, all a subtype of [Layer](@ref "Types"):  

- `DomainAgnosticLayer`, the typical SPD layers found in the literature; they train on all data, without knowing what domain the data is from (although they may). They are shared by all domains and what they learn is generic. They have a corresponding domain-aware version.

- `DomainAwareLayer`, a collection of `ndomains` layers of the previous type, where each one is trained with data from a specific domain only. What they learn is domain-specific. They have a corresponding domain-agnostic version.

- `DomainInvariantLayer`, layers that cannot be domain-aware by definition. They do not learn anything, that is, they can only apply a constant generic transformation.

---

!!! note
    The forward pass in the tables here below refers to the forward pass for each symmetric positive-definite (SPD) matrix ``X_b`` in the input batch. ``\mathcal{St}`` denote the Stiefel manifold, ``\mathcal{S}_{++}`` the manifold of SPD matrices and ``\mathcal{D}_{++}`` the subset of diagonal matrices in ``\mathcal{S}_{++}``.
    A `nothing` value for **learnable** indicates a domain-invariant layer.

## Domain-agnostic and Domain-invariant

![](assets/banner_conv.png)

| Name  | Description | Forward pass | Learnable |
|:------|:-----------:|:-------------|:----------|
| [`BiMap`](@ref) | Bilinear map by an orthonormal matrix | ``Y_b = Uᵀ X_b U``, ``\; U \in \mathcal{St}`` | ``U``|

---

![](assets/banner_nor.png)

| Name  | Description | Forward pass | Learnable |
|:------|:-----------:|:-------------|:----------|
| [`EqEig`](@ref) | Data-driven individual scalar normalization | ``Y_b = e_b X_b``, ``\; e_b=\frac{\mathrm{tr}(X_b)}{\lVert X_b\rVert_F^2}`` | `nothing` | 
| [`NorScal`](@ref) | Scalar normalization | ``Y_b = c X_b``, ``\; c > 0`` | ``c`` |
| [`BiDMap`](@ref) | Diagonal matrix normalization | ``Y_b = D X_b D``, ``\; D \in \mathcal{D}_{++}`` | ``D`` | 
| [`NorPow`](@ref) | Power normalization | ``Y_b = X_b^p`` | ``p`` |
| [`NorMat`](@ref) | SPD matrix normalization | ``Y_b = C X_b C``, ``\; C \in \mathcal{S}_{++}`` | ``C`` |

---

![](assets/banner_nla.png)

| Name  | Description | Forward pass | Learnable |
|:------|:-----------:|:-------------|:----------|
| [`ReEig`](@ref) | ReLU on the eigenvalues | ``Y_b = U_b \mathrm{max}(\Lambda_b, \epsilon) U_b^T``, ``\; X_b = U_b \Lambda_b U_b^T``, ``\; \epsilon>0`` | `nothing` | 
| [`CoshAct`](@ref) | Hadamard hyperbolic cosine | `` Y_b = \mathrm{cosh} ∘ X_b`` | `nothing` | 
| [`PolyAct`](@ref) | Hadamard Polynomial | ``Y_b = \Sigma_k \frac{a_k}{k!} X^{∘k}``, ``\; k = 1,…,K`` | ``K`` scalars ``a_k`` | 

---

![](assets/banner_squash.png)

| Name  | Description | Forward pass | Learnable |
|:------|:-----------:|:-------------|:----------|
| [`LogEig`](@ref) | Matrix Log, i.e., logarithmic map at identity | ``Y_b = U_b \mathrm{Log}(\Lambda_b) U_b^T``, ``\; X_b = U_b \Lambda_b U_b^T`` | `nothing` | 
| [`LedWol`](@ref) | Ledoit-Wolf-style learnable shrinkage | ``Y_b = (1-α) X_b + α T(X_b)`` | 2 scalars | 
| [`PowCho`](@ref) | Learnable power-Cholesky tangent space mapping | ``Y_b = L_b L_b^T``, ``\; L_b`` lower triangular and non-linear function of ``X_b`` |  ``n`` scalars | 

---

![](assets/banner_hybrid.png)

!!! tip
    These layers performs a non-linear activation and squashing at the same time

| Name  | Description | Forward pass | Learnable |
|:------|:-----------:|:-------------|:----------|
| [`ChoAct`](@ref) | Cholesky-based NLA and squashing | ``Y_b = L_b L_b^T``, ``\; L_b`` lower triangular and non-linear function of ``X_b`` | 4 scalars | 
| [`Stanh`](@ref) | Ledoit-Wolf-style shrinkage and hyperbolic squashing | ``Y_b = (1/a) \mathrm{tanh}∘(a (1-α) X_b + α T(X))``,  | 3 scalars | 

---

![](assets/banner_others.png)

| Name  | Description | Forward pass | Learnable |
|:------|:-----------:|:-------------|:----------|
| [`IdEig`](@ref) | Do-nothing (identity) | ``Y_b =X_b`` | `nothing` | 

---

## Domain-aware

| Name  | Description | 
|:-------|:-----------------------|
| [`DA_BiDMap`](@ref) | Container for [`BiDMap`](@ref) layers | 
| [`DA_BiMap`](@ref) | Container for [`BiMap`](@ref) layers | 
| [`DA_ChoAct`](@ref) | Container for [`ChoAct`](@ref) layers |  
| [`DA_LedWol`](@ref) | Container for [`LedWol`](@ref)  layers | 
| [`DA_NorMat`](@ref) | Container for [`NorMat`](@ref) layers | 
| [`DA_NorPow`](@ref) | Container for [`NorPow`](@ref) layers |  
| [`DA_NorScal`](@ref) | Container for [`NorScal`](@ref) layers | 
| [`DA_PolyAct`](@ref) | Container for [`PolyAct`](@ref) layers | 
| [`DA_PowCho`](@ref) | Container for [`PowCho`](@ref) layers | 
| [`DA_Stanh`](@ref) | Container for [`DA_Stanh`](@ref) layers |

---

## Extra Layers

Extra layers are not SPD, but are useful to build SPD neural networks


| Name  | Description | Forward pass | Learnable |
|:------|:-----------:|:-------------|:----------|
| [`FlattenSPD`](@ref) | Flatten the lower triangle weighting off-diagonal elements  | ``Y_b =\mathrm{vectril}(X_b)`` | `nothing` | 
