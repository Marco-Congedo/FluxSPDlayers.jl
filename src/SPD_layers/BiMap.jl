# ==============================================================
#   Bi-Linear Orthonormal Map:
#
#   Y = Uᵀ X U,
#
#   where X ∈ ℝᴺˣᴺ is the input SPD matrix and U ∈ ℝᴺˣᵖ, p ≤ n,
#   has orthonormal columns (U ∈ St(p,n), the Stiefel manifold).
#
#   The notation follows
#     K. Kume and I. Yamada, "Adaptive Localized Cayley Parametrization
#     for Optimization Over Stiefel Manifold and Its Convergence Rate
#     Analysis", IEEE Access, vol. 12, pp. 31312-31323, 2024.
#   Equation, Algorithm, Remark and Theorem numbers refer to this paper.
#
#   notation  (paper → code)
#     n, p            input/output dimensions                → n, p
#     U ∈ St(p,n)     point of the Stiefel manifold           → U (or Phi_inv(A, B, S₁₁))
#     S ∈ O(n)        center point, S = diag(S₁₁, I_{n-p})    → S₁₁ (only the p×p block is stored)
#     V ∈ Q_{n,p}     V = [A -Bᵀ; B 0]  (Eq. 1)              → A, B
#     Φ_S, Φ_S⁻¹      Eq. (2), Eq. (4)                       → Phi, Phi_inv
#     ‖V‖_block       Eq. (6)                                → block_norm
#     T, τ, θ         restarting condition, Eq. (17)         → alcp.T, alcp.τ, alcp.θ
#     ℓ               index of the current center S_[ℓ]      → alcp.ℓ
#     n-min(𝒩_ℓ)+1    usage count of the current center      → alcp.usage
#
#   Copyright Marco Congedo, DR, PhD, CNRS (Grenoble) - Oct 2025
# ==============================================================

# ------------------------------------------------------------------
#  State of the Adaptive Localized Cayley Parametrization (ALCP)
#  strategy (Algorithm 1) carried by each BiMap layer.
#  It is mutable on purpose: the layer itself is immutable, but the
#  counters are updated in place during training.
# ------------------------------------------------------------------
mutable struct ALCPState
    T     :: Float64   # threshold of the restarting condition, Eq. (17)
    τ     :: Int       # invariant period of η, Eq. (17)
    θ     :: Int       # polynomial order of η, Eq. (17)
    ℓ     :: Int       # index of the current center point S_[ℓ] = number of recenterings so far
    usage :: Int       # usage count of the current center, n - min(𝒩_ℓ) + 1
end

# ------------------------------------------------------------------
#  Layer definition
#  The fields not used in the current mode (see `optim`) are 0×0
#  matrices
# ------------------------------------------------------------------
struct BiMap{F<:AbstractFloat} <: DomainAgnosticLayer
    U        :: Matrix{F}   # n×p matrix with orthonormal columns, learnable (direct parametrization)
    U_old    :: Matrix{F}   # U at the previous iteration, updated by the Riemannian Adam optimizer
    A        :: Matrix{F}   # p×p learnable block of V, A ∈ Q_{p,p} skew-symmetric (trivialization)
    B        :: Matrix{F}   # (n-p)×p learnable block of V (trivialization)
    S₁₁      :: Matrix{F}   # p×p orthogonal block of the center point S = diag(S₁₁, I_{n-p}) (trivialization, not trainable)
    n        :: Int         # input dimension
    p        :: Int         # output dimension (p ≤ n)
    optim    :: Symbol      # :trivialization, or any other symbol for the direct parametrization of U
    threaded :: Bool        # multithread over the batch dimension
    alcp     :: ALCPState   # state of the ALCP strategy (trivialization, not trainable)
end

@inline _istriv(l::BiMap) = l.optim === :trivialization

# ------------------------------------------------------------------
#  Skew-symmetric part, Skew(X) = (X - Xᵀ)/2 (notation of the paper)
# ------------------------------------------------------------------
@inline _Skew(X::AbstractMatrix) = (X - X') / 2

# ------------------------------------------------------------------
#  Polynomial lower bound of the usage count of the ℓ-th center
#  point, η(ℓ) = ⌊ℓ/τ⌋^θ, Eq. (17). Computed in floating point to
#  avoid integer overflow for large ℓ and θ.
# ------------------------------------------------------------------
@inline η(ℓ::Integer, τ::Integer, θ::Integer) = float(fld(ℓ, τ))^θ

# ------------------------------------------------------------------
#  Constructor
# ------------------------------------------------------------------
"""
```julia
1) BiMap(n::Int, p::Int;
        type::Type{<:AbstractFloat} = Float64,
        init = :rand,
        optim::Symbol = :trivialization,
        threaded::Bool = false,
        T::Real = 1.5,
        τ::Integer = 1,
        θ::Integer = 1)

2) BiMap(dims::Pair(Int, Int);
        <same kwargs as method 1)>

```

Bi-linear orthonormal map for SPD matrices. It reduces the order of each matrix of the batch from ``n`` to ``p\\leq n`` by a congruence
with an orthonormal matrix ``U``, i.e., a point on the Stiefel manifold ``\\textrm{St}(p,n)``. 

**Forward**

``Y_b = U^T X_b U``

where ``X_b`` is a ``n \\times n`` SPD matrix of the input batch, ``Y_b`` is the corresponding ``p \\times p`` output, 
and ``U\\in\\mathbb{R}^{n\\times p}`` is the matrix learnt by the layer, verifying ``U^TU=I_p``. 
The operation is applied to each matrix of the batch.

The layer is dimension-mutation whenever ``p<n`` and [domain-agnostic](@ref "SPD Layers") ─ see also [`DA_BiMap`](@ref).

!!! note
    The notation in the ensuing sections, as well as the Equation, Algorithm, Remark and Theorem numbers are those of [kume2024](@cite).

**Arguments**
- `n`: the order of the input matrices.
- `p`: the order of the output matrices, which must satisfy ``p\\leq n``.

**Optional Keyword Arguments**
- `type`: the floating-point number type of the layer parameters and of the input. The input must have the same element type. Default = Float64.
- `init`: the initialization of ``U``. It can be
  - `:rand`: orthonormal columns obtained by the QR factorization of a random Gaussian matrix;
  - `:eye`: the truncated identity ``[I_p;0]``. It is useful when the input matrices are pre-conditioned by an optimal spatial filter ``F`` such as the [CSP](https://marco-congedo.github.io/Diagonalizations.jl/stable/csp/) or MaDA, with the filters sorted by decreasing order of discriminability: then ``[I_p;0]^T(F^TX_bF)[I_p;0]`` extracts the data filtered by the first ``p`` components and use this as the initialization;
  - a matrix ``U_0`` such that ``U_0^TU_0=I_p``, for instance a matrix formed by the first ``p`` optimal filters as above (in this case the data must not pre-conditioned). If its size does not match `n` and `p`, a warning is issued and its size is used.

  In all cases the initial ``U`` is orthonormal within ``\\sqrt{\\textrm{eps}(\\textrm{type})}``; a matrix that is not is rejected with an error. Default = `:rand`.
- `optim`: if it is `:trivialization`, ``U`` is parametrized by the **generalized left-localized Cayley transform** of the Stiefel manifold, with or without **adaptive strategy** (see **Parametrization**). With any other value, ``U`` is the learnable parameter itself (direct parametrization). Default = `:trivialization`.
  !!! tip
      The use of this layer with the default `optim` mode is recommended as it is simple ─ see the examples ─ yet allowing an effective and powerful optimization.
- `threaded`: if `true`, run some operations in multi-threading mode. Default = false.
- `T`, `τ`, `θ`: parameters of the restarting condition of the ALCP strategy, Eq. (17) (see **Adaptive strategy**). They are used only if `optim` is `:trivialization`.
  `T>0` is the threshold on the block norm of the tentative estimate of ``V`` (Eq. 6), `τ` and `θ` are positive integers, the invariant period and the polynomial order of the lower bound
  ``\\eta(\\ell)=\\lfloor\\ell/\\tau\\rfloor^{\\theta}`` of the usage count of the ``\\ell``-th center point. They can be changed after construction, e.g., `l.alcp.T = 2.0`.
  Default = 1.5, 1, 1 (``T=1.5`` is the value used in the experiments of the paper).

**Examples**

[SPDnet](@ref) ─ [DASPnet](@ref)

!!! details "Constructed Structure"
    
    ```julia
    struct BiMap{F<:AbstractFloat} <: DomainAgnosticLayer
        U        :: Matrix{F}   # n×p matrix with orthonormal columns, learnable (direct parametrization)
        U_old    :: Matrix{F}   # U at the previous iteration, updated by the Riemannian Adam optimizer
        A        :: Matrix{F}   # p×p learnable block of V, A ∈ Q_{p,p} skew-symmetric (trivialization)
        B        :: Matrix{F}   # (n-p)×p learnable block of V (trivialization)
        S₁₁      :: Matrix{F}   # p×p orthogonal block of the center point S = diag(S₁₁, I_{n-p}) (trivialization, not trainable)
        n        :: Int         # input dimension
        p        :: Int         # output dimension (p ≤ n)
        optim    :: Symbol      # :trivialization, or any other symbol for the direct parametrization of U
        threaded :: Bool        # multithread over the batch dimension
        alcp     :: ALCPState   # state of the ALCP strategy (trivialization, not trainable)
    end
    ```

!!! details "Parametrization"

    **Notation**

    | Symbol | Meaning | In the code |
    |:-------|:--------|:------------|
    | ``n``, ``p`` | order of the input and output matrices, ``p\\leq n`` | `n`, `p` |
    | ``U\\in\\textrm{St}(p,n)`` | matrix of the layer; ``U_{up}``, ``U_{lo}`` are its first ``p`` rows and the rest | `U`, `learnable(l)` |
    | ``S\\in O(n)`` | center point of the chart, here ``S=\\textrm{diag}(S_{11},I_{n-p})`` (Alg. 2) | `S₁₁` |
    | ``V\\in\\mathcal{Q}_{n,p}`` | coordinates of ``U`` in the chart, ``V=\\begin{pmatrix}A&-B^T\\\\B&0\\end{pmatrix}`` (Eq. 1) | `A`, `B` |
    | ``\\Phi_S``, ``\\Phi_S^{-1}`` | the Cayley transform (Eq. 2) and its inverse (Eq. 4) | `Phi`, `Phi_inv` |
    | ``\\mathcal{E}_{n,p}(S)`` | singular-point set of ``\\Phi_S`` (Eq. 3) | |
    | ``\\Vert V\\Vert_{\\textrm{block}}`` | block norm ``\\Vert A\\Vert_2+\\Vert B\\Vert_2`` (Eq. 6) | `block_norm(l)` |
    | ``T,\\tau,\\theta`` | threshold, period and order of the restarting condition (Eq. 17) | `l.alcp.T`, `.τ`, `.θ` |
    | ``\\ell`` | index of the current center point ``S_{[\\ell]}`` (number of recenterings so far) | `l.alcp.ℓ` |
    | ``n-\\min(\\mathcal{n}_\\ell)+1`` | usage count of the current center point | `l.alcp.usage` |

    **Parametrization**

    If `optim` is `:trivialization`, the layer implements the **generalized left-localized Cayley parametrization** [kume2022](@cite), 
    which can be used with or without the *adaptive* strategy **ALCP** (adaptive Localized Cayley Parametrization) [kume2024](@cite);
    ``U`` is exactly on ``\\textrm{St}(p,n)`` for any value of the learnable parameters ``A`` and ``B``, which are the blocks of

    ``V = \\begin{pmatrix} A & -B^T \\\\ B & 0 \\end{pmatrix}\\in\\mathcal{Q}_{n,p},\\qquad A=-A^T\\in\\mathbb{R}^{p\\times p},\\ B\\in\\mathbb{R}^{(n-p)\\times p}\\qquad\\text{(Eq. 1)}``

    and ``U`` is obtained by the inverse Cayley transform, such as

    ``U = \\Phi_S^{-1}(V) = S\\,(I-V)(I+V)^{-1}I_{n\\times p}\\qquad\\text{(Eq. 4)}``

    with the center point ``S=\\textrm{diag}(S_{11},I_{n-p})``, ``S_{11}\\in O(p)``, which is a fixed (non trainable) buffer. Written in blocks, with ``M=I_p+A+B^TB``,

    ``U = \\begin{pmatrix} S_{11}\\,(2M^{-1}-I_p) \\\\ -2\\,B M^{-1} \\end{pmatrix}\\qquad\\text{(Eq. 4, in blocks)}``

    This is Eq. (4) evaluated by block inversion of ``I+V``; it costs ``O(np^2+p^3)`` and no ``n\\times n`` matrix is ever formed (Remark 2.3).
    The matrix ``A`` is skew-symmetric (``A\\in\\mathcal{Q}_{p,p}``, Eq. 1). It is stored as a ``p\\times p`` matrix and only its skew-symmetric part
    ``\\textrm{Skew}(A)=(A-A^T)/2`` enters ``\\Phi_S^{-1}``, so that ``U^TU=I_p`` whatever the optimizer does.

    **Initialization** 

    Given an initial ``U_0=[U_{up};U_{lo}]`` with ``U_{up}`` ``p\\times p``, let ``U_{up}=Q_1\\Sigma Q_2^T`` be its SVD. The center point is chosen as in Algorithm 2:

    ``S_{11} = Q_1Q_2^T.\\qquad\\text{(Alg. 2)}``

    ``(A,B)`` are the blocks of ``V=\\Phi_S(U_0)`` given by Eq. (2):

    ``A = A_S(U_0) = 0,\\qquad B = B_S(U_0) = -U_{lo}K^{-1}``

    ``\\qquad K = I_p + S_{le}^TU_0 = I_p + S_{11}^TU_{up}\\qquad\\text{(Eq. 2)}``

    where ``S_{le}=[S_{11};0]`` and ``S_{ri}=[0;I_{n-p}]`` are the left and right blocks of ``S``. As ``S_{11}`` is the orthogonal polar factor of ``U_{up}``,
    ``S_{11}^TU_{up}=Q_2\\Sigma Q_2^T`` is symmetric positive semi-definite, hence ``\\textrm{Skew}(U_0^TS_{le})=0`` and ``A=0``, and the eigenvalues of ``K`` lie in ``[1,2]``.
    Moreover ``\\Vert\\Phi_S(U_0)\\Vert_2\\leq 1`` and ``\\Vert\\Phi_S(U_0)\\Vert_{\\textrm{block}}\\leq 1`` (Remark 2.3).

    For any other value of `optim`, ``U`` is the learnable parameter and it is initialized to the matrix given by `init`. The orthonormality of ``U`` must be
    enforced externally (see **Comments**).

    **Adaptive strategy (ALCP)**

    The **adaptive localized Cayley Parametrization** [kume2024](@cite) is implemented. ``\\Phi_S`` is not defined on the singular-point set ``\\mathcal{E}_{n,p}(S)=\\{U\\in\\textrm{St}(p,n)\\,:\\,\\det(I_p+S_{le}^TU)=0\\}`` (Eq. 3), which is the set where ``\\det K=0``.
    Each singular point corresponds to a point at infinity of ``\\mathcal{Q}_{n,p}`` (Remark 2.2 b): if the optimum lies near ``\\mathcal{E}_{n,p}(S)``, the norm of ``V`` becomes very large,
    ``M^{-1}`` flattens the gradients and training stalls (the *singular-point issue* of the naive Cayley parametrization).
    The ALCP strategy (Algorithm 1) avoids it by moving the center point ``S`` when the iterate gets too close to ``\\mathcal{E}_{n,p}(S)``:

    1. after each optimizer update, the update of ``(A,B)`` is a tentative estimate ``\\widetilde V``; its block norm is ``\\Vert\\widetilde V\\Vert_{\\textrm{block}}=\\Vert A\\Vert_2+\\Vert B\\Vert_2`` (Eq. 6, ``A=\\llbracket V\\rrbracket_{11}``, ``B=\\llbracket V\\rrbracket_{21}``);
    2. the center point is updated if

    ``\\Vert\\widetilde V\\Vert_{\\textrm{block}} > T\\quad\\textrm{and}\\quad n-\\min(\\mathcal{n}_\\ell)+1\\ \\geq\\ \\eta(\\ell)=\\lfloor \\ell/\\tau\\rfloor^{\\theta}\\qquad\\text{(Eq. 17)}``

    where ``n-\\min(\\mathcal{n}_\\ell)+1`` is the number of updates performed with the current center ``S_{[\\ell]}`` (`usage`);
    3. the update is ``U\\leftarrow\\Phi_S^{-1}(\\widetilde V)``, then ``S_{[\\ell+1]}`` from Algorithm 2 and ``V\\leftarrow\\Phi_{S_{[\\ell+1]}}(U)`` (Algorithm 1, lines 9-14), ``\\ell\\leftarrow\\ell+1``, `usage` ``\\leftarrow 0``,
    and the Euclidean optimizer is restarted from the new ``V`` (its state for ``A`` and ``B`` is reset).

    Step 3 is [`recenter_stiefel!`](@ref) (``U`` is unchanged, ``A=0``) followed by the reset of the optimizer moments of ``A`` and ``B``, 
    which is done by `recset_stiefel!(l, opt_state)`.
    Steps 1-2 are done by calling internal function `alcp_check!`. The function `alcp!(opt_state, model)` does all of them for every layer of a model, 
    and it is meant to be called after each optimizer update.
    The lower bound ``\\eta(\\ell)`` of the usage count is what makes the convergence rate analysis go through (Theorem 3.3, Eq. 19; see its footnote 10: recentering at every iteration would prevent it).
    With ``T=1.5`` only a few recenterings occur in practice and ``\\eta(\\ell)\\leq 1`` is often reached before the second one (Remark 4.1 c), so the threshold ``T`` does most of the work.
    The theorem assumes deterministic gradients and a Lipschitz continuous gradient of the loss; with minibatches it is a guidance, not a guarantee.

    !!! note
        When ``p=n``, ``S_{11}`` is the polar factor of ``U`` itself, the chart is centered at ``U`` and a call to `recset_stiefel!` re-starts the coordinates at the origin, which is the dynamic trivialization
        of [lezcano2019](@cite) with the Cayley transform. If ``p<n``, which is the interesting case in general, the chart is centered at ``\\textrm{diag}(S_{11},I_{n-p})``, not at the current ``U``:
        after the recentering ``A=0`` but ``B\\neq 0``, and only ``\\Vert V\\Vert_{\\textrm{block}}\\leq 1`` is guaranteed (Remark 2.3). The cost of a recentering is ``O(np^2+p^3)``, instead of ``O(n^2p+p^3)`` for a general center point (Remark 2.3).

**Comments**

- ``Y_b`` is SPD if ``X_b`` is SPD, since it is the congruence of an SPD matrix by a matrix of full column rank. If ``p=n``, ``U`` is orthogonal and the layer is an
  isometry of the affine-invariant Riemannian metric of the SPD manifold. Therefore, with ``p=n`` the layer is useless [oswald2026](@cite). However, this is not the case of a [`DA_BiMap`](@ref) layer as in this case each domain will be transformed by its own orthogonal congruence. 
- When used on unfiltered lag-embedded data, the layer also learns a kind of FIR filter. To embed lags while encoding trials as covariance matrix see [encode](https://marco-congedo.github.io/Eegle.jl/stable/BCI/#Eegle.BCI.encode).
- The fields not used in the current mode are 0×0 matrices. The trainable parameters are ``A`` and ``B`` if `optim` is `:trivialization`, ``U`` otherwise.
  The matrix ``S_{11}``, the ALCP state and ``U_{old}`` are never trained.
- Trivialization: ``U^TU=I_p`` holds for any ``(A,B)`` up to rounding, since ``M+M^T=2(I_p+B^TB)``. Only the skew-symmetric part of ``A`` acts and
  it is the only part that receives a gradient, hence the number of effective parameters is ``np-p(p+1)/2``, the dimension of ``\\mathcal{Q}_{n,p}`` (Eq. 1), the dimension of ``\\textrm{St}(p,n)``,
  while the number of stored learnable parameters is ``np``. The cost of the parametrization is ``O(np^2+p^3)``, independent of the batch size.
- Trivialization: right after a recentering the eigenvalues of ``K`` lie in ``[1,2]``, so the chart is as well conditioned as possible. The function [`recenter_stiefel!`](@ref)
  computes ``(A,B,S_{11})`` from the current ``U`` as described in **Parametrization** (hence ``A=0``), leaves ``U`` unchanged, increments ``\\ell`` and resets the usage count.
  As it changes the coordinates, the moments of the optimizer for ``A`` and ``B`` must be reset: this is what and [`alcp!`](@ref) do via [`recset_stiefel!`](@ref).
  Without the adaptive strategy, recentering is a conditioning aid, not a correctness requirement.
- Direct parametrization: the gradient is the Euclidean one, without projection onto the tangent space. The layer neither projects nor retracts.
  The Riemannian Adam optimizer reads `U` and `U_old` (the latter is maintained by the optimizer, not used by the layer). With a simple Euclidean optimizer, 
  i.e., using AD for learning U, one may periodically call [`retract_stiefel!`](@ref), or add a non-orthogonality penalty to the loss function.
- [`retract_stiefel!`](@ref) and [`recenter_stiefel!`](@ref) are hidden from automatic differentiation and throw an error if used in the wrong mode. These functions are not needed. For the adaptive strategy only [`alcp!`](@ref) is needed ─ see the examples.
  `orthogonality_error(l)` returns ``\\|U^TU-I_p\\|`` and works in both modes.
- `learnable(l)` always returns the ``n\\times p`` matrix ``U`` (materialized from ``(A,B,S_{11})`` if `optim` is `:trivialization`).
- Input batch ``X`` and ``U`` must have the same element type, hence `type` must match the element type of the input.
- If `threaded` is `true`, the loop over the matrices of the batch is multithreaded in both the forward pass and the pullback. The batch is split into
  as many contiguous chunks as threads, each with its own accumulator for the gradient of ``U``, which are added afterwards. The result does not depend on it,
  up to floating-point summation order. The trivialization itself is not multithreaded. With `threaded=true`, set `BLAS.set_num_threads(1)` to avoid oversubscription.

!!! details "Backpropagation"

    In this section ``X`` and ``Y`` denote single matrices. Let ``\\bar{Y}`` be the gradient with respect to the output ``Y``, and ``\\bar{Y}_{s}=\\tfrac{1}{2}(\\bar{Y}+\\bar{Y}^T)`` for each matrix of the batch
    (``Y`` is symmetric and ``X`` is SPD). Differentiating ``Y_k=U^TX_kU``:

    1. Gradient with respect to the input:

    ``\\bar{X}_k = U\\,\\bar{Y}_{s,k}\\,U^T``

    2. Gradient with respect to ``U``, which is shared by all matrices of the batch and therefore summed across the batch (it uses the symmetry of ``X_k``):

    ``\\bar{U} = \\sum_k X_k U\\,(\\bar{Y}_k+\\bar{Y}_k^T) = 2\\sum_k X_k\\,U\\bar{Y}_{s,k}``

    This is the Euclidean gradient. If `optim` is not `:trivialization`, it is the gradient with respect to the learnable parameter ``U``.

    3. If `optim` is `:trivialization`, through ``U=\\Phi_S^{-1}(V)`` (Eq. 4, in blocks). Partition ``\\bar{U}=[\\bar{U}_{up};\\bar{U}_{lo}]`` (first ``p`` rows and the rest) and let

    ``Z = M^{-1}\\big(\\bar{U}_{lo}^TB-\\bar{U}_{up}^TS_{11}\\big)M^{-1}``

    Then

    ``\\bar{A} = Z^T-Z,\\qquad \\bar{B} = 2\\,\\big(B\\,(Z+Z^T)-\\bar{U}_{lo}M^{-T}\\big)``

    ``\\bar{A}`` is the gradient through ``\\textrm{Skew}(A)``, hence it is exactly skew-symmetric and the symmetric part of ``A`` never changes.

    The fields `n`, `p`, `optim`, `threaded`, `S₁₁`, `alcp` and `U_old` are not differentiable.

[📗](@ref "Domain-agnostic and Domain-invariant") — [📚](@ref "Domain-aware") — [📙](@ref "Extra Layers")
"""
function BiMap(n::Int, p::Int;
               type::Type{<:AbstractFloat} = Float64,
               init = :rand,
               optim::Symbol = :trivialization,
               threaded::Bool = false,
               T::Real = 1.5,
               τ::Integer = 1,
               θ::Integer = 1)

    F  = type
    U₀ = _bimap_init(F, n, p, init)
    n, p = size(U₀)

    T > 0 ||
        throw(ArgumentError("BiMap constructor: the threshold `T` ($T) must be positive"))
    (τ >= 1 && θ >= 1) ||
        throw(ArgumentError("BiMap constructor: `τ` ($τ) and `θ` ($θ) must be positive integers"))
    state = ALCPState(Float64(T), Int(τ), Int(θ), 0, 0)

    if optim === :trivialization
        A, B, S₁₁ = Phi(U₀)

        # round-trip check of the initialization
        err = norm(Phi_inv(A, B, S₁₁) - U₀) / norm(U₀)
        err < sqrt(eps(F)) ||
            @warn "BiMap constructor: round-trip mismatch ‖Φ_S⁻¹(V) − U_init‖/‖U_init‖ = $err; check the `init` argument"

        return BiMap(zeros(F, 0, 0), zeros(F, 0, 0), A, B, S₁₁, n, p, optim, threaded, state)
    else
        return BiMap(U₀, copy(U₀), zeros(F, 0, 0), zeros(F, 0, 0), zeros(F, 0, 0),
                     n, p, optim, threaded, state)
    end
end

BiMap(dims::Pair{Int, Int}; args...) = BiMap(dims[1], dims[2]; args...)

# ------------------------------------------------------------------
#  Orthonormalize the columns of A by QR, with the signs of the
#  columns fixed (diag(R) > 0), so that Q stays close to A when A is
#  nearly orthonormal. The plain `Q` of `qr` has arbitrary signs.
# ------------------------------------------------------------------
function _bimap_qr(W::AbstractMatrix{F}) where {F<:AbstractFloat}
    fact = qr(W)
    Q = fact.Q * Matrix{F}(I, size(W, 1), size(W, 2))      # thin n×p factor
    s = map(r -> r < zero(F) ? -one(F) : one(F), diag(fact.R))
    return Q .* s'
end

# ------------------------------------------------------------------
#  Initial U₀ ∈ St(p,n) from the `init` argument, the same for both modes.
# ------------------------------------------------------------------
function _bimap_init(F::Type{<:AbstractFloat}, n::Int, p::Int, init)

    if init isa AbstractMatrix
        (n, p) == size(init) ||
            @warn "BiMap constructor: the `n` and/or `p` arguments do not match the size of the `init` matrix; the actual size of the matrix will be used"
        U₀ = Matrix{F}(init)
        size(U₀, 2) <= size(U₀, 1) ||
            throw(ArgumentError("BiMap constructor: the `init` matrix must have no more columns than rows"))
        norm(U₀' * U₀ - I) < sqrt(eps(F)) ||
            throw(ArgumentError("BiMap constructor: the `init` matrix is not orthonormal (‖UᵀU − I‖ ≥ $(sqrt(eps(F)))); project it onto the Stiefel manifold first, e.g. by a QR or polar decomposition"))
        return U₀
    end

    1 <= p <= n ||
        throw(ArgumentError("BiMap constructor: argument `p` ($p) must be between 1 and `n` ($n)"))

    if init === :eye
        return Matrix{F}(I, n, p)
    elseif init === :rand
        return _bimap_qr(randn(F, n, p))
    else
        throw(ArgumentError("BiMap constructor: unknown `init` argument $init"))
    end
end

# ------------------------------------------------------------------
#  Return the learnable(s) actually applied by the layer
# ------------------------------------------------------------------
_bimap_U(l::BiMap) = _istriv(l) ? Phi_inv(l.A, l.B, l.S₁₁) : l.U

learnable(l::BiMap) = (U = _bimap_U(l),)

# ------------------------------------------------------------------
#  Return the in and out dimension as a tuple or string "agnostic"
#  if the layer is dimension-agnostic
# ------------------------------------------------------------------
dims(l::BiMap) = (l.n, l.p)

# ------------------------------------------------------------------
#  Return the number of parameters learnt by the layer
#  (A and B if trivialization, U otherwise: n p in both cases)
# ------------------------------------------------------------------
parameters(l::BiMap) = l.n * l.p

# ------------------------------------------------------------------
#  Forward pass
#  The corresponding backprop rules are implemented below via
#  ChainRulesCore.rrule, for the bilinear map and, if trivialization
#  is used, for the map (A, B, S₁₁) ↦ U = Φ_S⁻¹(V)
# ------------------------------------------------------------------
(l::BiMap)(X::AbstractArray{F,3}) where {F<:AbstractFloat} =
    bimap_batch(X, _bimap_U(l), l.threaded)

# ------------------------------------------------------------------
#  Nice printing on the REPL
# ------------------------------------------------------------------
Base.show(io::IO, l::BiMap) =
    print(io, "BiMap layer (",
              _istriv(l) ? "ALCP: T=$(l.alcp.T), τ=$(l.alcp.τ), θ=$(l.alcp.θ)" :
                           "direct parametrization",
              ") with matrix U on Stiefel ($(l.n), $(l.p))")


# ==================================================================
#   Generalized left-localized Cayley transform
#   (A, B, S₁₁) ↦ U = Φ_S⁻¹(V) ∈ St(p,n),   V = [A -Bᵀ; B 0],
#   S = diag(S₁₁, I_{n-p})
# ==================================================================

# ------------------------------------------------------------------
#  Forward map, Eq. (4) in blocks. Shared by the primal and the rrule,
#  so that nothing is computed twice. M⁻¹ is the only piece the
#  backward pass needs.
#      M = I_p + Skew(A) + BᵀB
#      U = [S₁₁(2M⁻¹ − I_p) ; −2 B M⁻¹]
# ------------------------------------------------------------------
function _Phi_inv_forward(A::AbstractMatrix{F}, B::AbstractMatrix{F},
                          S₁₁::AbstractMatrix{F}) where {F<:AbstractFloat}

    M    = _Skew(A) + B' * B + I
    invM = inv(M)
    U_up = S₁₁ * (2 .* invM - I)
    U_lo = -2 .* (B * invM)

    return vcat(U_up, U_lo), invM
end

# ------------------------------------------------------------------
#  Pullback of Φ_S⁻¹: given the cotangent Ū of U,
#  return the cotangents of A and B
# ------------------------------------------------------------------
function _Phi_inv_pullback(Ū::AbstractMatrix{F}, invM::AbstractMatrix{F},
                           B::AbstractMatrix{F}, S₁₁::AbstractMatrix{F}) where {F<:AbstractFloat}

    p    = size(B, 2)
    Ū_up = @view Ū[1:p, :]
    Ū_lo = @view Ū[p+1:end, :]

    Z = invM * (Ū_lo' * B - Ū_up' * S₁₁) * invM
    Ā = Z' - Z                                       # gradient through Skew(A): exactly skew-symmetric
    B̄ = 2 .* (B * (Z + Z') - Ū_lo * invM')

    return Ā, B̄
end

#=
    Phi_inv(A, B, S₁₁)

Inverse generalized left-localized Cayley transform ``U=\\Phi_S^{-1}(V)`` (Eq. 4) of ``V=\\begin{pmatrix}A&-B^T\\\\B&0\\end{pmatrix}\\in\\mathcal{Q}_{n,p}`` (Eq. 1),
with the center point ``S=\\textrm{diag}(S_{11},I_{n-p})``. Return the ``n\\times p`` matrix ``U\\in\\textrm{St}(p,n)``.
Only the skew-symmetric part of `A` is used.
=#
function Phi_inv(A::AbstractMatrix{F}, B::AbstractMatrix{F},
                 S₁₁::AbstractMatrix{F}) where {F<:AbstractFloat}
    U, _ = _Phi_inv_forward(A, B, S₁₁)
    return U
end

function ChainRulesCore.rrule(::typeof(Phi_inv), A::AbstractMatrix{F},
                              B::AbstractMatrix{F}, S₁₁::AbstractMatrix{F}) where {F<:AbstractFloat}

    U, invM = _Phi_inv_forward(A, B, S₁₁)

    function Phi_inv_pullback(ΔU)
        Ū = ChainRulesCore.unthunk(ΔU)
        Ā, B̄ = _Phi_inv_pullback(Ū, invM, B, S₁₁)
        return NoTangent(), Ā, B̄, NoTangent()
    end

    return U, Phi_inv_pullback
end

#=
    Phi(U; rtol = sqrt(eps(F)))

Generalized left-localized Cayley transform ``V=\\Phi_S(U)`` (Eq. 2), where the center point ``S`` is chosen as in Algorithm 2.
Return `(A, B, S₁₁)`, such that `Phi_inv(A, B, S₁₁)` equals ``U`` up to rounding. ``U`` must satisfy ``U^TU=I_p``.

With ``U=[U_{up};U_{lo}]`` and the SVD ``U_{up}=Q_1\\Sigma Q_2^T``, ``S_{11}=Q_1Q_2^T`` is the polar factor of ``U_{up}`` (Algorithm 2).
Then ``S_{11}^TU_{up}`` is symmetric positive semi-definite, ``K=I_p+S_{le}^TU=I_p+S_{11}^TU_{up}`` has eigenvalues in ``[1,2]``,
``A=A_S(U)=2K^{-T}\\textrm{Skew}(U^TS_{le})K^{-1}=0`` and ``B=B_S(U)=-S_{ri}^TUK^{-1}=-U_{lo}K^{-1}`` (Eq. 2).
=#
function Phi(U::AbstractMatrix{F};
             rtol::Real = sqrt(eps(F))) where {F<:AbstractFloat}

    n, p = size(U)
    p <= n ||
        throw(ArgumentError("Phi: the matrix must have no more columns ($p) than rows ($n)"))

    orth_err = norm(U' * U - I)
    orth_err < rtol ||
        throw(ArgumentError("Phi: the matrix is not orthonormal (‖UᵀU − I‖ = $orth_err ≥ rtol = $rtol); project it onto the Stiefel manifold first, e.g. by a QR or polar decomposition"))

    U_up = U[1:p, :]
    U_lo = U[p+1:end, :]

    fact = svd(U_up)
    S₁₁  = fact.U * fact.Vt                 # Q₁Q₂ᵀ, polar factor of U_up (Algorithm 2)
    K    = I + S₁₁' * U_up                  # I_p + S_leᵀU, symmetric, eigenvalues in [1, 2]
    A    = zeros(F, p, p)                   # A_S(U) = 2K⁻ᵀ Skew(UᵀS_le) K⁻¹ = 0 (Eq. 2)
    B    = n == p ? zeros(F, 0, p) : -U_lo / K   # B_S(U) = −S_riᵀU K⁻¹ (Eq. 2)

    return A, B, S₁₁
end

# ------------------------------------------------------------------
#  Block norm of the current V = [A -Bᵀ; B 0] (Eq. 6):
#  ‖V‖_block = ‖⟦V⟧₁₁‖₂ + ‖⟦V⟧₂₁‖₂ = ‖A‖₂ + ‖B‖₂, with A the skew part
#  actually used in Φ_S⁻¹. Cost O(np² + p³).
# ------------------------------------------------------------------
#=
    block_norm(l::BiMap)

Block norm ``\\Vert V\\Vert_{\\textrm{block}}=\\Vert\\llbracket V\\rrbracket_{11}\\Vert_2+\\Vert\\llbracket V\\rrbracket_{21}\\Vert_2=\\Vert A\\Vert_2+\\Vert B\\Vert_2`` (Eq. 6)
of the current coordinates ``V`` of the layer `l` (trivialization only). It costs ``O(np^2+p^3)``.
It is ``\\leq 1`` right after a recentering (Remark 2.3).
=#
function block_norm(l::BiMap{F}) where {F}
    _istriv(l) ||
        throw(ArgumentError("block_norm: the BiMap layer must be constructed with `optim=:trivialization`"))
    nA = opnorm(_Skew(l.A))
    nB = isempty(l.B) ? zero(F) : opnorm(l.B)
    return nA + nB
end

# ------------------------------------------------------------------
#  ALCP restarting condition, Eqs. (6) and (17), for one layer.
#  To be called once per optimizer update, after the update. It
#  increments the usage count of the current center point and returns
#  true if the center point must be updated:
#      ‖Ṽ‖_block > T   and   n − min(𝒩_ℓ) + 1 ≥ η(ℓ) = ⌊ℓ/τ⌋^θ
#  The cheap test on the usage count is done first.
# ------------------------------------------------------------------
#=
    alcp_check!(l::BiMap)

!!! tip
    This function is not needed to the user as it is called by [`alcp!`](@ref). 

alcp_check! has a side effect: it increments the layer’s usage counter. A user who calls it for inspection, 
and then calls alcp as well, advances the counter twice per step. That makes the dwell time η(ℓ) in Eq. (17) too permissive.
It only returns whether to recenter. It does not recenter or reset the optimizer, so using it alone does nothing useful.

The one legitimate case: no Flux/Optimisers
alcp lives in the extension, which needs Flux and Optimisers. 
Someone using FluxSPDlayers with another optimizer loop (Optim.jl, Lux with its own state, a hand-written Adam, 
Enzyme with custom updates) would do the following themselves:

julia
# after each parameter update of layer l
if alcp_check!(l)
    recenter_stiefel!(l)
    # reset the moments of l.A and l.B in their own optimizer
end


Advance by one iteration the ALCP strategy ─ Algorithm 1 of [kume2024](@cite) ─  for the layer `l` and return `true` 
if the restarting condition of Eq. (17) therein holds,
that is, if the center point should be updated by [`recenter_stiefel!`](@ref):

``\\Vert\\widetilde V\\Vert_{\\textrm{block}} > T\\quad\\textrm{and}\\quad n-\\min(\\mathcal{n}_\\ell)+1\\geq\\eta(\\ell)=\\lfloor\\ell/\\tau\\rfloor^{\\theta}``

It must be called once per optimizer update, after the update, since it increments the usage count of the current center point.
It returns `false` and does nothing if `l` is not constructed with `optim=:trivialization`.
=#
function alcp_check!(l::BiMap)
    _istriv(l) || return false
    s = l.alcp
    s.usage += 1
    return s.usage >= η(s.ℓ, s.τ, s.θ) && block_norm(l) > s.T
end

# ------------------------------------------------------------------
#  ALCP step on a whole model (extension of this function is
#  provided by the Flux/Optimisers extension, where the optimizer
#  state is available)
# ------------------------------------------------------------------
"""
```julia
alcp!(opt_state, model; 
    domain::Union{Nothing,Integer,AbstractVector{<:Integer} = nothing)
```

One iteration of the **Adaptive Localized Cayley Parametrization** (ALCP) strategy ─ Algorithm 1 of [kume2024](@cite) ─ 
for all layers in `model` optimizing parameters on the Stiefel manifold. This effectively implement the ALCP calling it 
after each optimizer update. 
    
It has effect only on the [`BiMap`](@ref) and [`DA_BiMap`](@ref) layers
constructed with keyword `optim=:trivialization` (default). 

For example, for domain-agnostic models:    

```julia
using Flux, Zygote, SPDLayers
nrec = 0
...
l, grads = Flux.withgradient(m -> loss(m, x, y), net) # Duplicated(net) for Enzyme
Flux.update!(opt_state, net, grads[1])
nrec += alcp!(opt_state, net)
```

For domain-aware models:    

```julia
using Flux, Zygote, SPDLayers
nrec = 0
...
# training of domain d
l, grads = Flux.withgradient(model -> loss(model, x, y, d), net) 
Flux.update!(opt_state, net, grads[1])
nrec += alcp!(opt_state, net; domain=d)         
```

See [SPDnet example](@ref "SPDnet") ─ [DASPnet example](@ref "DASPnet")

!!! tip
    For updating a model and calling alcp! at once, use the wrapper [`update_alcp!`](@ref).
    The use of `alcp!` is preferable only if you want to track the number of adaptations.

**Optional Keyword Arguments** 

`domain`: in domain-aware training, by default the ALCP is applied to all domains. 
This is adequate if the batch comes from all domains, or if the gradients are accumulated across all domains. 
If you use domain-specific batches, you will train the domains one-by-one.
In this case, use `domain=d` where `d` is the id of the domain, to apply ALCP only to the layers of domain `d`; 
any `DA_BiMap` layer is restricted to its domain `d`, the only one that has received a gradient, so that the usage 
counts of the other domains do not advance. 
You can also pass a vector of integers as `domain`, in which case the ALCP is applied to the domains listed in the vector.
This can be used, for example, to train a random subset of domains at a time or if you are masking domains.
The other layers of the model are treated as usual. 
Default = `nothing` (apply to all domains).
See the [DASPnet example](@ref).        

!!! details

    `opt_state` is the state tree built by `Flux.setup(rule, model)`; matching subtrees of the model and of the state can be passed instead, e.g., 
    referring to the [DASPnet example](@ref), `net.spd_layers` and `opt_state.spd_layers`, can be passed instead.

    For every `BiMap` layer, including all those contained in [`DA_BiMap`](@ref) layers, constructed with `optim=:trivialization` (default), 
    `alcp!` calls internal function `alcp_check!`, which tests the restarting condition of Eq. (17) in the paper; if it holds,
    it calls [`recenter_stiefel!`](@ref), which recenters the layer and restarts the optimizer for the parameters 
    ``.A`` and ``.B`` of the layer. This resets the optimizer state, keeping the learning rate.

    Layers with another `optim` are left alone. If the model contains no layer for which `isstiefel` is `true`, 
    `alcp!` does nothing and prints a warning (once).

    Return the number of layers that have been recentered.

    The parameters ``T``, ``\\tau`` and ``\\theta`` of the restarting condition are set per layer by the 
    keyword arguments of the [`BiMap`](@ref) constructor.

"""
function alcp! end


# ------------------------------------------------------------------
#  Dynamic re-centering (trivialization only): recompute (A, B, S₁₁)
#  from the current U = Φ_S⁻¹(V), which is left unchanged (Algorithm 1,
#  lines 9-14). A = 0 afterwards. The ALCP state is updated:
#  ℓ ← ℓ + 1 and the usage count of the new center is reset.
#  The moments of the optimizer must be reset by the caller
#  (see recset_stiefel! in common.jl).
# ------------------------------------------------------------------
"""
```julia
function recenter_stiefel!(layer::Union{BiMap, DA_Bimap}) 
function recenter_stiefel!(layers::Union{Tuple, NamedTuple, Flux.Chain})  
```

!!! tip
    This function is not needed in general as it is called by [`alcp!`](@ref) and [`update_alcp!`](@ref). It can be useful only
    if a stochastic gradient descent (SGD) without momentum is used, or if you need to reset the optimizer yourself.

Recentering for the localized Cayley parametrization [kume2024](@cite). This is to be used with
layers optimizing onto the Stiefel manifold, that is, [`BiMap`](@ref) and [`DA_BiMap`](@ref). 
    
If the argument is a tuple, a named tuple or a [Flux.Chain](https://fluxml.ai/Flux.jl/stable/reference/models/layers/#Flux.Chain), 
`recenter_stiefel!` is executed only for the layers therein for which [`isstiefel`](@ref) returns true.

It has effect only on the [`BiMap`](@ref) and [`DA_BiMap`](@ref) layers
constructed with keyword `optim=:trivialization` (default). 

See [SPDnet example](@ref "SPDnet example") and [DASPnet example](@ref "DASPnet example").
"""
function recenter_stiefel!(l::BiMap)

    _istriv(l) ||
        throw(ArgumentError("recenter_stiefel!: the BiMap layer must be constructed with `optim=:trivialization`"))

    A, B, S₁₁ = Phi(Phi_inv(l.A, l.B, l.S₁₁))
    l.A   .= A
    l.B   .= B
    l.S₁₁ .= S₁₁
    l.alcp.ℓ     += 1
    l.alcp.usage  = 0

    return nothing
end

# ------------------------------------------------------------------
#  Retraction onto the Stiefel manifold (direct parametrization only,
#  for use with a Euclidean optimizer)
# ------------------------------------------------------------------
"""
```julia
function retract_stiefel!(l::BiMap; method::Symbol = :qr)

function retract_stiefel!(DA_l::DA_BiMap; method::Symbol = :qr)
```

Retract on the Stiefel manifold the matrix in the field `.U` of a [`BiMap`](@ref) layer, or of all 
BiMap layers contained in a [`DA_BiMap`](@ref) layer.

It has always effect, it does not matter the keyword `optim` used upon construction of the layers.

!!! tip
    This function is not needed in general as, by default, the orthonormal matrix learnt by a BiMap layer is parametrized differently.
    It can be useful for using a direct parametrization, for example, for learning a matrix by AD and perform periodic retraction.

By default the retraction is obtained by the *QR* decomposition. If `method=:polar`, it is obtained
by the *polar* decomposition. The latter is more costly, but the retraction has the property of being the
closest orthonormal matrix according to the Euclidean metric.

"""
function retract_stiefel!(l::BiMap; method::Symbol = :qr)

    _istriv(l) &&
        throw(ArgumentError("retract_stiefel!: the BiMap layer was constructed with `optim=:trivialization`, which is always on the Stiefel manifold"))

    if method === :qr
        l.U .= _bimap_qr(l.U)
    elseif method === :polar
        S = svd(l.U)
        l.U .= S.U * S.Vt
    else
        throw(ArgumentError("retract_stiefel!: unsupported retraction method $method"))
    end

    return nothing
end


# ------------------------------------------------------------------
#  Diagnostic: how far UᵀU is from I (both modes)
# ------------------------------------------------------------------
function orthogonality_error(l::BiMap)
    U = _bimap_U(l)
    return norm(U' * U - I)
end


# ==================================================================
#   Batched bilinear map  Y_k = Uᵀ X_k U
# ==================================================================

# ------------------------------------------------------------------
#  Split 1:nb into as many contiguous ranges as threads
# ------------------------------------------------------------------
function _bimap_chunks(nb::Int)
    nc = max(1, min(nb, Threads.nthreads()))
    return [(1 + ((c - 1) * nb) ÷ nc):((c * nb) ÷ nc) for c in 1:nc]
end

# ------------------------------------------------------------------
#  Forward of the matrices k ∈ rng of the batch, written in place in
#  the slices k of Y: Y_k = Uᵀ (X_k U), with the upper triangle
#  mirrored onto the lower one. W is a private n×p workspace.
#  Different k touch disjoint memory, so it is safe to call it from
#  several threads on disjoint ranges.
# ------------------------------------------------------------------
function _bimap_forward_range!(Y, X, U, rng)

    F = eltype(U)
    n, p = size(U)
    W = Matrix{F}(undef, n, p)

    for k in rng
        Yk = @view Y[:,:,k]
        mul!(W, @view(X[:,:,k]), U)         # X U
        mul!(Yk, U', W)                     # Uᵀ X U
        @inbounds for j in 1:p, i in (j + 1):p
            Yk[i, j] = Yk[j, i]
        end
    end

    return nothing
end

# ------------------------------------------------------------------
#  Batched forward pass - allocates the batch output once. If
#  threaded is true the batch is multithreaded.
# ------------------------------------------------------------------
function _bimap_forward_batch(X::AbstractArray{F,3}, U::AbstractMatrix{F},
                              threaded::Bool) where {F<:AbstractFloat}

    n, p = size(U)
    (size(X, 1) == n && size(X, 2) == n) ||
        throw(DimensionMismatch("BiMap: the input matrices are of size ($(size(X, 1)), $(size(X, 2))) but the layer expects order $n"))

    nb = size(X, 3)
    Y  = similar(X, p, p, nb)

    if threaded
        chunks = _bimap_chunks(nb)
        Threads.@threads for c in eachindex(chunks)
            _bimap_forward_range!(Y, X, U, chunks[c])
        end
    else
        _bimap_forward_range!(Y, X, U, 1:nb)
    end

    return Y
end

# ------------------------------------------------------------------
#  Pullback of the matrices k ∈ rng of the batch. It writes X̄ in the
#  slices k and ADDS the contribution of the matrices to Ū (an n×p
#  accumulator, private to the thread):
#     Ȳₛ = (Ȳ + Ȳᵀ)/2,  V = U Ȳₛ
#     X̄ₖ = V Uᵀ
#     Ū += 2 Xₖ V
#  V is shared by the two terms (here V is a work matrix, not the
#  Cayley coordinates). Same thread-safety as above, provided that
#  each thread has its own Ū.
# ------------------------------------------------------------------
function _bimap_pullback_range!(X̄, Ū, X, Ȳ, U, rng)

    F = eltype(U)
    n, p = size(U)
    V  = Matrix{F}(undef, n, p)
    Ȳs = Matrix{F}(undef, p, p)

    for k in rng
        Ȳk = @view Ȳ[:,:,k]
        @inbounds for j in 1:p, i in 1:p
            Ȳs[i, j] = (Ȳk[i, j] + Ȳk[j, i]) / 2
        end

        mul!(V, U, Ȳs)                                      # U Ȳₛ
        mul!(@view(X̄[:,:,k]), V, U')                        # X̄ₖ = U Ȳₛ Uᵀ
        mul!(Ū, @view(X[:,:,k]), V, 2one(F), one(F))        # Ū += 2 Xₖ U Ȳₛ
    end

    return nothing
end

# ------------------------------------------------------------------
#  Public batched forward function, with custom ChainRules adjoint
# ------------------------------------------------------------------
bimap_batch(X::AbstractArray{F,3}, U::AbstractMatrix{F},
            threaded::Bool) where {F<:AbstractFloat} =
    _bimap_forward_batch(X, U, threaded)

function ChainRulesCore.rrule(::typeof(bimap_batch),
                              X::AbstractArray{F,3},
                              U::AbstractMatrix{F},
                              threaded::Bool) where {F<:AbstractFloat}

    Y  = _bimap_forward_batch(X, U, threaded)
    n, p = size(U)
    nb = size(X, 3)

    function bimap_batch_pullback(ΔY)
        Ȳ = ChainRulesCore.unthunk(ΔY)
        X̄ = similar(X)

        if threaded
            # one accumulator per chunk to avoid data races, then reduce
            chunks = _bimap_chunks(nb)
            Ūparts = [zeros(F, n, p) for _ in eachindex(chunks)]
            Threads.@threads for c in eachindex(chunks)
                _bimap_pullback_range!(X̄, Ūparts[c], X, Ȳ, U, chunks[c])
            end
            Ū = sum(Ūparts)
        else
            Ū = zeros(F, n, p)
            _bimap_pullback_range!(X̄, Ū, X, Ȳ, U, 1:nb)
        end

        return NoTangent(), X̄, Ū, NoTangent()
    end

    return Y, bimap_batch_pullback
end
