# ==============================================================
#   Test unit for BiMap (layer on the Stiefel manifold) and for
#   the functions that go with it:
#     Phi, Phi_inv, block_norm, η, alcp_check!, orthogonality_error, _bimap_qr,
#     recenter_stiefel!, retract_stiefel!, recset_stiefel!, alcp!, update_alcp!
#
#   Y = Uᵀ X U,   U ∈ St(p, n)
#   trivialization: U = Φ_S⁻¹(V) = S (I − V)(I + V)⁻¹ I_{n×p},  V = [A −Bᵀ; B 0],
#                   S = diag(S₁₁, I_{n−p})   (Kume & Yamada, IEEE Access 2024)
#
#   Assumes (as in runtests.jl): Test, LinearAlgebra, Random, Flux, Zygote,
#   FluxSPDlayers are loaded; ChainRulesCore is bound (NoTangent, rrule);
#   `test_rrule` is imported; the symbols listed in the header of runtests.jl
#   are imported from FluxSPDlayers (bimap_batch, Phi, Phi_inv, block_norm, alcp_check!,
#   η, orthogonality_error, _bimap_qr, _istriv); `random_spd_batch` is defined.
#   The Flux extension (FluxSPDlayersFluxExt) is active since Flux is loaded.
# ==============================================================

# ------------------------------------------------------------
# Helpers (prefixed `bm_` to avoid clashes with other test files)
# ------------------------------------------------------------

bm_skew(A::AbstractMatrix) = (A - A') / 2
bm_symb(X) = (X .+ permutedims(X, (2, 1, 3))) ./ 2

# Central finite-difference gradient of a scalar function f at array x
function bm_fd_grad(f, x::AbstractArray{<:Real}; h = 1e-6)
    g = similar(x, Float64)
    xp = copy(x)
    for i in eachindex(x)
        xi = xp[i]
        xp[i] = xi + h; fp = f(xp)
        xp[i] = xi - h; fm = f(xp)
        xp[i] = xi
        g[i] = (fp - fm) / (2h)
    end
    return g
end

# Random n×p matrix with orthonormal columns
bm_randU(::Type{T}, n, p) where {T} = Matrix{T}(Matrix(qr(randn(T, n, p)).Q)[:, 1:p])
bm_randU(n, p) = bm_randU(Float64, n, p)

# Independent implementation of Eq. (4): U = S (I − V)(I + V)⁻¹ I_{n×p}, V = [Skew(A) −Bᵀ; B 0]
function bm_cayley(A, B, S11)
    T = eltype(A)
    p = size(A, 1)
    m = size(B, 1)
    n = p + m
    V = zeros(T, n, n)
    V[1:p, 1:p] = bm_skew(A)
    if m > 0
        V[1:p, p+1:n] = -B'
        V[p+1:n, 1:p] = B
    end
    S = zeros(T, n, n)
    S[1:p, 1:p] = S11
    for i in p+1:n; S[i, i] = one(T); end
    In = Matrix{T}(I, n, n)
    return (S * ((In - V) / (In + V)))[:, 1:p]
end

# Independent forward pass Y_k = Uᵀ X_k U
function bm_expected(X::AbstractArray{T,3}, U) where {T}
    p = size(U, 2)
    Y = zeros(T, p, p, size(X, 3))
    for k in axes(X, 3)
        Y[:, :, k] = U' * X[:, :, k] * U
    end
    return Y
end

# Independent reference pullback of the bilinear map
function bm_expected_pullback(X::AbstractArray{T,3}, U, Ȳ) where {T}
    X̄ = similar(X)
    Ū = zeros(T, size(U))
    for k in axes(X, 3)
        Ys = (Ȳ[:, :, k] + Ȳ[:, :, k]') / 2
        X̄[:, :, k] = U * Ys * U'
        Ū += 2 * X[:, :, k] * U * Ys
    end
    return X̄, Ū
end

# Run the custom rrules by hand
bm_rule(X, U, threaded = false) = ChainRulesCore.rrule(bimap_batch, X, U, threaded)

# Loss used for finite differences
bm_loss(X, U, Ȳ) = sum(Ȳ .* bimap_batch(X, U, false))

# Wrappers exposing only the differentiable arguments (the rest are keywords, so that
# FiniteDifferences never has to perturb them)
bm_fwd(X, U; threaded) = bimap_batch(bm_symb(X), U, threaded)

function ChainRulesCore.rrule(::typeof(bm_fwd), X, U; threaded)
    Y, pb = ChainRulesCore.rrule(bimap_batch, bm_symb(X), U, threaded)
    function bm_fwd_pullback(Ȳ)
        _, X̄, Ū, _ = pb(Ȳ)
        return ChainRulesCore.NoTangent(), bm_symb(X̄), Ū
    end
    return Y, bm_fwd_pullback
end

bm_phiinv(A, B; S11) = Phi_inv(A, B, S11)

function ChainRulesCore.rrule(::typeof(bm_phiinv), A, B; S11)
    U, pb = ChainRulesCore.rrule(Phi_inv, A, B, S11)
    function bm_phiinv_pullback(Ū)
        _, Ā, B̄, _ = pb(Ū)
        return ChainRulesCore.NoTangent(), Ā, B̄
    end
    return U, bm_phiinv_pullback
end

# Make the block norm of a trivialized layer equal to `target` (A = 0, ‖B‖₂ = target)
function bm_inflate!(l, target)
    l.A .= 0
    isempty(l.B) || (l.B .*= target / opnorm(l.B))
    return l
end

# One training step of a model on the loss Σ Y², with the optimizer state `st`
function bm_step!(net, st, X)
    _, g = Flux.withgradient(m -> sum(abs2, m(X)), net)
    Flux.update!(st, net, g[1])
    return nothing
end

# A small model with one BiMap followed by a ReEig
bm_net(; kwargs...) = Flux.Chain(BiMap(5, 3; kwargs...), ReEig())

const bm_Leaf = Flux.Optimisers.Leaf

# ------------------------------------------------------------
# BiMap tests
# ------------------------------------------------------------

@testset "BiMap" begin

    Random.seed!(1234)

    # ========================================================
    @testset "Constructors" begin

        # Defaults: trivialization
        l = BiMap(5, 3)
        @test l isa BiMap{Float64}
        @test l isa FluxSPDlayers.DomainAgnosticLayer
        @test l.n == 5 && l.p == 3
        @test l.optim === :trivialization
        @test _istriv(l)
        @test !l.threaded
        @test size(l.U) == (0, 0) && size(l.U_old) == (0, 0)
        @test size(l.A) == (3, 3) && l.A == zeros(3, 3)
        @test size(l.B) == (2, 3)
        @test size(l.S₁₁) == (3, 3)
        @test l.S₁₁' * l.S₁₁ ≈ I
        @test l.alcp.T == 1.5 && l.alcp.τ == 1 && l.alcp.θ == 1
        @test l.alcp.ℓ == 0 && l.alcp.usage == 0
        U = learnable(l).U
        @test size(U) == (5, 3)
        @test U' * U ≈ I
        @test orthogonality_error(l) < 1e-12

        # Pair constructor
        lp = BiMap(6 => 2)
        @test lp isa BiMap{Float64} && lp.n == 6 && lp.p == 2
        @test dims(lp) == (6, 2)

        # Initialization :eye
        le = BiMap(5, 3; init = :eye)
        @test learnable(le).U ≈ [Matrix(1.0I, 3, 3); zeros(2, 3)]
        @test le.A == zeros(3, 3)
        @test le.B ≈ zeros(2, 3) atol = 1e-12

        # Initialization from a matrix
        U0 = bm_randU(5, 3)
        li = BiMap(5, 3; init = U0)
        @test learnable(li).U ≈ U0
        @test li.A ≈ zeros(3, 3) atol = 1e-12            # A = 0 right after the initialization
        ld0 = BiMap(5, 3; init = U0, optim = :direct)
        @test ld0.U ≈ U0

        # the size of the init matrix prevails, with a warning
        U1 = bm_randU(4, 2)
        l1 = @test_logs (:warn, r"do not match") BiMap(5, 3; init = U1)
        @test dims(l1) == (4, 2)

        # p = n
        lsq = BiMap(4, 4)
        @test size(lsq.B) == (0, 4)
        @test learnable(lsq).U' * learnable(lsq).U ≈ I
        # p = 1
        @test BiMap(5, 1) isa BiMap

        # Direct parametrization
        ldir = BiMap(5, 3; optim = :direct)
        @test ldir.optim === :direct
        @test !_istriv(ldir)
        @test size(ldir.U) == (5, 3)
        @test ldir.U' * ldir.U ≈ I
        @test ldir.U_old == ldir.U && ldir.U_old !== ldir.U       # a copy
        @test size(ldir.A) == (0, 0) && size(ldir.B) == (0, 0) && size(ldir.S₁₁) == (0, 0)
        @test learnable(ldir).U === ldir.U
        @test BiMap(5, 3; optim = :direct, init = :eye).U ≈ [Matrix(1.0I, 3, 3); zeros(2, 3)]

        # Float32
        l32 = BiMap(5, 3; type = Float32)
        @test l32 isa BiMap{Float32}
        @test eltype(l32.A) == Float32 && eltype(l32.B) == Float32 && eltype(l32.S₁₁) == Float32
        @test eltype(learnable(l32).U) == Float32
        @test orthogonality_error(l32) < 1e-5
        @test eltype(BiMap(5, 3; type = Float32, optim = :direct).U) == Float32

        # ALCP parameters
        lc = BiMap(5, 3; T = 2, τ = 3, θ = 2, threaded = true)
        @test lc.alcp.T === 2.0 && lc.alcp.τ == 3 && lc.alcp.θ == 2
        @test lc.threaded

        # Invalid arguments
        @test_throws ArgumentError BiMap(3, 5)                    # p > n
        @test_throws ArgumentError BiMap(3, 0)
        @test_throws ArgumentError BiMap(5, 3; init = :unknown)
        @test_throws ArgumentError BiMap(4, 2; init = randn(4, 2))        # not orthonormal
        @test_throws ArgumentError BiMap(2, 3; init = randn(2, 3))        # more columns than rows
        @test_throws ArgumentError BiMap(5, 3; T = 0)
        @test_throws ArgumentError BiMap(5, 3; T = -1.0)
        @test_throws ArgumentError BiMap(5, 3; τ = 0)
        @test_throws ArgumentError BiMap(5, 3; θ = 0)

        # Distinct layers do not share parameter storage
        la, lb = BiMap(5, 3), BiMap(5, 3)
        la.A .= 5.0; la.alcp.ℓ = 7
        @test all(lb.A .== 0.0) && lb.alcp.ℓ == 0
    end

    # ========================================================
    @testset "Metadata: dims, parameters, learnable, show, Flux" begin
        for optim in (:trivialization, :direct)
            l = BiMap(6, 2; optim = optim)
            @test dims(l) == (6, 2)
            @test parameters(l) == 12
            p = learnable(l)
            @test p isa NamedTuple
            @test keys(p) == (:U,)
            @test size(p.U) == (6, 2)
            @test p.U' * p.U ≈ I
        end

        # in trivialization mode U is materialized from (A, B, S₁₁)
        l = BiMap(6, 2)
        l.A .= randn(2, 2); l.B .= randn(4, 2)
        @test learnable(l).U ≈ bm_cayley(l.A, l.B, l.S₁₁)

        s = sprint(show, BiMap(5, 3))
        @test occursin("BiMap layer", s)
        @test occursin("ALCP: T=1.5, τ=1, θ=1", s)
        @test occursin("Stiefel (5, 3)", s)
        @test occursin("direct parametrization", sprint(show, BiMap(5, 3; optim = :direct)))

        # trainable parameters (Flux extension)
        lt = BiMap(5, 3)
        tr_ = Flux.trainable(lt)
        @test keys(tr_) == (:A, :B)
        @test tr_.A === lt.A && tr_.B === lt.B
        ldr = BiMap(5, 3; optim = :direct)
        @test keys(Flux.trainable(ldr)) == (:U,)
        @test Flux.trainable(ldr).U === ldr.U

        # the optimizer state holds the leaves of A and B only
        st = Flux.setup(Flux.Adam(0.01), lt)
        @test st.A isa bm_Leaf && st.B isa bm_Leaf
        @test isdefined(FluxSPDlayers, :isstiefel) || true
        @test FluxSPDlayers.isstiefel(lt) == true
    end

    # ========================================================
    @testset "Cayley parametrization: Phi and Phi_inv" begin

        for (n, p) in ((5, 3), (4, 4), (6, 1), (4, 3), (8, 2)), init in (:rand, :eye)
            U0 = init === :eye ? Matrix(1.0I, n, p) : bm_randU(n, p)
            A, B, S11 = Phi(U0)

            @test size(A) == (p, p)
            @test size(B) == (n - p, p)
            @test size(S11) == (p, p)

            # A = 0 (Eq. 2 with the center of Algorithm 2), S₁₁ orthogonal
            @test A ≈ zeros(p, p) atol = 1e-12
            @test S11' * S11 ≈ I
            # S₁₁ is the polar factor of U_up: S₁₁ᵀ U_up is symmetric positive semi-definite
            Uup = U0[1:p, :]
            Q = S11' * Uup
            @test Q ≈ Q' atol = 1e-12
            @test minimum(eigvals(Symmetric((Q + Q') / 2))) ≥ -1e-12
            # K = I + S₁₁ᵀ U_up has its eigenvalues in [1, 2]
            λK = eigvals(Symmetric(I + (Q + Q') / 2))
            @test all(1 - 1e-10 .≤ λK .≤ 2 + 1e-10)

            # round trip
            @test Phi_inv(A, B, S11) ≈ U0 atol = 1e-10

            # block norm ≤ 1 right after the transform (Remark 2.3)
            nb_ = opnorm(bm_skew(A)) + (isempty(B) ? 0.0 : opnorm(B))
            @test nb_ ≤ 1 + 1e-10

            # independent implementation of Eq. (4)
            @test Phi_inv(A, B, S11) ≈ bm_cayley(A, B, S11) atol = 1e-10
        end

        # Phi_inv: for ANY (A, B), U is exactly on the Stiefel manifold
        for (n, p) in ((5, 3), (4, 4), (6, 1), (7, 2)), s in (0.1, 1.0, 10.0)
            A, B = s .* randn(p, p), s .* randn(n - p, p)
            S11 = Matrix(qr(randn(p, p)).Q)
            U = Phi_inv(A, B, S11)
            @test size(U) == (n, p)
            @test U' * U ≈ I atol = 1e-10
            # agrees with Eq. (4) written with the n×n matrices
            @test U ≈ bm_cayley(A, B, S11) atol = 1e-9
            # only the skew-symmetric part of A is used
            @test Phi_inv(bm_skew(A), B, S11) ≈ U
        end

        # (A, B) = (0, 0): U = [S₁₁; 0], the center point
        S11 = Matrix(qr(randn(3, 3)).Q)
        @test Phi_inv(zeros(3, 3), zeros(2, 3), S11) ≈ [S11; zeros(2, 3)]

        # a symmetric part added to A does not change U
        A, B = randn(3, 3), randn(2, 3)
        Sym = randn(3, 3); Sym = Sym + Sym'
        @test Phi_inv(A + Sym, B, S11) ≈ Phi_inv(A, B, S11)

        # very large B: still on the manifold (singular-point regime of the naive Cayley transform)
        Ubig = Phi_inv(zeros(3, 3), 1e4 .* randn(2, 3), S11)
        @test norm(Ubig' * Ubig - I) < 1e-5                # ‖B‖ ~ 1e4: M is ill-conditioned (cond ~ 1e8)

        # Phi: the matrix must be orthonormal and tall
        @test_throws ArgumentError Phi(randn(4, 2))
        @test_throws ArgumentError Phi(randn(2, 3))
        Unear = bm_randU(5, 2) .+ 1e-5 .* randn(5, 2)
        @test_throws ArgumentError Phi(Unear)
        A_, B_, S_ = Phi(Unear; rtol = 1e-3)
        @test size(B_) == (3, 2)

        # Float32
        U32 = bm_randU(Float32, 5, 3)
        A32, B32, S32 = Phi(U32)
        @test eltype(A32) == Float32 && eltype(B32) == Float32 && eltype(S32) == Float32
        Up32 = Phi_inv(A32, B32, S32)
        @test eltype(Up32) == Float32
        @test Up32 ≈ U32 atol = 1e-4
        @test norm(Up32' * Up32 - I) < 1e-4
        @test_throws MethodError Phi_inv(A32, Float64.(B32), S32)
    end

    # ========================================================
    @testset "Cayley parametrization: backward pass of Phi_inv" begin

        for (n, p) in ((5, 3), (6, 1), (4, 3))
            A, B = 0.7 .* randn(p, p), 0.7 .* randn(n - p, p)
            S11 = Matrix(qr(randn(p, p)).Q)
            Ū = randn(n, p)

            U, pb = ChainRulesCore.rrule(Phi_inv, A, B, S11)
            @test U ≈ Phi_inv(A, B, S11)
            out = pb(Ū)
            @test length(out) == 4
            @test out[1] isa ChainRulesCore.NoTangent
            @test out[4] isa ChainRulesCore.NoTangent
            Ā, B̄ = out[2], out[3]
            @test size(Ā) == (p, p) && size(B̄) == (n - p, p)

            # Ā is exactly skew-symmetric
            @test Ā ≈ -Ā' atol = 1e-12
            @test maximum(abs.(Ā + Ā')) < 1e-12

            # finite differences (raw A, only Skew(A) acts)
            loss(A_, B_) = sum(Ū .* Phi_inv(A_, B_, S11))
            @test Ā ≈ bm_fd_grad(a -> loss(a, B), A) rtol = 1e-5 atol = 1e-7
            @test B̄ ≈ bm_fd_grad(b -> loss(A, b), B) rtol = 1e-5 atol = 1e-7

            # thunked cotangent accepted
            out3 = pb(ChainRulesCore.@thunk(Ū))
            @test out3[2] ≈ Ā && out3[3] ≈ B̄

            # linearity in the cotangent
            Ū2 = randn(n, p)
            o2 = pb(Ū2); o12 = pb(2 .* Ū .+ 3 .* Ū2)
            @test o12[2] ≈ 2 .* Ā .+ 3 .* o2[2]
            @test o12[3] ≈ 2 .* B̄ .+ 3 .* o2[3]
        end

        # p = n: B is empty, only A has a gradient
        S11 = Matrix(qr(randn(3, 3)).Q)
        A, B = randn(3, 3), zeros(0, 3)
        Ū = randn(3, 3)
        _, pb = ChainRulesCore.rrule(Phi_inv, A, B, S11)
        _, Ā, B̄, _ = pb(Ū)
        @test size(B̄) == (0, 3)
        @test Ā ≈ bm_fd_grad(a -> sum(Ū .* Phi_inv(a, B, S11)), A) rtol = 1e-5 atol = 1e-7

        # ChainRulesTestUtils
        for (n, p) in ((5, 3), (4, 2))
            S11 = Matrix(qr(randn(p, p)).Q)
            test_rrule(bm_phiinv, randn(p, p), randn(n - p, p);
                       fkwargs = (S11 = S11,), check_inferred = false, rtol = 1e-6, atol = 1e-6)
        end

        # Float32 keeps the type
        U32 = bm_randU(Float32, 5, 3)
        A32, B32, S32 = Phi(U32)
        _, pb32 = ChainRulesCore.rrule(Phi_inv, A32, B32, S32)
        o32 = pb32(randn(Float32, 5, 3))
        @test eltype(o32[2]) == Float32 && eltype(o32[3]) == Float32
    end

    # ========================================================
    @testset "Forward pass" begin
        nb = 4
        for (n, p) in ((5, 3), (4, 4), (6, 1), (4, 2)), optim in (:trivialization, :direct),
            threaded in (false, true)

            X = random_spd_batch(Float64, n, nb)
            l = BiMap(n, p; optim = optim, threaded = threaded)
            if optim === :trivialization                 # generic (A, B)
                l.A .= randn(p, p); l.B .= randn(n - p, p)
            end
            U = learnable(l).U
            Y = l(X)

            @test size(Y) == (p, p, nb)
            @test eltype(Y) == Float64
            @test all(isfinite, Y)

            # agrees with the independent reference
            @test Y ≈ bm_expected(X, U)
            @test bimap_batch(X, U, threaded) ≈ Y

            for k in 1:nb
                Xk, Yk = X[:, :, k], Y[:, :, k]
                @test issymmetric(Yk)
                @test minimum(eigvals(Symmetric(Yk))) > 0
                # interlacing: the spectrum of Y lies within the spectrum of X
                λx, λy = eigvals(Symmetric(Xk)), eigvals(Symmetric(Yk))
                @test λy[1] ≥ λx[1] - 1e-10
                @test λy[end] ≤ λx[end] + 1e-10
                @test tr(Yk) ≤ tr(Xk) + 1e-10
                if p == n                                   # orthogonal congruence: same spectrum
                    @test λy ≈ λx
                end
            end
        end

        n, p = 5, 3
        X = random_spd_batch(Float64, n, nb)
        l = BiMap(n, p)
        l.A .= randn(p, p); l.B .= randn(n - p, p)
        U = learnable(l).U

        # Input is not mutated, output does not alias input
        Xc = copy(X)
        Y = l(X)
        @test X == Xc
        Y .= 0
        @test X == Xc

        # Identity and scalar matrices
        Id = repeat(Matrix(1.0I, n, n), 1, 1, 2)
        @test l(Id) ≈ repeat(Matrix(1.0I, p, p), 1, 1, 2)
        @test l(3.0 .* Id) ≈ repeat(3.0 .* Matrix(1.0I, p, p), 1, 1, 2)

        # :eye initialization extracts the leading block of X
        le = BiMap(n, p; init = :eye)
        @test le(X) ≈ X[1:p, 1:p, :]

        # Trivialization and direct parametrizations agree when initialized with the same U
        U0 = bm_randU(n, p)
        @test BiMap(n, p; init = U0)(X) ≈ BiMap(n, p; init = U0, optim = :direct)(X)

        # Homogeneity and additivity (linear in X)
        for c in (1e-3, 0.37, 4.2, 1e3)
            @test l(c .* X) ≈ c .* l(X)
        end
        X2 = random_spd_batch(Float64, n, nb)
        @test l(X .+ X2) ≈ l(X) .+ l(X2)

        # Congruence by an orthogonal matrix Q acts on U: Y(QXQᵀ; U) = Y(X; QᵀU)
        Q = Matrix(qr(randn(n, n)).Q)
        XQ = similar(X)
        for k in 1:nb; XQ[:, :, k] = Q * X[:, :, k] * Q'; end
        @test bimap_batch(XQ, U, false) ≈ bimap_batch(X, Q' * U, false)

        # p = n: isometry of the affine-invariant metric (distances are preserved)
        lsq = BiMap(4, 4)
        lsq.A .= bm_skew(randn(4, 4))
        Xa, Xb = random_spd_batch(Float64, 4, 1), random_spd_batch(Float64, 4, 1)
        airm(P, Q_) = sqrt(sum(abs2, log.(eigvals(P \ Q_))))
        @test airm(lsq(Xa)[:, :, 1], lsq(Xb)[:, :, 1]) ≈ airm(Xa[:, :, 1], Xb[:, :, 1])

        # Batch independence
        Y = l(X)
        for k in 1:nb
            @test l(X[:, :, k:k])[:, :, 1] ≈ Y[:, :, k]
        end

        # Threaded and serial agree, also on batches of different sizes (chunking)
        for nbk in (1, 2, 3, 7, 60)
            Xk = random_spd_batch(Float64, n, nbk)
            lt = BiMap(n, p; threaded = true)
            ls = BiMap(n, p; init = learnable(lt).U)
            @test lt(Xk) ≈ ls(Xk)
        end

        # n = p = 1
        l11 = BiMap(1, 1)
        X1 = random_spd_batch(Float64, 1, 3)
        @test l11(X1) ≈ X1

        # Empty batch
        @test size(l(zeros(n, n, 0))) == (p, p, 0)
        @test size(BiMap(n, p; threaded = true)(zeros(n, n, 0))) == (p, p, 0)

        # Views (non-owning arrays) are accepted
        Xbig = random_spd_batch(Float64, n, 6)
        Xv = @view Xbig[:, :, 2:5]
        for threaded in (false, true)
            lv = BiMap(n, p; init = U, threaded = threaded)
            @test lv(Xv) ≈ lv(Xbig[:, :, 2:5])
        end

        # Chain of two layers: (7 → 4 → 2)
        ch = Flux.Chain(BiMap(7, 4), BiMap(4, 2))
        Xc7 = random_spd_batch(Float64, 7, 3)
        Yc = ch(Xc7)
        @test size(Yc) == (2, 2, 3)
        for k in 1:3
            @test isposdef(Symmetric(Yc[:, :, k]))
        end

        # Float32 forward
        X32 = random_spd_batch(Float32, n, 2)
        l32 = BiMap(n, p; type = Float32)
        l32.A .= Float32.(randn(p, p)); l32.B .= Float32.(randn(n - p, p))
        @test eltype(l32(X32)) == Float32
        @test all(isfinite, l32(X32))
        U32 = learnable(l32).U
        @test Float64.(l32(X32)) ≈ bm_expected(Float64.(X32), Float64.(U32)) rtol = 1e-4
    end

    # ========================================================
    @testset "Invalid inputs" begin
        # layer and input must share the floating-point type
        @test_throws MethodError BiMap(3, 2; type = Float32)(random_spd_batch(Float64, 3, 2))
        @test_throws MethodError BiMap(3, 2)(random_spd_batch(Float32, 3, 2))
        # the order of the input must match n
        @test_throws DimensionMismatch BiMap(5, 3)(random_spd_batch(Float64, 4, 2))
        @test_throws DimensionMismatch BiMap(5, 3; optim = :direct, threaded = true)(random_spd_batch(Float64, 6, 2))
    end

    # ========================================================
    @testset "Backward pass: bimap_batch formulas (rrule by hand)" begin
        n, p = 5, 3
        for nb in (1, 3, 7), threaded in (false, true)
            X = random_spd_batch(Float64, n, nb)
            U = randn(n, p)                          # the bilinear rule does not need orthonormality
            Ȳ = randn(p, p, nb)                      # deliberately NOT symmetric

            Y, pb = bm_rule(X, U, threaded)
            @test Y ≈ bimap_batch(X, U, threaded)

            out = pb(Ȳ)
            @test length(out) == 4
            @test out[1] isa ChainRulesCore.NoTangent
            @test out[4] isa ChainRulesCore.NoTangent
            X̄, Ū = out[2], out[3]
            @test size(X̄) == size(X) && size(Ū) == size(U)
            @test eltype(X̄) == Float64 && eltype(Ū) == Float64

            # agrees with the closed forms X̄ = U Ȳₛ Uᵀ, Ū = 2 Σ X U Ȳₛ
            X̄ref, Ūref = bm_expected_pullback(X, U, Ȳ)
            @test X̄ ≈ X̄ref
            @test Ū ≈ Ūref
            for k in 1:nb
                @test issymmetric(X̄[:, :, k]) || X̄[:, :, k] ≈ X̄[:, :, k]'
            end

            # only the symmetric part of Ȳ matters
            o2 = pb(bm_symb(Ȳ))
            @test o2[2] ≈ X̄ && o2[3] ≈ Ū

            # thunked cotangent accepted
            o3 = pb(ChainRulesCore.@thunk(Ȳ))
            @test o3[2] ≈ X̄ && o3[3] ≈ Ū
        end

        # Threaded and serial pullbacks agree, also on a larger batch
        Xl = random_spd_batch(Float64, n, 60)
        Ul = randn(n, p)
        Ȳl = randn(p, p, 60)
        os = bm_rule(Xl, Ul, false)[2](Ȳl)
        ot = bm_rule(Xl, Ul, true)[2](Ȳl)
        @test ot[2] ≈ os[2]
        @test ot[3] ≈ os[3]

        # Ū sums over the batch
        X = random_spd_batch(Float64, n, 4)
        Ȳ = randn(p, p, 4)
        o = bm_rule(X, Ul[:, 1:p], false)[2](Ȳ)
        Usum = zeros(n, p)
        for k in 1:4
            ok = bm_rule(X[:, :, k:k], Ul[:, 1:p], false)[2](Ȳ[:, :, k:k])
            @test ok[2][:, :, 1] ≈ o[2][:, :, k]
            Usum .+= ok[3]
        end
        @test o[3] ≈ Usum

        # Orthonormal U: X̄ is the congruence by U of the cotangent; if Ȳ = I then Ū = 2 Σ X U
        U = bm_randU(n, p)
        _, X̄, Ū, _ = bm_rule(X, U, false)[2](repeat(Matrix(1.0I, p, p), 1, 1, 4))
        @test Ū ≈ 2 .* sum(X[:, :, k] * U for k in 1:4)
        for k in 1:4
            @test X̄[:, :, k] ≈ U * U'
        end

        # views
        Xbig = random_spd_batch(Float64, n, 6)
        Xv = @view Xbig[:, :, 2:5]
        Ȳv = randn(p, p, 4)
        oref = bm_rule(Xbig[:, :, 2:5], U, false)[2](Ȳv)
        for threaded in (false, true)
            ov = bm_rule(Xv, U, threaded)[2](Ȳv)
            @test ov[2] ≈ oref[2] && ov[3] ≈ oref[3]
        end

        # empty batch
        for threaded in (false, true)
            _, pb0 = bm_rule(zeros(n, n, 0), U, threaded)
            o0 = pb0(zeros(p, p, 0))
            @test size(o0[2]) == (n, n, 0)
            @test o0[3] == zeros(n, p)
        end
    end

    # ========================================================
    @testset "Backward pass: finite differences" begin
        n, p, nb = 5, 3, 3
        X = random_spd_batch(Float64, n, nb)
        U = randn(n, p)
        Ȳ = randn(p, p, nb)

        for threaded in (false, true)
            _, pb = bm_rule(X, U, threaded)
            _, ∂X, ∂U, _ = pb(Ȳ)

            # U (raw finite differences)
            @test ∂U ≈ bm_fd_grad(u -> bm_loss(X, u, Ȳ), U) rtol = 1e-5 atol = 1e-6

            # X: finite differences of the layer applied to the symmetrized input
            @test ∂X ≈ bm_fd_grad(x -> bm_loss(bm_symb(x), U, Ȳ), X) rtol = 1e-5 atol = 1e-6

            # directional derivative of X along a random symmetric direction
            Δ = bm_symb(randn(n, n, nb))
            h = 1e-6
            dd = (bm_loss(X .+ h .* Δ, U, Ȳ) - bm_loss(X .- h .* Δ, U, Ȳ)) / 2h
            @test sum(∂X .* Δ) ≈ dd rtol = 1e-5 atol = 1e-6
        end

        # p = n and p = 1
        for (n_, p_) in ((4, 4), (4, 1))
            X_ = random_spd_batch(Float64, n_, 2)
            U_ = randn(n_, p_)
            Ȳ_ = randn(p_, p_, 2)
            _, ∂X_, ∂U_, _ = bm_rule(X_, U_, false)[2](Ȳ_)
            @test ∂U_ ≈ bm_fd_grad(u -> bm_loss(X_, u, Ȳ_), U_) rtol = 1e-5 atol = 1e-6
            @test ∂X_ ≈ bm_fd_grad(x -> bm_loss(bm_symb(x), U_, Ȳ_), X_) rtol = 1e-5 atol = 1e-6
        end
    end

    # ========================================================
    @testset "Backward pass: ChainRulesTestUtils" begin
        n, p, nb = 4, 2, 3
        X = random_spd_batch(Float64, n, nb)
        for threaded in (false, true)
            test_rrule(bm_fwd, X, randn(n, p);
                       fkwargs = (threaded = threaded,),
                       check_inferred = false, rtol = 1e-6, atol = 1e-6)
        end
    end

    # ========================================================
    @testset "Backward pass: Flux and Zygote gradients of the layer" begin
        n, p, nb = 5, 3, 4
        X = random_spd_batch(Float64, n, nb)

        # ---- trivialization: gradients on A and B
        for threaded in (false, true)
            l = BiMap(n, p; threaded = threaded)
            l.A .= 0.5 .* randn(p, p); l.B .= 0.5 .* randn(n - p, p)
            Y = l(X)

            # reference: rule of the bilinear map (Ȳ = 2Y), then rule of Φ_S⁻¹
            U = learnable(l).U
            _, X̄ref, Ūref = (nothing, bm_expected_pullback(X, U, 2 .* Y)...)
            _, pbPhi = ChainRulesCore.rrule(Phi_inv, l.A, l.B, l.S₁₁)
            _, Āref, B̄ref, _ = pbPhi(Ūref)

            value, grads = Flux.withgradient(m -> sum(abs2, m(X)), l)
            g = grads[1]
            @test value ≈ sum(abs2, Y)
            @test g !== nothing
            @test g.A ≈ Āref
            @test g.B ≈ B̄ref
            @test g.A ≈ -g.A' atol = 1e-10                     # only the skew part receives a gradient

            # finite differences through the whole layer (A raw, B)
            S11 = copy(l.S₁₁)
            lossAB(A_, B_) = sum(abs2, bimap_batch(X, Phi_inv(A_, B_, S11), false))
            @test g.A ≈ bm_fd_grad(a -> lossAB(a, l.B), l.A) rtol = 1e-5 atol = 1e-6
            @test g.B ≈ bm_fd_grad(b -> lossAB(l.A, b), l.B) rtol = 1e-5 atol = 1e-6

            # gradient with respect to the input through Zygote
            gX = Zygote.gradient(x -> sum(abs2, l(x)), X)[1]
            @test gX ≈ X̄ref
        end

        # ---- trivialization, p = n (B is empty)
        lsq = BiMap(4, 4)
        lsq.A .= 0.5 .* randn(4, 4)
        Xs = random_spd_batch(Float64, 4, 3)
        _, gsq = Flux.withgradient(m -> sum(abs2, m(Xs)), lsq)
        S11 = copy(lsq.S₁₁)
        @test gsq[1].A ≈ bm_fd_grad(a -> sum(abs2, bimap_batch(Xs, Phi_inv(a, zeros(0, 4), S11), false)), lsq.A) rtol = 1e-5 atol = 1e-6

        # ---- direct parametrization: the gradient is the Euclidean one (no projection)
        for threaded in (false, true)
            ld = BiMap(n, p; optim = :direct, threaded = threaded)
            Y = ld(X)
            _, Ūref = bm_expected_pullback(X, ld.U, 2 .* Y)
            _, gd = Flux.withgradient(m -> sum(abs2, m(X)), ld)
            @test gd[1].U ≈ Ūref
            @test gd[1].U ≈ bm_fd_grad(u -> sum(abs2, bimap_batch(X, u, false)), ld.U) rtol = 1e-5 atol = 1e-6
        end

        # ---- Float32 gradients keep their type
        X32 = random_spd_batch(Float32, n, 2)
        l32 = BiMap(n, p; type = Float32)
        l32.A .= Float32.(0.3 .* randn(p, p)); l32.B .= Float32.(0.3 .* randn(n - p, p))
        _, g32 = Flux.withgradient(m -> sum(abs2, m(X32)), l32)
        @test eltype(g32[1].A) == Float32 && eltype(g32[1].B) == Float32
        @test all(isfinite, g32[1].A) && all(isfinite, g32[1].B)

        # ---- orthonormality survives arbitrary updates of (A, B)
        l = BiMap(n, p)
        for _ in 1:5
            l.A .+= randn(p, p); l.B .+= 3 .* randn(n - p, p)
            @test orthogonality_error(l) < 1e-9
        end
    end

    # ========================================================
    @testset "orthogonality_error and _bimap_qr" begin
        # both modes
        for optim in (:trivialization, :direct)
            @test orthogonality_error(BiMap(6, 3; optim = optim)) < 1e-12
        end

        # direct mode: matches the definition after a perturbation
        l = BiMap(6, 3; optim = :direct)
        l.U .+= 0.2 .* randn(6, 3)
        @test orthogonality_error(l) ≈ norm(l.U' * l.U - I)
        @test orthogonality_error(l) > 1e-3

        # Float32
        @test orthogonality_error(BiMap(6, 3; type = Float32)) < 1e-5
        @test orthogonality_error(BiMap(6, 3; type = Float32)) isa Float32

        # _bimap_qr: orthonormal columns, R with positive diagonal
        W = randn(6, 3)
        Q = _bimap_qr(W)
        @test size(Q) == (6, 3)
        @test Q' * Q ≈ I
        R = Q' * W
        @test norm(tril(R, -1)) < 1e-12
        @test all(diag(R) .> 0)
        @test Q * R ≈ W

        # an orthonormal matrix is a fixed point; a nearly orthonormal one stays close
        U0 = bm_randU(6, 3)
        @test _bimap_qr(U0) ≈ U0
        @test norm(_bimap_qr(U0 .+ 1e-3 .* randn(6, 3)) - U0) < 1e-2

        # Float32
        @test eltype(_bimap_qr(randn(Float32, 6, 3))) == Float32
    end

    # ========================================================
    @testset "block_norm and η" begin
        # block_norm: ‖Skew(A)‖₂ + ‖B‖₂
        l = BiMap(6, 3)
        @test block_norm(l) ≤ 1 + 1e-10                    # right after the initialization (Remark 2.3)
        l.A .= randn(3, 3); l.B .= randn(3, 3)
        @test block_norm(l) ≈ opnorm(bm_skew(l.A)) + opnorm(l.B)
        bm_inflate!(l, 5.0)
        @test block_norm(l) ≈ 5.0
        @test block_norm(BiMap(6, 3; init = :eye)) ≈ 0 atol = 1e-12

        # p = n: B is empty
        lsq = BiMap(4, 4)
        lsq.A .= randn(4, 4)
        @test block_norm(lsq) ≈ opnorm(bm_skew(lsq.A))
        @test block_norm(BiMap(4, 4)) ≈ 0 atol = 1e-12

        # Float32
        @test block_norm(BiMap(5, 2; type = Float32)) isa Float32

        # only for trivialization
        @test_throws ArgumentError block_norm(BiMap(5, 3; optim = :direct))

        # right after a recentering ‖V‖_block ≤ 1
        l = BiMap(7, 3)
        l.A .= randn(3, 3); l.B .= 4 .* randn(4, 3)
        @test block_norm(l) > 1
        recenter_stiefel!(l)
        @test block_norm(l) ≤ 1 + 1e-10

        # η(ℓ, τ, θ) = ⌊ℓ/τ⌋^θ
        @test η(0, 1, 1) == 0
        @test η(5, 1, 1) == 5
        @test η(5, 2, 1) == 2
        @test η(5, 2, 2) == 4
        @test η(7, 2, 2) == 9
        @test η(3, 5, 3) == 0
        @test η(6, 3, 3) == 8
        @test η(4, 1, 0 + 1) isa AbstractFloat                    # computed in floating point
        @test isfinite(η(10^6, 1, 10))                            # no integer overflow
        @test η(10^6, 1, 10) ≈ 1e60
    end

    # ========================================================
    @testset "alcp_check!" begin
        # direct parametrization: always false, nothing changes
        ld = BiMap(5, 2; optim = :direct)
        @test alcp_check!(ld) == false
        @test ld.alcp.usage == 0 && ld.alcp.ℓ == 0

        # trivialization: right after the initialization ‖V‖ ≤ 1 < T ⇒ false; the usage count advances
        l = BiMap(5, 2)
        A0, B0 = copy(l.A), copy(l.B)
        @test alcp_check!(l) == false
        @test l.alcp.usage == 1
        @test alcp_check!(l) == false
        @test l.alcp.usage == 2

        # it neither recenters nor changes the parameters
        @test l.alcp.ℓ == 0
        @test l.A == A0 && l.B == B0

        # large block norm and η(0) = 0: the condition holds
        bm_inflate!(l, 5.0)
        @test alcp_check!(l) == true
        @test l.alcp.usage == 3

        # the threshold T is read from the state of the layer
        l.alcp.T = 10.0
        @test alcp_check!(l) == false
        l.alcp.T = 1.5
        @test alcp_check!(l) == true
        l.alcp.T = 4.9
        @test alcp_check!(l) == true
        l.alcp.T = 5.1
        @test alcp_check!(l) == false

        # minimum number of iterations with the current center: usage ≥ η(ℓ) = ⌊ℓ/τ⌋^θ
        l = BiMap(5, 2)                                  # T = 1.5, τ = 1, θ = 1
        bm_inflate!(l, 5.0)
        l.alcp.ℓ = 3                                     # η = 3
        res = [alcp_check!(l) for _ in 1:4]
        @test res == [false, false, true, true]
        @test l.alcp.usage == 4

        # period τ and order θ
        l = BiMap(5, 2; τ = 2, θ = 2)                    # ℓ = 5 ⇒ η = 4
        bm_inflate!(l, 5.0)
        l.alcp.ℓ = 5
        @test [alcp_check!(l) for _ in 1:5] == [false, false, false, true, true]
        l = BiMap(5, 2; τ = 10)                          # ℓ = 3 ⇒ η = 0
        bm_inflate!(l, 5.0)
        l.alcp.ℓ = 3
        @test alcp_check!(l) == true

        # the cheap test on the count and the test on the norm are both necessary
        l = BiMap(5, 2)
        l.alcp.ℓ = 2                                     # η = 2
        @test [alcp_check!(l) for _ in 1:3] == [false, false, false]   # norm below T
        bm_inflate!(l, 5.0)
        l.alcp.usage = 0
        @test [alcp_check!(l) for _ in 1:2] == [false, true]           # count reaches η

        # p = n: B is empty, the block norm is the norm of the skew part
        lsq = BiMap(4, 4)
        lsq.A .= 0
        @test alcp_check!(lsq) == false
        R = randn(4, 4); lsq.A .= 10 .* (R - R')
        @test alcp_check!(lsq) == true
    end

    # ========================================================
    @testset "recenter_stiefel!" begin
        n, p = 6, 3
        X = random_spd_batch(Float64, n, 4)

        # a layer far from its center: large (A, B)
        l = BiMap(n, p)
        l.A .= randn(p, p); l.B .= 4 .* randn(n - p, p)
        l.alcp.usage = 7
        U_before = learnable(l).U
        Y_before = l(X)
        A_obj, B_obj, S_obj = l.A, l.B, l.S₁₁
        @test block_norm(l) > 1

        ret = recenter_stiefel!(l)
        @test ret === nothing

        # U (hence the layer) is unchanged
        @test learnable(l).U ≈ U_before atol = 1e-9
        @test l(X) ≈ Y_before atol = 1e-8
        @test orthogonality_error(l) < 1e-10

        # A = 0, ‖V‖_block ≤ 1, K has its eigenvalues in [1, 2], S₁₁ orthogonal
        @test l.A ≈ zeros(p, p) atol = 1e-10
        @test block_norm(l) ≤ 1 + 1e-10
        U = learnable(l).U
        K = I + l.S₁₁' * U[1:p, :]
        @test K ≈ K' atol = 1e-10
        @test all(1 - 1e-9 .≤ eigvals(Symmetric((K + K') / 2)) .≤ 2 + 1e-9)
        @test l.S₁₁' * l.S₁₁ ≈ I
        # S₁₁ is the polar factor of U_up
        @test U[1:p, :]' * l.S₁₁ ≈ l.S₁₁' * U[1:p, :] atol = 1e-10

        # the ALCP state: ℓ += 1, usage reset
        @test l.alcp.ℓ == 1
        @test l.alcp.usage == 0

        # the arrays are modified in place
        @test l.A === A_obj && l.B === B_obj && l.S₁₁ === S_obj

        # recentering twice and idempotence of the coordinates
        U1, B1 = copy(learnable(l).U), copy(l.B)
        recenter_stiefel!(l)
        @test l.alcp.ℓ == 2
        @test learnable(l).U ≈ U1 atol = 1e-9
        @test l.B ≈ B1 atol = 1e-8                       # already centered at the polar factor of U_up

        # p = n: the chart is centered at U itself, A = 0 and B is empty
        lsq = BiMap(4, 4)
        lsq.A .= bm_skew(randn(4, 4))
        Usq = learnable(lsq).U
        recenter_stiefel!(lsq)
        @test learnable(lsq).U ≈ Usq atol = 1e-9
        @test lsq.A ≈ zeros(4, 4) atol = 1e-10
        @test isempty(lsq.B)
        @test lsq.S₁₁ ≈ Usq atol = 1e-9                  # polar factor of an orthogonal matrix is itself
        @test lsq.alcp.ℓ == 1

        # p = 1
        l1 = BiMap(5, 1)
        l1.B .= 5 .* randn(4, 1)
        U1v = learnable(l1).U
        recenter_stiefel!(l1)
        @test learnable(l1).U ≈ U1v atol = 1e-9
        @test block_norm(l1) ≤ 1 + 1e-10

        # Float32
        l32 = BiMap(5, 2; type = Float32)
        l32.B .= Float32.(3 .* randn(3, 2))
        U32 = learnable(l32).U
        recenter_stiefel!(l32)
        @test eltype(l32.B) == Float32
        @test learnable(l32).U ≈ U32 atol = 1e-4
        @test orthogonality_error(l32) < 1e-4

        # only for trivialization
        @test_throws ArgumentError recenter_stiefel!(BiMap(5, 3; optim = :direct))

        # the gradient after recentering is consistent with the new coordinates
        l = BiMap(n, p)
        l.A .= randn(p, p); l.B .= 3 .* randn(n - p, p)
        recenter_stiefel!(l)
        _, gr = Flux.withgradient(m -> sum(abs2, m(X)), l)
        S11 = copy(l.S₁₁)
        @test gr[1].B ≈ bm_fd_grad(b -> sum(abs2, bimap_batch(X, Phi_inv(l.A, b, S11), false)), l.B) rtol = 1e-5 atol = 1e-6

        # containers: tuple, named tuple and Flux.Chain act only on the layers on the Stiefel manifold
        l1, l2 = BiMap(5, 3), BiMap(5, 2)
        ch = Flux.Chain(l1, ReEig(), BiMap(3, 2))
        l1.B .*= 4
        U1c = learnable(l1).U
        recenter_stiefel!(ch)
        @test l1.alcp.ℓ == 1
        @test ch.layers[3].alcp.ℓ == 1
        @test learnable(l1).U ≈ U1c atol = 1e-9

        recenter_stiefel!((l1, ReEig(), l2))
        @test l1.alcp.ℓ == 2 && l2.alcp.ℓ == 1
        recenter_stiefel!((a = l1, b = ReEig(), c = l2))
        @test l1.alcp.ℓ == 3 && l2.alcp.ℓ == 2

        # a direct-mode layer inside a container: `isstiefel` is true for it, hence the container method
        # reaches the layer, which throws (the layer itself must be trivialized). This differs from
        # alcp!/recset_stiefel!, which skip such layers.
        ldir = BiMap(5, 3; optim = :direct)
        Udir = copy(ldir.U)
        @test_throws ArgumentError recenter_stiefel!((ldir, l2))
        @test ldir.U == Udir
        @test l2.alcp.ℓ == 2                             # not reached: the error is raised before
    end

    # ========================================================
    @testset "retract_stiefel!" begin
        n, p = 6, 3

        for method in (:qr, :polar)
            l = BiMap(n, p; optim = :direct)
            l.U .+= 0.3 .* randn(n, p)
            @test orthogonality_error(l) > 1e-2
            U_old_before = copy(l.U_old)
            U_obj = l.U
            ret = retract_stiefel!(l; method = method)
            @test ret === nothing
            @test orthogonality_error(l) < 1e-12
            @test l.U === U_obj                            # in place
            @test l.U_old == U_old_before                  # U_old is maintained by the optimizer, not touched
        end

        # QR: same column space and positive-diagonal R factor
        l = BiMap(n, p; optim = :direct)
        W = l.U + 0.3 .* randn(n, p)
        l.U .= W
        retract_stiefel!(l)
        @test l.U ≈ _bimap_qr(W)
        @test l.U * (l.U' * W) ≈ W                         # same span (columns of W are in span(U))
        @test all(diag(l.U' * W) .> 0)
        # default method is :qr
        l2 = BiMap(n, p; optim = :direct); l2.U .= W
        retract_stiefel!(l2; method = :qr)
        @test l2.U ≈ l.U

        # polar: the closest orthonormal matrix, equal to W (WᵀW)^(-1/2)
        lp = BiMap(n, p; optim = :direct); lp.U .= W
        retract_stiefel!(lp; method = :polar)
        S = svd(W)
        @test lp.U ≈ S.U * S.Vt
        @test lp.U ≈ W * inv(sqrt(Symmetric(W' * W)))
        @test norm(W - lp.U) ≤ norm(W - l.U) + 1e-12       # closer than the QR retraction

        # an orthonormal matrix is a fixed point (both methods)
        for method in (:qr, :polar)
            lf = BiMap(n, p; optim = :direct)
            U0 = copy(lf.U)
            retract_stiefel!(lf; method = method)
            @test lf.U ≈ U0 atol = 1e-12
        end

        # unsupported method
        @test_throws ArgumentError retract_stiefel!(BiMap(n, p; optim = :direct); method = :svd)

        # trivialization is always on the manifold: error
        @test_throws ArgumentError retract_stiefel!(BiMap(n, p))

        # p = n and p = 1
        for (n_, p_) in ((4, 4), (5, 1))
            lx = BiMap(n_, p_; optim = :direct)
            lx.U .+= 0.3 .* randn(n_, p_)
            retract_stiefel!(lx)
            @test orthogonality_error(lx) < 1e-12
        end

        # Float32
        l32 = BiMap(n, p; type = Float32, optim = :direct)
        l32.U .+= Float32(0.3) .* randn(Float32, n, p)
        retract_stiefel!(l32)
        @test eltype(l32.U) == Float32
        @test orthogonality_error(l32) < 1e-5
        retract_stiefel!(l32; method = :polar)
        @test orthogonality_error(l32) < 1e-5

        # the layer works after retraction
        X = random_spd_batch(Float64, n, 3)
        ld = BiMap(n, p; optim = :direct)
        ld.U .+= 0.2 .* randn(n, p)
        retract_stiefel!(ld)
        @test ld(X) ≈ bm_expected(X, ld.U)
        for k in 1:3
            @test isposdef(Symmetric(ld(X)[:, :, k]))
        end
    end

    # ========================================================
    @testset "recset_stiefel!" begin
        n, p = 5, 3
        X = random_spd_batch(Float64, n, 4)
        rule = Flux.Adam(0.01)

        # ---- one layer
        l = BiMap(n, p)
        st = Flux.setup(rule, l)
        for _ in 1:3; bm_step!(l, st, X); end
        # the moments of the optimizer are non-zero after some updates
        @test any(!iszero, st.A.state[1]) && any(!iszero, st.B.state[1])
        @test any(!iszero, st.A.state[2]) && any(!iszero, st.B.state[2])

        l.alcp.usage = 5
        U_before = learnable(l).U
        Y_before = l(X)
        ret = recset_stiefel!(l, st)
        @test ret === nothing

        # recentered: A = 0, ℓ += 1, usage = 0, U unchanged
        @test l.A ≈ zeros(p, p) atol = 1e-10
        @test l.alcp.ℓ == 1 && l.alcp.usage == 0
        @test learnable(l).U ≈ U_before atol = 1e-9
        @test l(X) ≈ Y_before atol = 1e-8

        # optimizer state of A and B restarted (moments and bias-correction counters), rule kept
        for leaf in (st.A, st.B)
            @test all(iszero, leaf.state[1]) && all(iszero, leaf.state[2])
            @test leaf.state[3] == leaf.rule.beta
            @test leaf.rule === rule
        end
        @test size(st.A.state[1]) == size(l.A) && size(st.B.state[1]) == size(l.B)

        # training continues normally after the reset
        bm_step!(l, st, X)
        @test all(isfinite, l.A) && all(isfinite, l.B)
        @test orthogonality_error(l) < 1e-10
        @test any(!iszero, st.B.state[1])

        # an adjusted learning rate is kept
        Flux.Optimisers.adjust!(st, 0.123)
        bm_step!(l, st, X)
        recset_stiefel!(l, st)
        @test st.A.rule.eta == 0.123 && st.B.rule.eta == 0.123

        # ---- direct parametrization: nothing is done, whatever the state
        ld = BiMap(n, p; optim = :direct)
        std = Flux.setup(rule, ld)
        Ud = copy(ld.U)
        @test recset_stiefel!(ld, std) === nothing
        @test ld.U == Ud && ld.alcp.ℓ == 0

        # ---- mismatch between layer and state: error, and the layer is left untouched
        l = BiMap(n, p)
        lbad = copy(l.B); ℓ0 = l.alcp.ℓ
        @test_throws ArgumentError recset_stiefel!(l, (A = nothing, B = nothing))
        @test_throws ArgumentError recset_stiefel!(l, nothing)
        @test_throws ArgumentError recset_stiefel!(l, ())
        @test l.alcp.ℓ == ℓ0 && l.B == lbad

        # ---- models: Chain, tuple, named tuple
        net = Flux.Chain(BiMap(6, 4), ReEig(), BiMap(4, 2))
        stn = Flux.setup(rule, net)
        Xn = random_spd_batch(Float64, 6, 3)
        for _ in 1:2; bm_step!(net, stn, Xn); end
        Ub = [learnable(net.layers[1]).U, learnable(net.layers[3]).U]
        recset_stiefel!(net, stn)
        @test net.layers[1].alcp.ℓ == 1 && net.layers[3].alcp.ℓ == 1
        @test learnable(net.layers[1]).U ≈ Ub[1] atol = 1e-9
        @test learnable(net.layers[3]).U ≈ Ub[2] atol = 1e-9
        @test all(iszero, stn.layers[1].A.state[1]) && all(iszero, stn.layers[3].B.state[1])

        # matching subtrees
        recset_stiefel!(net.layers, stn.layers)
        @test net.layers[1].alcp.ℓ == 2 && net.layers[3].alcp.ℓ == 2

        # tuple of layers with the tuple of states
        t1, t2 = BiMap(5, 3), BiMap(5, 2)
        tup = (t1, ReEig(), t2)
        sttup = Flux.setup(rule, tup)
        recset_stiefel!(tup, sttup)
        @test t1.alcp.ℓ == 1 && t2.alcp.ℓ == 1

        # a state that does not match the model is an error
        st_empty = @test_logs min_level = Base.CoreLogging.Error Flux.setup(rule, Flux.Chain(ReEig(), ReEig(), ReEig()))   # no trainable parameters: warning silenced
        @test_throws ArgumentError recset_stiefel!(net, st_empty)
    end

    # ========================================================
    @testset "alcp!" begin
        n, p = 5, 3
        X = random_spd_batch(Float64, n, 4)

        # ---- no recentering: the usage count advances, nothing else changes
        net = bm_net()
        st = Flux.setup(Flux.Adam(0.01), net)
        l = net.layers[1]
        bm_step!(net, st, X)
        nrec = alcp!(st, net)
        @test nrec isa Integer && nrec == 0
        @test l.alcp.usage == 1 && l.alcp.ℓ == 0
        @test alcp!(st, net) == 0
        @test l.alcp.usage == 2

        # ---- the restarting condition holds: recentering and optimizer restart
        bm_inflate!(l, 5.0)
        for _ in 1:2; bm_step!(net, st, X); end                # non-zero moments
        @test any(!iszero, st.layers[1].B.state[1])
        bm_inflate!(l, 5.0)                                     # the update moved ‖B‖; restore it
        U_before = learnable(l).U
        Y_before = net(X)
        @test alcp!(st, net) == 1
        @test l.alcp.ℓ == 1 && l.alcp.usage == 0
        @test learnable(l).U ≈ U_before atol = 1e-9
        @test net(X) ≈ Y_before atol = 1e-8
        @test l.A ≈ zeros(p, p) atol = 1e-10
        @test block_norm(l) ≤ 1 + 1e-10
        @test all(iszero, st.layers[1].A.state[1]) && all(iszero, st.layers[1].B.state[1])

        # ---- minimum dwell time η(ℓ) = ⌊ℓ/τ⌋^θ: at ℓ = 1, one use; at ℓ = 2, two uses
        bm_inflate!(l, 5.0)
        @test alcp!(st, net) == 1                               # usage 1 ≥ η(1) = 1
        @test l.alcp.ℓ == 2
        bm_inflate!(l, 5.0)
        @test alcp!(st, net) == 0                               # usage 1 < η(2) = 2
        @test l.alcp.ℓ == 2 && l.alcp.usage == 1
        @test alcp!(st, net) == 1                               # usage 2 ≥ 2
        @test l.alcp.ℓ == 3 && l.alcp.usage == 0

        # ---- a smaller threshold T triggers earlier (the threshold is per layer)
        net2 = bm_net(T = 0.01)
        st2 = Flux.setup(Flux.Adam(0.01), net2)
        @test alcp!(st2, net2) == 1                             # ‖V‖_block of the initialization > 0.01
        @test net2.layers[1].alcp.ℓ == 1

        # ---- several layers: the count of recentered layers is returned
        netm = Flux.Chain(BiMap(6, 4), ReEig(), BiMap(4, 2))
        stm = Flux.setup(Flux.Adam(0.01), netm)
        bm_inflate!(netm.layers[1], 5.0)
        bm_inflate!(netm.layers[3], 5.0)
        @test alcp!(stm, netm) == 2
        bm_inflate!(netm.layers[1], 5.0)                        # only one of the two is far from its center
        @test alcp!(stm, netm) == 1
        @test netm.layers[1].alcp.ℓ == 2 && netm.layers[3].alcp.ℓ == 1

        # ---- layers with the direct parametrization are left alone
        netd = Flux.Chain(BiMap(5, 3), BiMap(3, 2; optim = :direct))
        std_ = Flux.setup(Flux.Adam(0.01), netd)
        bm_inflate!(netd.layers[1], 5.0)
        Ud = copy(netd.layers[2].U)
        @test alcp!(std_, netd) == 1
        @test netd.layers[2].U == Ud
        @test netd.layers[2].alcp.usage == 0 && netd.layers[2].alcp.ℓ == 0

        # a model with no layer on the Stiefel manifold: nothing is done (a warning is issued once)
        netn = Flux.Chain(ReEig(), LogEig())
        stn = @test_logs min_level = Base.CoreLogging.Error Flux.setup(Flux.Adam(0.01), netn)      # no trainable parameters: warning silenced
        nrec = @test_logs min_level = Base.CoreLogging.Error alcp!(stn, netn)
        @test nrec == 0
        netdd = Flux.Chain(BiMap(5, 3; optim = :direct))
        nrec = @test_logs min_level = Base.CoreLogging.Error alcp!(Flux.setup(Flux.Adam(0.01), netdd), netdd)
        @test nrec == 0

        # ---- a single layer, matching subtrees, the `domain` keyword is ignored by plain layers
        lone = BiMap(n, p)
        stlone = Flux.setup(Flux.Adam(0.01), lone)
        bm_inflate!(lone, 5.0)
        @test alcp!(stlone, lone; domain = 2) == 1
        netb = bm_net()
        stb = Flux.setup(Flux.Adam(0.01), netb)
        bm_inflate!(netb.layers[1], 5.0)
        @test alcp!(stb.layers, netb.layers; domain = 1) == 1

        # ---- a state that does not match the model: error, and the counters do not advance
        netc = Flux.Chain(BiMap(4, 2))
        stc = @test_logs min_level = Base.CoreLogging.Error Flux.setup(Flux.Adam(0.01), Flux.Chain(ReEig()))   # no trainable parameters: warning silenced
        @test_throws ArgumentError alcp!(stc, netc)
        @test netc.layers[1].alcp.usage == 0

        # ---- Float32 model
        net32 = Flux.Chain(BiMap(5, 3; type = Float32), ReEig(type = Float32))
        st32 = Flux.setup(Flux.Adam(0.01f0), net32)
        bm_inflate!(net32.layers[1], 5.0f0)
        X32 = random_spd_batch(Float32, 5, 3)
        U32 = learnable(net32.layers[1]).U
        @test alcp!(st32, net32) == 1
        @test learnable(net32.layers[1]).U ≈ U32 atol = 1e-3
        @test eltype(net32.layers[1].B) == Float32
    end

    # ========================================================
    @testset "update_alcp!" begin
        n, p = 5, 3
        X = random_spd_batch(Float64, n, 4)

        # update + alcp! in a single call: same result as the two calls
        net1 = bm_net()
        net2 = deepcopy(net1)
        st1 = Flux.setup(Flux.Adam(0.01), net1)
        st2 = Flux.setup(Flux.Adam(0.01), net2)
        _, g = Flux.withgradient(m -> sum(abs2, m(X)), net1)

        ret = update_alcp!(st1, net1, g[1])
        @test length(ret) == 2                                   # (state, model), as Flux.update!
        Flux.update!(st2, net2, g[1])
        alcp!(st2, net2)
        @test learnable(net1.layers[1]).U ≈ learnable(net2.layers[1]).U
        @test net1.layers[1].A ≈ net2.layers[1].A && net1.layers[1].B ≈ net2.layers[1].B
        @test net1.layers[1].alcp.usage == 1 == net2.layers[1].alcp.usage

        # the parameters have actually been updated
        net0 = bm_net(); st0 = Flux.setup(Flux.Adam(0.01), net0)
        B0 = copy(net0.layers[1].B)
        _, g0 = Flux.withgradient(m -> sum(abs2, m(X)), net0)
        update_alcp!(st0, net0, g0[1])
        @test net0.layers[1].B != B0

        # alcp = false: only the update
        net3 = bm_net(); st3 = Flux.setup(Flux.Adam(0.01), net3)
        _, g3 = Flux.withgradient(m -> sum(abs2, m(X)), net3)
        update_alcp!(st3, net3, g3[1]; alcp = false)
        @test net3.layers[1].alcp.usage == 0

        # the recentering happens when the condition holds, and the optimizer is restarted
        net4 = bm_net(T = 0.01); st4 = Flux.setup(Flux.Adam(0.01), net4)
        _, g4 = Flux.withgradient(m -> sum(abs2, m(X)), net4)
        U4 = learnable(net4.layers[1]).U
        update_alcp!(st4, net4, g4[1])
        @test net4.layers[1].alcp.ℓ == 1
        @test all(iszero, st4.layers[1].B.state[1])
        @test orthogonality_error(net4.layers[1]) < 1e-10

        # the `domain` keyword is accepted by models without domain-aware layers
        net5 = bm_net(); st5 = Flux.setup(Flux.Adam(0.01), net5)
        _, g5 = Flux.withgradient(m -> sum(abs2, m(X)), net5)
        update_alcp!(st5, net5, g5[1]; domain = 1)
        @test net5.layers[1].alcp.usage == 1

        # a single layer
        lone = BiMap(n, p); stlone = Flux.setup(Flux.Adam(0.01), lone)
        _, gl = Flux.withgradient(m -> sum(abs2, m(X)), lone)
        update_alcp!(stlone, lone, gl[1])
        @test lone.alcp.usage == 1
    end

    # ========================================================
    @testset "Learning" begin
        n, p, nb = 5, 2, 12
        X = random_spd_batch(Float64, n, nb)
        U_target = bm_randU(n, p)
        Tg = bm_expected(X, U_target)
        loss(m) = sum(abs2, m(X) .- Tg) / sum(abs2, Tg)

        # ---- trivialization, gradient descent with backtracking, with recentering (small T)
        l = BiMap(n, p)
        l.alcp.T = 0.2
        loss0 = loss(l)
        @test loss0 > 1e-6
        cur = loss0
        lr = 0.5
        nrec = 0
        dev = 0.0                                        # largest change of the loss/U caused by a recentering
        for _ in 1:150
            _, gr = Flux.withgradient(loss, l)
            g = gr[1]
            saved = (copy(l.A), copy(l.B))
            accepted = false
            for _ in 1:30
                l.A .= saved[1] .- lr .* g.A
                l.B .= saved[2] .- lr .* g.B
                newl = loss(l)
                if isfinite(newl) && newl <= cur
                    cur = newl
                    lr *= 1.5
                    accepted = true
                    break
                end
                lr /= 2
            end
            if !accepted
                l.A .= saved[1]; l.B .= saved[2]
                break
            end
            if alcp_check!(l)
                Ub, lb = copy(learnable(l).U), loss(l)
                recenter_stiefel!(l)
                nrec += 1
                dev = max(dev, abs(loss(l) - lb), norm(learnable(l).U - Ub))
            end
        end
        @test cur ≤ loss0
        @test cur < 0.9 * loss0
        @test nrec ≥ 1                                    # recentering took place
        @test l.alcp.ℓ == nrec
        @test dev < 1e-8                                  # recentering changes neither the layer nor the loss
        @test orthogonality_error(l) < 1e-10
        @test all(isfinite, l.A) && all(isfinite, l.B)

        # ---- trivialization with Adam and update_alcp!
        la = BiMap(n, p)
        sta = Flux.setup(Flux.Adam(0.02), la)
        losses = Float64[]
        for _ in 1:150
            value, g = Flux.withgradient(loss, la)
            push!(losses, value)
            update_alcp!(sta, la, g[1])
        end
        @test minimum(losses) < 0.9 * losses[1]
        @test all(isfinite, losses)
        @test orthogonality_error(la) < 1e-10
        @test la.alcp.ℓ ≥ 0

        # ---- direct parametrization with a Euclidean gradient step followed by a retraction
        for method in (:qr, :polar)
            ld = BiMap(n, p; optim = :direct)
            cur = loss(ld)
            loss0 = cur
            lr = 0.5
            for _ in 1:150
                _, gr = Flux.withgradient(loss, ld)
                g = gr[1]
                saved = copy(ld.U)
                accepted = false
                for _ in 1:30
                    ld.U .= saved .- lr .* g.U
                    retract_stiefel!(ld; method = method)
                    newl = loss(ld)
                    if isfinite(newl) && newl <= cur
                        cur = newl
                        lr *= 1.5
                        accepted = true
                        break
                    end
                    lr /= 2
                end
                if !accepted
                    ld.U .= saved
                    break
                end
            end
            @test cur ≤ loss0
            @test cur < 0.9 * loss0
            @test orthogonality_error(ld) < 1e-12
        end
    end

    # ========================================================
    @testset "Integration: BiMap followed by BiDMap" begin
        n, p, nb = 6, 3, 4
        X = random_spd_batch(Float64, n, nb)

        for optim in (:trivialization, :direct), threaded in (false, true)
            layers = (BiMap(n, p; optim = optim, threaded = threaded), BiDMap(p; threaded = threaded))
            if optim === :trivialization
                layers[1].A .= 0.5 .* randn(p, p); layers[1].B .= 0.5 .* randn(n - p, p)
            end
            f(m) = sum(abs2, m[2](m[1](X)))

            value, grads = Flux.withgradient(f, layers)
            Y = layers[2](layers[1](X))                     # BiDMap is identity at init
            @test Y ≈ layers[1](X)
            @test value ≈ sum(abs2, Y)
            @test size(Y) == (p, p, nb)

            # BiDMap gradient for L = Σ Y² (closed form, see BiDMap tests)
            gd = grads[1][2].d_raw
            g  = [2 * sum(abs2, Y[k, :, :]) + 2 * sum(abs2, Y[:, k, :]) for k in 1:p]
            @test gd ≈ g

            # BiMap gradients flow through BiDMap and match the stand-alone rules (Ȳ = 2Y)
            U = learnable(layers[1]).U
            _, Ūref = bm_expected_pullback(X, U, 2 .* Y)
            if optim === :direct
                @test grads[1][1].U ≈ Ūref
            else
                _, pbPhi = ChainRulesCore.rrule(Phi_inv, layers[1].A, layers[1].B, layers[1].S₁₁)
                _, Āref, B̄ref, _ = pbPhi(Ūref)
                @test grads[1][1].A ≈ Āref
                @test grads[1][1].B ≈ B̄ref
            end
        end

        # a whole model trained for a few steps with update_alcp! stays on the manifold
        net = Flux.Chain(BiMap(6, 4; T = 0.1), ReEig(), BiMap(4, 2; T = 0.1), LogEig())
        st = Flux.setup(Flux.Adam(0.01), net)
        Xn = random_spd_batch(Float64, 6, 5)
        for _ in 1:10
            _, g = Flux.withgradient(m -> sum(abs2, m(Xn)), net)
            update_alcp!(st, net, g[1])
        end
        @test orthogonality_error(net.layers[1]) < 1e-10
        @test orthogonality_error(net.layers[3]) < 1e-10
        @test all(isfinite, net(Xn))
        @test net.layers[1].alcp.ℓ ≥ 1                      # T = 0.1: recenterings occurred
    end

end