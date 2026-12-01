# ==============================================================
#   Test unit for NorMat
#   Y_k = G X_k Gᵀ,   G = exp((M + Mᵀ)/2)   (G symmetric positive definite)
#
#   Assumes (as in runtests.jl): Test, LinearAlgebra, Random, Flux, Zygote,
#   SPDlayers are loaded; ChainRulesCore is bound; `test_rrule` is imported;
#   `normat_batch` is imported from SPDlayers; BiDMap is available;
#   `random_spd_batch(T, n, nb)` is defined.
# ==============================================================

# ------------------------------------------------------------
# Helpers (prefixed `nm_` to avoid clashes with other test files)
# ------------------------------------------------------------

nm_sym(A::AbstractMatrix)  = (A + A') / 2
nm_symb(X) = (X .+ permutedims(X, (2, 1, 3))) ./ 2

# Independent matrix exponential of the symmetric part of M (eigendecomposition)
function nm_G(M::AbstractMatrix)
    E = eigen(Symmetric(nm_sym(M)))
    return E.vectors * Diagonal(exp.(E.values)) * E.vectors'
end

# Independent reference forward pass
function nm_expected(X::AbstractArray{T,3}, M) where {T}
    G = nm_G(M)
    Y = similar(X)
    for k in axes(X, 3)
        Y[:, :, k] = G * X[:, :, k] * G'
    end
    return Y
end

# Independent reference pullback: formulas derived by hand.
#   Ḡ = Σ_k ( Ȳ_k G X_k + X_k G Ȳ_k ),   X̄_k = G Ȳ_k G,
#   M̄ = sym( V ( (Vᵀ Ḡ V) ∘ Φ ) Vᵀ ),  Φ_ij = (e^λi - e^λj)/(λi - λj), Φ_ii = e^λi
function nm_expected_pullback(X::AbstractArray{T,3}, M, Ȳ) where {T}
    E = eigen(Symmetric(nm_sym(M)))
    V, λ = E.vectors, E.values
    G = V * Diagonal(exp.(λ)) * V'
    n = size(X, 1)
    Φ = [i == j ? exp(λ[i]) : (exp(λ[i]) - exp(λ[j])) / (λ[i] - λ[j]) for i in 1:n, j in 1:n]
    X̄ = similar(X)
    Ḡ = zeros(T, n, n)
    for k in axes(X, 3)
        Xk, Yk = X[:, :, k], Ȳ[:, :, k]
        X̄[:, :, k] = G * Yk * G
        Ḡ += Yk * G * Xk + Xk * G * Yk
    end
    S̄ = V * ((V' * Ḡ * V) .* Φ) * V'
    return X̄, nm_sym(S̄)
end

# Central finite-difference gradient of a scalar function f at array x
function nm_fd_grad(f, x::AbstractArray{<:Real}; h = 1e-6)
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

# Layer with prescribed raw matrix M
function nm_layer(M::AbstractMatrix{T}; threaded = false) where {T}
    l = NorMat(size(M, 1); type = T, threaded = threaded)
    l.M .= M
    return l
end

# Layer with generic random parameters (M deliberately non symmetric)
nm_randlayer(n::Int, ::Type{T} = Float64; scale = 0.3, threaded = false) where {T} =
    nm_layer(T.(scale .* randn(n, n)); threaded = threaded)

# Copy of a layer with another M
nm_with(l::NorMat, M) = nm_layer(M; threaded = l.threaded)

# Orthogonal congruence U A Uᵀ slice-wise
function nm_conj(U, A::AbstractArray{<:Real,3})
    B = similar(A)
    for k in axes(A, 3)
        B[:, :, k] = U * A[:, :, k] * U'
    end
    return B
end

# Run the custom rrule by hand
nm_rule(l::NorMat, X) = ChainRulesCore.rrule(normat_batch, X, l.M, l.threaded)

# Loss used for finite differences
nm_loss(l::NorMat, X, Ȳ) = sum(Ȳ .* l(X))

# Wrapper exposing only differentiable arguments, with symmetrized input
# (the layer returns the cotangent projected on symmetric matrices).
nm_fwd_sym(X, M; threaded) = normat_batch(nm_symb(X), M, threaded)

function ChainRulesCore.rrule(::typeof(nm_fwd_sym), X, M; threaded)
    Y, pb = ChainRulesCore.rrule(normat_batch, nm_symb(X), M, threaded)
    function nm_fwd_sym_pullback(Ȳ)
        _, X̄, M̄, _ = pb(Ȳ)
        return ChainRulesCore.NoTangent(), nm_symb(X̄), M̄
    end
    return Y, nm_fwd_sym_pullback
end

# ------------------------------------------------------------
# NorMat tests
# ------------------------------------------------------------

@testset "NorMat" begin

    Random.seed!(1234)

    # ========================================================
    @testset "Constructors" begin
        n = 4

        l = NorMat(n)
        @test l isa NorMat{Float64}
        @test l.M isa Matrix{Float64}
        @test size(l.M) == (n, n)
        @test l.M == zeros(n, n)
        @test !l.threaded

        l32 = NorMat(n; type = Float32, threaded = true)
        @test l32 isa NorMat{Float32}
        @test l32.M isa Matrix{Float32}
        @test l32.threaded

        # Invalid initializations
        @test_throws ArgumentError NorMat(n; init = :unknown)
        @test_throws ArgumentError NorMat(n; init = ones(n, n))   # not Symmetric/Hermitian

        # Distinct layers do not share parameter storage
        la, lb = NorMat(n), NorMat(n)
        la.M .= 5.0
        @test all(lb.M .== 0.0)
    end

    # ========================================================
    @testset "Metadata: dims, parameters, learnable, show" begin
        n = 4
        l = nm_randlayer(n)

        @test dims(l) == (n, n)
        @test parameters(l) == n^2

        p = learnable(l)
        @test p isa NamedTuple
        @test hasproperty(p, :G)
        @test p.G ≈ nm_G(l.M)
        @test issymmetric(p.G) || p.G ≈ p.G'
        @test minimum(eigvals(Symmetric(nm_sym(p.G)))) > 0

        # Initial layer: G = I
        @test learnable(NorMat(n)).G ≈ Matrix{Float64}(I, n, n)
        @test learnable(NorMat(n; type = Float32)).G ≈ Matrix{Float32}(I, n, n)
        @test eltype(learnable(NorMat(n; type = Float32)).G) == Float32

        # Only the symmetric part of M matters for G
        K = randn(n, n); K = K - K'
        @test learnable(nm_layer(l.M + K)).G ≈ p.G

        @test occursin("NorMat", sprint(show, l))
    end

    # ========================================================
    @testset "Initialization from Symmetric / Hermitian matrices" begin
        n = 3
        G0 = Symmetric([2.0 0.2 0.0; 0.2 1.5 0.1; 0.0 0.1 1.2])

        l = NorMat(n; init = G0)
        @test learnable(l).G ≈ Matrix(G0) atol = 1e-9 rtol = 1e-9
        @test l.M ≈ l.M' atol = 1e-10
        @test l.M ≈ log(G0) atol = 1e-9

        # the layer acts as X ↦ G0 X G0
        X = random_spd_batch(Float64, n, 3)
        for k in 1:3
            @test l(X)[:, :, k] ≈ G0 * X[:, :, k] * G0 atol = 1e-9 rtol = 1e-9
        end

        # Hermitian wrapper (real entries)
        H0 = Hermitian(Matrix(G0))
        @test learnable(NorMat(n; init = H0)).G ≈ Matrix(H0) atol = 1e-9 rtol = 1e-9

        # Identity initialization gives M = 0
        @test NorMat(n; init = Symmetric(Matrix(1.0I, n, n))).M ≈ zeros(n, n) atol = 1e-12

        # Wrong size
        @test_throws ArgumentError NorMat(n + 1; init = G0)

        # Not positive definite enough (eigenvalue below the type threshold)
        @test_throws ArgumentError NorMat(n; init = Symmetric(Matrix(Diagonal([1.0, 0.5, 1e-20]))))
        @test_throws ArgumentError NorMat(n; init = Symmetric(Matrix(Diagonal([1.0, 0.5, -0.3]))))
        @test_throws ArgumentError NorMat(2; type = Float32, init = Symmetric(Float32[1 0; 0 1f-8]))

        # Float32 initialization
        G32 = Symmetric(Float32[2 0.2 0; 0.2 1.5 0.1; 0 0.1 1.2])
        l32 = NorMat(n; type = Float32, init = G32)
        @test eltype(l32.M) == Float32
        @test learnable(l32).G ≈ Matrix(G32) rtol = 1e-4
    end

    # ========================================================
    @testset "Forward pass" begin
        n, nb = 4, 5
        X = random_spd_batch(Float64, n, nb)

        # Initial layer is the identity map
        l0 = NorMat(n)
        Y0 = l0(X)
        @test size(Y0) == size(X)
        @test eltype(Y0) == Float64
        @test Y0 ≈ X atol = 1e-10 rtol = 1e-10

        for threaded in (false, true)
            l = nm_randlayer(n; threaded = threaded)
            Y = l(X)

            @test size(Y) == size(X)
            @test eltype(Y) == Float64
            @test all(isfinite, Y)

            # agrees with the independent reference
            @test Y ≈ nm_expected(X, l.M) atol = 1e-9 rtol = 1e-9

            # normat_batch and functor agree
            @test normat_batch(X, l.M, threaded) == Y

            G = nm_G(l.M)
            for k in 1:nb
                Yk, Xk = Y[:, :, k], X[:, :, k]
                @test issymmetric(Yk) || Yk ≈ Yk'
                @test isposdef(Symmetric(nm_sym(Yk)))
                # determinant: det Y = det(G)² det X = exp(2 tr sym(M)) det X
                @test logdet(Symmetric(nm_sym(Yk))) ≈
                      logdet(Symmetric(Xk)) + 2 * tr(nm_sym(l.M)) rtol = 1e-8
                # Sylvester inertia: all eigenvalues stay positive
                @test minimum(eigvals(Symmetric(nm_sym(Yk)))) > 0
            end
        end

        # type stability (serial)
        l = nm_randlayer(n)
        @test (@inferred l(X)) ≈ l(X)

        # input is not mutated, output does not alias input
        Xc = copy(X)
        Y = l(X)
        @test X == Xc
        Y .= 0
        @test X == Xc

        # only the symmetric part of M matters
        K = randn(n, n); K = K - K'
        @test nm_layer(l.M + K)(X) ≈ l(X) atol = 1e-9 rtol = 1e-9

        # linearity in X: homogeneity and additivity
        for c in (1e-3, 0.37, 4.2, 1e3)
            @test l(c .* X) ≈ c .* l(X)
        end
        X2 = random_spd_batch(Float64, n, nb)
        @test l(X .+ X2) ≈ l(X) .+ l(X2)

        # M = 0 and M = -M' kernel: skew M gives identity
        Ksk = randn(n, n); Ksk = Ksk - Ksk'
        @test nm_layer(Ksk)(X) ≈ X atol = 1e-9 rtol = 1e-9

        # scalar M = s I acts as multiplication by exp(2s)
        for s in (-1.0, 0.4, 1.3)
            @test nm_layer(s .* Matrix(1.0I, n, n))(X) ≈ exp(2s) .* X
        end

        # composition of commuting layers: M and 2M ⇒ G = exp(3 sym M)
        M = 0.3 .* randn(n, n)
        l1, l2, l3 = nm_layer(M), nm_layer(2 .* M), nm_layer(3 .* M)
        @test l2(l1(X)) ≈ l3(X) atol = 1e-8 rtol = 1e-8

        # inverse: M and -M undo each other
        @test nm_layer(-M)(nm_layer(M)(X)) ≈ X atol = 1e-8 rtol = 1e-8

        # orthogonal equivariance: U Y(X; M) Uᵀ = Y(U X Uᵀ; U M Uᵀ)
        U = Matrix(qr(randn(n, n)).Q)
        @test nm_layer(U * M * U')(nm_conj(U, X)) ≈ nm_conj(U, nm_layer(M)(X)) atol = 1e-8 rtol = 1e-8

        # batch independence
        Y = l(X)
        for k in 1:nb
            @test l(X[:, :, k:k])[:, :, 1] ≈ Y[:, :, k] atol = 1e-10 rtol = 1e-10
        end

        # threaded and serial agree, also on a larger batch
        Xlarge = random_spd_batch(Float64, 5, 60)
        ls = nm_randlayer(5)
        lt = nm_layer(copy(ls.M); threaded = true)
        @test lt(Xlarge) ≈ ls(Xlarge) atol = 1e-9 rtol = 1e-9

        # extreme (but representable) parameters: output is still SPD
        for s in (-3.0, 3.0)
            Ys = nm_layer(s .* randn(n, n) ./ n)(X)
            for k in 1:nb
                @test minimum(eigvals(Symmetric(nm_sym(Ys[:, :, k])))) > 0
            end
        end

        # any matrix order n; n = 1 reduces to a scalar map x ↦ exp(2m) x
        for m in (1, 2, 6)
            Xm = random_spd_batch(Float64, m, 2)
            lm = nm_randlayer(m)
            @test lm(Xm) ≈ nm_expected(Xm, lm.M) atol = 1e-9 rtol = 1e-9
        end
        l1d = nm_layer(reshape([0.7], 1, 1))
        X1 = random_spd_batch(Float64, 1, 3)
        @test l1d(X1) ≈ exp(1.4) .* X1

        # empty batch
        @test size(NorMat(3)(zeros(3, 3, 0))) == (3, 3, 0)
        @test size(NorMat(3; threaded = true)(zeros(3, 3, 0))) == (3, 3, 0)

        # views (non-owning arrays) are accepted
        Xbig = random_spd_batch(Float64, n, 6)
        Xv = @view Xbig[:, :, 2:5]
        for threaded in (false, true)
            lv = nm_layer(copy(l.M); threaded = threaded)
            @test lv(Xv) ≈ lv(Xbig[:, :, 2:5])
        end

        # Float32 forward
        X32 = random_spd_batch(Float32, 4, 2)
        l32 = nm_randlayer(4, Float32)
        Y32 = l32(X32)
        @test eltype(Y32) == Float32
        @test all(isfinite, Y32)
        for k in 1:2
            @test isposdef(Symmetric(nm_sym(Y32[:, :, k])))
            @test Y32[:, :, k] ≈ Y32[:, :, k]' atol = 2e-5
        end
        l64 = nm_layer(Float64.(l32.M))
        @test Float64.(Y32) ≈ l64(Float64.(X32)) rtol = 1e-3 atol = 1e-4
    end

    # ========================================================
    @testset "Invalid inputs" begin
        # layer and input must share the floating-point type
        @test_throws MethodError NorMat(3; type = Float32)(random_spd_batch(Float64, 3, 2))
        @test_throws MethodError NorMat(3)(random_spd_batch(Float32, 3, 2))
        # matrix order must match the layer
        @test_throws Exception NorMat(3)(random_spd_batch(Float64, 4, 2))
    end

    # ========================================================
    @testset "Backward pass: formulas (rrule by hand)" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)
        Ȳ = randn(n, n, nb)                       # deliberately NOT symmetric

        for threaded in (false, true)
            l = nm_randlayer(n; threaded = threaded)

            Y, pb = nm_rule(l, X)
            @test Y ≈ l(X)

            out = pb(Ȳ)
            @test length(out) == 4
            @test out[1] isa ChainRulesCore.NoTangent
            @test out[4] isa ChainRulesCore.NoTangent
            X̄, M̄ = out[2], out[3]
            @test size(X̄) == size(X)
            @test eltype(X̄) == Float64
            @test size(M̄) == size(l.M)
            @test eltype(M̄) == Float64
            @test all(isfinite, X̄) && all(isfinite, M̄)

            # the gradient with respect to M is symmetric (only sym(M) matters)
            @test M̄ ≈ M̄' atol = 1e-10

            # agrees with the independent closed-form pullback
            X̄ref, M̄ref = nm_expected_pullback(X, l.M, Ȳ)
            @test nm_symb(X̄) ≈ nm_symb(X̄ref) atol = 1e-9 rtol = 1e-9
            @test M̄ ≈ M̄ref atol = 1e-9 rtol = 1e-9

            # thunked cotangent accepted
            out3 = pb(ChainRulesCore.@thunk(Ȳ))
            @test out3[2] ≈ X̄
            @test out3[3] ≈ M̄
        end

        # Closed forms at M = 0 (G = I, Φ ≡ 1): X̄ = Ȳ (sym.), M̄ = sym Σ (Ȳ X + X Ȳ)
        l = NorMat(n)
        _, pb = nm_rule(l, X)
        _, X̄, M̄, _ = pb(Ȳ)
        @test nm_symb(X̄) ≈ nm_symb(Ȳ)
        M̄exp = zeros(n, n)
        for k in 1:nb
            M̄exp += nm_sym(Ȳ[:, :, k] * X[:, :, k] + X[:, :, k] * Ȳ[:, :, k])
        end
        @test M̄ ≈ M̄exp atol = 1e-10

        # Threaded and serial pullbacks agree
        l  = nm_randlayer(n)
        lt = nm_layer(copy(l.M); threaded = true)
        os = nm_rule(l, X)[2](Ȳ)
        ot = nm_rule(lt, X)[2](Ȳ)
        @test ot[2] ≈ os[2] atol = 1e-10 rtol = 1e-10
        @test ot[3] ≈ os[3] atol = 1e-10 rtol = 1e-10

        # Homogeneity: Y is linear in X ⇒ X̄ does not depend on X, M̄ scales with c
        c = 2.5
        o1 = nm_rule(l, X)[2](Ȳ)
        oc = nm_rule(l, c .* X)[2](Ȳ)
        @test oc[2] ≈ o1[2]
        @test oc[3] ≈ c .* o1[3]

        # Linearity in Ȳ
        Ȳ2 = randn(n, n, nb)
        pbl = nm_rule(l, X)[2]
        oa, ob, oab = pbl(Ȳ), pbl(Ȳ2), pbl(2 .* Ȳ .+ 3 .* Ȳ2)
        @test oab[2] ≈ 2 .* oa[2] .+ 3 .* ob[2]
        @test oab[3] ≈ 2 .* oa[3] .+ 3 .* ob[3]

        # Orthogonal equivariance of the gradient
        U = Matrix(qr(randn(n, n)).Q)
        lU = nm_layer(U * l.M * U')
        oU = nm_rule(lU, nm_conj(U, X))[2](nm_conj(U, Ȳ))
        @test nm_symb(oU[2]) ≈ nm_conj(U, nm_symb(o1[2])) atol = 1e-8 rtol = 1e-8
        @test oU[3] ≈ U * o1[3] * U' atol = 1e-8 rtol = 1e-8

        # views
        Xbig = random_spd_batch(Float64, n, 6)
        Xv = @view Xbig[:, :, 2:5]
        Ȳv = randn(n, n, 4)
        oref = nm_rule(l, Xbig[:, :, 2:5])[2](Ȳv)
        for threaded in (false, true)
            lv = nm_layer(copy(l.M); threaded = threaded)
            ov = nm_rule(lv, Xv)[2](Ȳv)
            @test ov[2] ≈ oref[2]
            @test ov[3] ≈ oref[3]
        end

        # empty batch
        _, pb0 = nm_rule(nm_randlayer(3), zeros(3, 3, 0))
        o0 = pb0(zeros(3, 3, 0))
        @test size(o0[2]) == (3, 3, 0)
        @test o0[3] ≈ zeros(3, 3)
    end

    # ========================================================
    @testset "Backward pass: finite differences" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)
        Ȳ = randn(n, n, nb)

        for threaded in (false, true)
            l = nm_randlayer(n; threaded = threaded)
            _, pb = nm_rule(l, X)
            _, ∂X, ∂M, _ = pb(Ȳ)

            # parameter (raw M perturbed entry by entry)
            fd_M = nm_fd_grad(v -> nm_loss(nm_with(l, v), X, Ȳ), l.M)
            @test ∂M ≈ fd_M rtol = 1e-5 atol = 1e-7

            # input: finite differences of the layer applied to the symmetrized input
            fd_X = nm_fd_grad(x -> nm_loss(l, nm_symb(x), Ȳ), X)
            @test nm_symb(∂X) ≈ fd_X rtol = 1e-5 atol = 1e-7

            # input: directional derivative along a random symmetric direction
            Δ = nm_symb(randn(n, n, nb))
            h = 1e-6
            dd = (nm_loss(l, X .+ h .* Δ, Ȳ) - nm_loss(l, X .- h .* Δ, Ȳ)) / 2h
            @test sum(∂X .* Δ) ≈ dd rtol = 1e-5 atol = 1e-7

            # parameter: directional derivative along a random skew direction is zero
            K = randn(n, n); K = K - K'
            @test sum(∂M .* K) ≈ 0 atol = 1e-9
        end

        # larger M (stronger spectrum of G) — exercises the divided differences
        l = nm_layer(Matrix(Diagonal([1.5, 0.5, -0.5, -1.5])) .+ 0.2 .* randn(n, n))
        _, pb = nm_rule(l, X)
        _, ∂X, ∂M, _ = pb(Ȳ)
        @test ∂M ≈ nm_fd_grad(v -> nm_loss(nm_with(l, v), X, Ȳ), l.M) rtol = 1e-5 atol = 1e-6
        @test nm_symb(∂X) ≈ nm_fd_grad(x -> nm_loss(l, nm_symb(x), Ȳ), X) rtol = 1e-5 atol = 1e-6

        # degenerate spectrum (repeated eigenvalues, incl. M = 0 and M = sI):
        # divided differences must be handled without 0/0
        for M0 in (zeros(n, n), 0.4 .* Matrix(1.0I, n, n),
                   Matrix(Diagonal([0.3, 0.3, -0.2, -0.2])))
            l0 = nm_layer(M0)
            _, pb0 = nm_rule(l0, X)
            _, ∂X0, ∂M0, _ = pb0(Ȳ)
            @test all(isfinite, ∂M0) && all(isfinite, ∂X0)
            @test ∂M0 ≈ nm_fd_grad(v -> nm_loss(nm_with(l0, v), X, Ȳ), l0.M) rtol = 1e-5 atol = 1e-6
        end

        # n = 1 edge case
        X1 = random_spd_batch(Float64, 1, 2)
        Ȳ1 = randn(1, 1, 2)
        l1 = nm_layer(reshape([0.4], 1, 1))
        _, pb1 = nm_rule(l1, X1)
        _, ∂X1, ∂M1, _ = pb1(Ȳ1)
        @test ∂M1 ≈ nm_fd_grad(v -> nm_loss(nm_with(l1, v), X1, Ȳ1), l1.M) rtol = 1e-5 atol = 1e-7
        @test ∂X1 ≈ nm_fd_grad(x -> nm_loss(l1, nm_symb(x), Ȳ1), X1) rtol = 1e-5 atol = 1e-7
    end

    # ========================================================
    @testset "Backward pass: ChainRulesTestUtils" begin
        n, nb = 3, 2
        X = random_spd_batch(Float64, n, nb)

        for threaded in (false, true)
            M = 0.3 .* randn(n, n)
            test_rrule(nm_fwd_sym, X, M;
                       fkwargs = (threaded = threaded,),
                       check_inferred = false, rtol = 1e-6, atol = 1e-6)
        end
    end

    # ========================================================
    @testset "Backward pass: Flux and Zygote gradients" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)
        Δ = randn(n, n, nb)

        for threaded in (false, true)
            l = nm_randlayer(n; threaded = threaded)
            Y = l(X)

            # reference: custom rule with Ȳ = 2Y  (loss = Σ Y²)
            _, pb = nm_rule(l, X)
            _, ∂X, ∂M, _ = pb(2 .* Y)

            value, grads = Flux.withgradient(m -> sum(abs2, m(X)), l)
            g = grads[1]
            @test value ≈ sum(abs2, Y)
            @test g !== nothing
            @test g.M ≈ ∂M
            @test g.M ≈ g.M' atol = 1e-8 rtol = 1e-8       # only sym(M) matters

            # gradient with respect to the input through Zygote
            gX = Zygote.gradient(x -> sum(abs2, l(x)), X)[1]
            @test gX ≈ ∂X

            # linear loss with a generic (non symmetric) weight
            loss(m, x) = sum(m(x) .* Δ)
            v2, gr2 = Flux.withgradient(loss, l, X)
            @test isfinite(v2)
            @test gr2[1] !== nothing && gr2[2] !== nothing
            @test all(isfinite, gr2[2])
            @test gr2[1].M ≈ gr2[1].M' atol = 1e-7 rtol = 1e-7
            @test Zygote.gradient(x -> loss(l, x), X)[1] ≈ gr2[2] atol = 1e-7 rtol = 1e-7
        end

        # Float32 gradients keep their type and agree with Float64
        X32 = random_spd_batch(Float32, 4, 2)
        Ȳ32 = randn(Float32, 4, 4, 2)
        l32 = nm_randlayer(4, Float32)
        l64 = nm_layer(Float64.(l32.M))

        o32 = nm_rule(l32, X32)[2](Ȳ32)
        @test eltype(o32[2]) == Float32
        @test eltype(o32[3]) == Float32

        o64 = nm_rule(l64, Float64.(X32))[2](Float64.(Ȳ32))
        @test o32[2] ≈ o64[2] rtol = 1e-3 atol = 1e-3
        @test o32[3] ≈ o64[3] rtol = 1e-3 atol = 1e-3
    end

    # ========================================================
    @testset "Learning: gradient descent recovers a target congruence" begin
        n, nb = 4, 12
        X = random_spd_batch(Float64, n, nb)

        l_target = nm_randlayer(n; scale = 0.25)
        Tg = l_target(X)

        l = NorMat(n)                                   # identity initialization
        loss(m) = sum(abs2, m(X) .- Tg) / sum(abs2, Tg)
        loss0 = loss(l)
        @test loss0 > 1e-6                              # the problem is not trivial

        # gradient descent with step-size backtracking: the loss never increases
        cur = loss0
        lr  = 1.0
        for _ in 1:200
            _, gr = Flux.withgradient(loss, l)
            g = gr[1]
            saved = copy(l.M)
            accepted = false
            for _ in 1:30
                l.M .= saved .- lr .* g.M
                newl = loss(l)
                if isfinite(newl) && newl <= cur
                    cur = newl
                    lr *= 1.5
                    accepted = true
                    break
                end
                lr /= 2
            end
            if !accepted                                # restore and stop
                l.M .= saved
                break
            end
        end

        @test cur ≤ loss0
        @test cur < 0.9 * loss0
        @test all(isfinite, l.M)
        Yl = l(X)
        for k in 1:nb                                   # still a valid layer: output SPD
            @test minimum(eigvals(Symmetric(nm_sym(Yl[:, :, k])))) > 0
        end
    end

    # ========================================================
    @testset "Integration: NorMat followed by BiDMap" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        for threaded in (false, true)
            layers = (nm_randlayer(n; threaded = threaded),
                      BiDMap(n; threaded = threaded))
            f(m) = sum(abs2, m[2](m[1](X)))

            value, grads = Flux.withgradient(f, layers)
            Y = layers[2](layers[1](X))                     # BiDMap is identity at init
            @test Y ≈ layers[1](X)
            @test value ≈ sum(abs2, Y)

            # BiDMap gradient for L = Σ Y² (closed form, see BiDMap tests)
            gd = grads[1][2].d_raw
            g  = [2 * sum(abs2, Y[k, :, :]) + 2 * sum(abs2, Y[:, k, :]) for k in 1:n]
            @test gd ≈ g

            # NorMat gradient flows through BiDMap and matches the stand-alone rule
            _, pb = nm_rule(layers[1], X)
            _, _, ∂M, _ = pb(2 .* Y)                        # BiDMap is identity, Ȳ = 2Y
            @test grads[1][1].M ≈ ∂M
        end
    end

end