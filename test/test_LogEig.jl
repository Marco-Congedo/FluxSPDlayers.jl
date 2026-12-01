# ==============================================================
#   Test unit for LogEig
#   Y = U log(Λ) Uᵀ  (robust: U log(max(Λ, ϵ)) Uᵀ),   X = U Λ Uᵀ
#
#   The forward pass and the rrules are those of `logr` / `logr_relu`
#   (ChainRulesSPD), already tested on their own. Here the layer is tested
#   as a user sees it: forward, Zygote gradients, options and integration.
#
#   Assumes (as in runtests.jl): Test, LinearAlgebra, Random, Flux, Zygote,
#   FluxSPDlayers are loaded; BiDMap is available;
#   `random_spd_batch(T, n, nb)` is defined.
# ==============================================================

# ------------------------------------------------------------
# Helpers (prefixed `le_` to avoid clashes with other test files)
# ------------------------------------------------------------

# scalar function f and its derivative, with the robust rectification
le_f(λ, robust, ϵ)  = robust ? log(max(λ, ϵ)) : log(λ)
le_fp(λ, robust, ϵ) = robust ? (λ > ϵ ? 1 / λ : zero(λ)) : 1 / λ

# symmetric part of a batch
le_symb(X) = (X .+ permutedims(X, (2, 1, 3))) ./ 2

# Central finite-difference gradient of a scalar function f at array x
function le_fd_grad(f, x::AbstractArray{<:Real}; h = 1e-6)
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

# Independent reference forward pass
function le_expected(X::AbstractArray{T,3}, robust, ϵ) where {T}
    Y = similar(X, T)
    for k in axes(X, 3)
        E = eigen(Symmetric(X[:, :, k]))
        Y[:, :, k] = E.vectors * Diagonal(le_f.(E.values, robust, ϵ)) * E.vectors'
    end
    return Y
end

# Independent reference pullback: X̄ = U (Γ ∘ (Uᵀ Ȳ_s U)) Uᵀ, Γ = divided differences of f
function le_expected_pullback(X::AbstractArray{T,3}, Ȳ, robust, ϵ) where {T}
    X̄ = similar(X, T)
    for k in axes(X, 3)
        E  = eigen(Symmetric(X[:, :, k]))
        λ, U = E.values, E.vectors
        n  = length(λ)
        Ys = (Ȳ[:, :, k] + Ȳ[:, :, k]') / 2
        M  = U' * Ys * U
        Γ  = [i == j || λ[i] == λ[j] ? le_fp(λ[i], robust, ϵ) :
                (le_f(λ[i], robust, ϵ) - le_f(λ[j], robust, ϵ)) / (λ[i] - λ[j])
              for i in 1:n, j in 1:n]
        X̄[:, :, k] = U * (Γ .* M) * U'
    end
    return X̄
end

# Orthogonal congruence U A Uᵀ slice-wise
function le_conj(U, A::AbstractArray{<:Real,3})
    B = similar(A)
    for k in axes(A, 3)
        B[:, :, k] = U * A[:, :, k] * U'
    end
    return B
end

# Pullback of the layer through Zygote
function le_pullback(l::LogEig, X, Ȳ)
    _, back = Zygote.pullback(x -> l(x), X)
    return back(Ȳ)[1]
end

# Loss used for finite differences
le_loss(l::LogEig, X, Ȳ) = sum(Ȳ .* l(X))

# SPD matrix with prescribed eigenvalues and random eigenvectors
function le_with_spectrum(λ::AbstractVector)
    n = length(λ)
    U = Matrix(qr(randn(n, n)).Q)
    return U * Diagonal(λ) * U', U
end

# ------------------------------------------------------------
# LogEig tests
# ------------------------------------------------------------

@testset "LogEig" begin

    Random.seed!(1234)

    # ========================================================
    @testset "Constructors" begin

        # Defaults
        l = LogEig()
        @test l isa LogEig{Float64}
        @test l isa FluxSPDlayers.DomainInvariantLayer
        @test !l.robust
        @test l.ϵ == sqrt(eps(Float64))
        @test !l.threaded

        # Float32
        l32 = LogEig(type = Float32)
        @test l32 isa LogEig{Float32}
        @test l32.ϵ isa Float32
        @test l32.ϵ == sqrt(eps(Float32))

        # Custom options (ϵ converted to `type`)
        lc = LogEig(type = Float32, robust = true, ϵ = 1e-3, threaded = true)
        @test lc.robust && lc.threaded
        @test lc.ϵ === 1.0f-3

        # ϵ must be positive
        @test_throws ArgumentError LogEig(ϵ = 0)
        @test_throws ArgumentError LogEig(ϵ = -1e-3)

        # Raw field constructor
        ld = LogEig(true, 1e-4, false)
        @test ld isa LogEig{Float64}
        @test ld.robust && ld.ϵ == 1e-4 && !ld.threaded
    end

    # ========================================================
    @testset "Metadata: dims, parameters, learnable, show" begin
        l = LogEig()
        @test dims(l) == "agnostic"
        @test parameters(l) == 0
        @test learnable(l) === nothing

        s = sprint(show, LogEig())
        @test occursin("LogEig", s)
        @test occursin("robust=false", s)
        @test occursin("robust=true", sprint(show, LogEig(robust = true)))
    end

    # ========================================================
    @testset "Forward pass" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        l = LogEig()
        Y = l(X)

        @test size(Y) == size(X)
        @test eltype(Y) == Float64
        @test all(isfinite, Y)

        # agrees with the independent reference
        @test Y ≈ le_expected(X, false, l.ϵ)

        for k in 1:nb
            Xk, Yk = X[:, :, k], Y[:, :, k]
            λx = eigvals(Symmetric(Xk))
            # symmetric, in general not positive definite
            @test issymmetric(Yk) || Yk ≈ Yk'
            # eigenvalues of Y are the logarithms of those of X
            @test eigvals(Symmetric(Yk)) ≈ log.(λx)
            # the exponential of Y gives back X
            @test exp(Symmetric(Yk)) ≈ Xk
            # tr(log X) = logdet(X)
            @test tr(Yk) ≈ logdet(Symmetric(Xk))
        end

        # Input is not mutated, output does not alias input
        Xc = copy(X)
        Y = l(X)
        @test X == Xc
        Y .= 0
        @test X == Xc

        # Identity maps to zero, X = cI to log(c) I
        Xid = repeat(Matrix(1.0I, n, n), 1, 1, 2)
        @test l(Xid) ≈ zeros(n, n, 2) atol = 1e-12
        Xc3 = repeat(3.0 .* Matrix(1.0I, n, n), 1, 1, 2)
        @test l(Xc3) ≈ repeat(log(3.0) .* Matrix(1.0I, n, n), 1, 1, 2)

        # Scaling: log(cX) = log(X) + log(c) I
        for c in (1e-3, 0.37, 4.2, 1e3)
            Xs = c .* X
            Ys = l(Xs)
            for k in 1:nb
                @test Ys[:, :, k] ≈ l(X)[:, :, k] + log(c) * I
            end
        end

        # Inversion: log(X⁻¹) = −log(X)
        Xinv = similar(X)
        for k in 1:nb; Xinv[:, :, k] = inv(Symmetric(X[:, :, k])); end
        @test l(Xinv) ≈ -l(X)

        # Invariance to orthogonal congruence: f(U X Uᵀ) = U f(X) Uᵀ
        U = Matrix(qr(randn(n, n)).Q)
        @test l(le_conj(U, X)) ≈ le_conj(U, l(X))

        # Commuting congruence by a power: log(X²) = 2 log(X)
        X2 = similar(X)
        for k in 1:nb; X2[:, :, k] = X[:, :, k]^2; end
        @test l(X2) ≈ 2 .* l(X)

        # Batch independence
        Y = l(X)
        for k in 1:nb
            @test l(X[:, :, k:k])[:, :, 1] ≈ Y[:, :, k]
        end

        # Any matrix order; n = 1 gives the scalar logarithm
        for m in (1, 2, 7)
            Xm = random_spd_batch(Float64, m, 2)
            @test l(Xm) ≈ le_expected(Xm, false, l.ϵ)
        end
        X1 = random_spd_batch(Float64, 1, 3)
        @test l(X1) ≈ log.(X1)

        # Empty batch
        @test size(l(zeros(3, 3, 0))) == (3, 3, 0)

        # `threaded` has no effect
        Xlarge = random_spd_batch(Float64, 5, 30)
        @test LogEig(threaded = true)(Xlarge) ≈ LogEig()(Xlarge)

        # Views (non-owning arrays) are accepted
        Xbig = random_spd_batch(Float64, n, 6)
        Xv = @view Xbig[:, :, 2:5]
        @test l(Xv) ≈ l(Xbig[:, :, 2:5])

        # Float32 forward
        X32 = random_spd_batch(Float32, 4, 2)
        Y32 = LogEig(type = Float32)(X32)
        @test eltype(Y32) == Float32
        @test all(isfinite, Y32)
        @test Float64.(Y32) ≈ l(Float64.(X32)) rtol = 1e-3 atol = 1e-4

        # The non-robust layer does not depend on `type`
        @test LogEig(type = Float32)(X) ≈ l(X)
    end

    # ========================================================
    @testset "Forward pass: robust" begin
        n = 4
        ϵ = 1e-3

        # spectrum with two eigenvalues below ϵ
        λ = [3.0, 1.0, 1e-6, 1e-8]
        A, U = le_with_spectrum(λ)
        X = repeat(A, 1, 1, 2)
        lr = LogEig(robust = true, ϵ = ϵ)
        Y = lr(X)

        @test all(isfinite, Y)
        @test Y ≈ le_expected(X, true, ϵ)
        for k in 1:2
            Yk = Y[:, :, k]
            @test eigvals(Symmetric(Yk)) ≈ sort(log.(max.(λ, ϵ))) atol = 1e-8
            # same eigenvectors, rectified eigenvalues
            @test Yk ≈ U * Diagonal(log.(max.(λ, ϵ))) * U' atol = 1e-8
            # bounded below by log ϵ
            @test minimum(eigvals(Symmetric(Yk))) ≥ log(ϵ) - 1e-8
        end

        # equals the non-robust layer when all eigenvalues are above ϵ
        Xw = random_spd_batch(Float64, n, 3)             # eigenvalues ≥ 1 > ϵ
        @test lr(Xw) ≈ LogEig()(Xw)

        # equals the non-robust layer applied to the rectified matrix
        Arect = U * Diagonal(max.(λ, ϵ)) * U'
        @test lr(X)[:, :, 1] ≈ LogEig()(reshape(Arect, n, n, 1))[:, :, 1] atol = 1e-8

        # rank-deficient input: finite output with the default ϵ
        v  = randn(3)
        Xs = repeat(v * v', 1, 1, 2)
        @test all(isfinite, LogEig(robust = true)(Xs))

        # type stability of the output and Float32
        X32 = random_spd_batch(Float32, 4, 2)
        l32 = LogEig(type = Float32, robust = true)
        @test eltype(l32(X32)) == Float32
        @test Float64.(l32(X32)) ≈ LogEig(robust = true)(Float64.(X32)) rtol = 1e-3 atol = 1e-4

        # Empty batch and views
        @test size(lr(zeros(3, 3, 0))) == (3, 3, 0)
        Xbig = random_spd_batch(Float64, n, 6)
        @test lr(@view Xbig[:, :, 2:5]) ≈ lr(Xbig[:, :, 2:5])

        # threaded has no effect
        @test LogEig(robust = true, ϵ = ϵ, threaded = true)(X) ≈ Y
    end

    # ========================================================
    @testset "Invalid inputs" begin
        # the robust layer requires ϵ and the input to share the floating-point type
        @test_throws MethodError LogEig(type = Float32, robust = true)(random_spd_batch(Float64, 3, 2))
        @test_throws MethodError LogEig(robust = true)(random_spd_batch(Float32, 3, 2))
    end

    # ========================================================
    @testset "Backward pass: formulas (Zygote pullback)" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)
        Ȳ = randn(n, n, nb)                       # deliberately NOT symmetric

        l = LogEig()
        X̄ = le_pullback(l, X, Ȳ)
        @test size(X̄) == size(X)
        @test eltype(X̄) == Float64
        @test all(isfinite, X̄)

        # agrees with the independent divided-difference formula
        X̄ref = le_expected_pullback(X, Ȳ, false, l.ϵ)
        @test le_symb(X̄) ≈ X̄ref
        # NOTE: the primitive reads only the upper triangle of X, so its cotangent is
        # returned in the upper triangle (off-diagonal entries carry both symmetric
        # contributions, the strict lower triangle is zero). The gradient on the
        # symmetric matrices is therefore its symmetric part, used in all comparisons.
        for k in 1:nb
            Gs = le_symb(X̄)[:, :, k]
            @test Gs ≈ Gs'
            # ⟨X̄, Δ⟩ = ⟨sym(X̄), Δ⟩ for symmetric Δ
            Δk = (let R = randn(n, n); (R + R') / 2 end)
            @test sum(X̄[:, :, k] .* Δk) ≈ sum(Gs .* Δk)
        end

        # only the symmetric part of Ȳ matters
        @test le_symb(le_pullback(l, X, le_symb(Ȳ))) ≈ le_symb(X̄)

        # d tr(log X) = X⁻¹ : with Ȳ = I the gradient is the inverse of X
        Ȳid = repeat(Matrix(1.0I, n, n), 1, 1, nb)
        X̄id = le_pullback(l, X, Ȳid)
        for k in 1:nb
            @test le_symb(X̄id)[:, :, k] ≈ inv(Symmetric(X[:, :, k]))
        end

        # repeated eigenvalues: X = cI ⇒ Γ ≡ 1/c, X̄ = Ȳ_s / c
        Xcc = repeat(2.0 .* Matrix(1.0I, n, n), 1, 1, 2)
        Ȳc  = randn(n, n, 2)
        @test le_symb(le_pullback(l, Xcc, Ȳc)) ≈ le_symb(Ȳc) ./ 2

        # n = 1: X̄ = Ȳ / x
        X1 = random_spd_batch(Float64, 1, 3)
        Ȳ1 = randn(1, 1, 3)
        @test le_symb(le_pullback(l, X1, Ȳ1)) ≈ Ȳ1 ./ X1

        # gradient of each matrix of the batch does not depend on the others
        for k in 1:nb
            @test le_pullback(l, X[:, :, k:k], Ȳ[:, :, k:k])[:, :, 1] ≈ X̄[:, :, k]   # same convention
        end

        # linearity in Ȳ
        Ȳ2 = randn(n, n, nb)
        @test le_symb(le_pullback(l, X, 2 .* Ȳ .+ 3 .* Ȳ2)) ≈ 2 .* le_symb(X̄) .+ 3 .* le_symb(le_pullback(l, X, Ȳ2))

        # orthogonal equivariance of the gradient
        U = Matrix(qr(randn(n, n)).Q)
        @test le_symb(le_pullback(l, le_conj(U, X), le_conj(U, Ȳ))) ≈ le_conj(U, le_symb(X̄))

        # scaling: log(cX) = log X + log c I ⇒ X̄(cX) = X̄(X) / c
        c = 2.5
        @test le_symb(le_pullback(l, c .* X, Ȳ)) ≈ le_symb(X̄) ./ c

        # views
        Xbig = random_spd_batch(Float64, n, 6)
        Ȳv = randn(n, n, 4)
        @test le_pullback(l, @view(Xbig[:, :, 2:5]), Ȳv) ≈ le_pullback(l, Xbig[:, :, 2:5], Ȳv)

        # robust: rectified eigenvalues have zero gradient, formula agrees with the reference
        ϵ = 1e-3
        λ = [3.0, 1.0, 1e-6, 1e-8]
        A, U2 = le_with_spectrum(λ)
        Xr = repeat(A, 1, 1, 2)
        Ȳr = randn(n, n, 2)
        lr = LogEig(robust = true, ϵ = ϵ)
        X̄r = le_pullback(lr, Xr, Ȳr)
        @test all(isfinite, X̄r)
        @test le_symb(X̄r) ≈ le_expected_pullback(Xr, Ȳr, true, ϵ) atol = 1e-8 rtol = 1e-6
        for k in 1:2
            E = eigen(Symmetric(Xr[:, :, k]))
            M = E.vectors' * le_symb(X̄r)[:, :, k] * E.vectors
            for i in findall(E.values .≤ ϵ)
                @test M[i, i] ≈ 0 atol = 1e-8
            end
        end

        # robust coincides with non-robust when no eigenvalue is rectified
        @test le_symb(le_pullback(lr, X, Ȳ)) ≈ le_symb(X̄)

        # robust: empty batch
        @test size(le_pullback(lr, zeros(3, 3, 0), zeros(3, 3, 0))) == (3, 3, 0)
    end

    # ========================================================
    @testset "Backward pass: finite differences" begin
        n, nb = 3, 3
        X = random_spd_batch(Float64, n, nb)
        Ȳ = randn(n, n, nb)

        for l in (LogEig(), LogEig(robust = true, ϵ = 1e-3))
            gX = le_pullback(l, X, Ȳ)

            # finite differences of the layer applied to the symmetrized input
            fd_X = le_fd_grad(x -> le_loss(l, le_symb(x), Ȳ), X)
            @test le_symb(gX) ≈ fd_X rtol = 1e-5 atol = 1e-7

            # directional derivative along a random symmetric direction
            Δ = le_symb(randn(n, n, nb))
            h = 1e-6
            dd = (le_loss(l, X .+ h .* Δ, Ȳ) - le_loss(l, X .- h .* Δ, Ȳ)) / 2h
            @test sum(gX .* Δ) ≈ dd rtol = 1e-5 atol = 1e-7
        end

        # strongly anisotropic input
        Xbad = cat((Matrix(Diagonal([20.0, 2.0, 0.2])) .+ 0.01 for _ in 1:2)...; dims = 3)
        Ȳb = randn(3, 3, 2)
        l = LogEig()
        @test le_symb(le_pullback(l, Xbad, Ȳb)) ≈ le_fd_grad(x -> le_loss(l, le_symb(x), Ȳb), Xbad) rtol = 1e-4 atol = 1e-6

        # robust with rectified eigenvalues
        A, _ = le_with_spectrum([3.0, 1.0, 1e-8])
        Xrr = repeat(A, 1, 1, 2)
        lr = LogEig(robust = true, ϵ = 1e-3)
        @test le_symb(le_pullback(lr, Xrr, Ȳb)) ≈ le_fd_grad(x -> le_loss(lr, le_symb(x), Ȳb), Xrr) rtol = 1e-4 atol = 1e-6

        # n = 1 edge case
        X1 = random_spd_batch(Float64, 1, 2)
        Ȳ1 = randn(1, 1, 2)
        @test le_pullback(l, X1, Ȳ1) ≈ le_fd_grad(x -> le_loss(l, x, Ȳ1), X1) rtol = 1e-5 atol = 1e-7
    end

    # ========================================================
    @testset "Backward pass: Zygote gradients" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        for l in (LogEig(), LogEig(robust = true, ϵ = 1e-3), LogEig(threaded = true))
            Y = l(X)
            value, grads = Zygote.withgradient(x -> sum(abs2, l(x)), X)
            @test value ≈ sum(abs2, Y)
            gX = grads[1]
            @test gX !== nothing
            @test all(isfinite, gX)
            # d ‖Y‖² = 2⟨Y, dY⟩, i.e. cotangent Ȳ = 2Y
            @test le_symb(gX) ≈ le_expected_pullback(X, 2 .* Y, l.robust, l.ϵ)
        end

        # Float32 gradients keep their type and agree with Float64
        X32 = random_spd_batch(Float32, 4, 2)
        Ȳ32 = randn(Float32, 4, 4, 2)
        for l32 in (LogEig(type = Float32), LogEig(type = Float32, robust = true))
            g32 = le_pullback(l32, X32, Ȳ32)
            @test eltype(g32) == Float32
            l64 = LogEig(type = Float64, robust = l32.robust)
            g64 = le_pullback(l64, Float64.(X32), Float64.(Ȳ32))
            @test g32 ≈ g64 rtol = 1e-2 atol = 1e-3
        end
    end

    # ========================================================
    @testset "Integration: BiDMap followed by LogEig" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        for robust in (false, true), threaded in (false, true)
            layers = (BiDMap(n; threaded = threaded),
                      LogEig(robust = robust, ϵ = 1e-6, threaded = threaded))
            f(m) = sum(abs2, m[2](m[1](X)))

            value, grads = Flux.withgradient(f, layers)
            Y = layers[2](layers[1](X))                     # BiDMap is identity at init
            @test Y ≈ layers[2](X)
            @test value ≈ sum(abs2, Y)

            # the gradient reaches BiDMap
            gd = grads[1][1].d_raw
            @test all(isfinite, gd)
            @test any(!iszero, gd)

            # and agrees with finite differences with respect to the diagonal parameters of BiDMap
            d0 = copy(layers[1].d_raw)
            function fd_loss(d)
                b = BiDMap(n; threaded = threaded)
                b.d_raw .= d
                return sum(abs2, layers[2](b(X)))
            end
            @test gd ≈ le_fd_grad(fd_loss, d0) rtol = 1e-4 atol = 1e-6
        end
    end

end