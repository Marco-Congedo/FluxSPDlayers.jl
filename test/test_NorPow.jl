# ==============================================================
#   Test unit for NorPow
#   Y = Xᵖ = U Λᵖ Uᵀ,   p learnable scalar
#
#   The forward pass and the rrule are those of `powerr_t`
#   (ChainRulesSPD), already tested on their own. Here the layer is tested
#   as a user sees it: forward, Zygote/Flux gradients, options, integration.
#
#   NOTE: the primitive reads only the upper triangle of X, so its cotangent
#   for X is returned in the upper triangle (see the LogEig tests); all the
#   comparisons on X̄ are therefore done on its symmetric part.
#
#   Assumes (as in runtests.jl): Test, LinearAlgebra, Random, Flux, Zygote,
#   FluxSPDlayers are loaded; BiDMap is available;
#   `random_spd_batch(T, n, nb)` is defined.
# ==============================================================

# ------------------------------------------------------------
# Helpers (prefixed `np_` to avoid clashes with other test files)
# ------------------------------------------------------------

# symmetric part of a batch
np_symb(X) = (X .+ permutedims(X, (2, 1, 3))) ./ 2

# Central finite-difference gradient of a scalar function f at array x
function np_fd_grad(f, x::AbstractArray{<:Real}; h = 1e-6)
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

# Layer with prescribed exponent
np_layer(p; threaded = false, T = Float64) = NorPow(T[p], threaded)

# SPD batch with moderate spectrum
np_spd(::Type{T}, n, nb; s = 0.5) where {T} = T(s) .* random_spd_batch(T, n, nb)

# SPD matrix with prescribed eigenvalues and random eigenvectors
function np_with_spectrum(λ::AbstractVector)
    n = length(λ)
    U = Matrix(qr(randn(n, n)).Q)
    return U * Diagonal(λ) * U', U
end

# Independent reference forward pass
function np_expected(X::AbstractArray{T,3}, p) where {T}
    Y = similar(X, T)
    for k in axes(X, 3)
        E = eigen(Symmetric(X[:, :, k]))
        Y[:, :, k] = E.vectors * Diagonal(E.values .^ p) * E.vectors'
    end
    return Y
end

# Independent reference pullback:
#   X̄ = U (Γ ∘ (Uᵀ Ȳ_s U)) Uᵀ,   Γ = divided differences of λ ↦ λᵖ
#   p̄ = Σ_batch ⟨Ȳ, Xᵖ log X⟩
function np_expected_pullback(X::AbstractArray{T,3}, p, Ȳ) where {T}
    X̄ = similar(X, T)
    p̄ = zero(T)
    for k in axes(X, 3)
        E = eigen(Symmetric(X[:, :, k]))
        λ, U = E.values, E.vectors
        n  = length(λ)
        Ys = (Ȳ[:, :, k] + Ȳ[:, :, k]') / 2
        M  = U' * Ys * U
        Γ  = [i == j || λ[i] == λ[j] ? p * λ[i]^(p - 1) :
                (λ[i]^p - λ[j]^p) / (λ[i] - λ[j]) for i in 1:n, j in 1:n]
        X̄[:, :, k] = U * (Γ .* M) * U'
        Z  = U * Diagonal(λ .^ p .* log.(λ)) * U'
        p̄ += sum(Ȳ[:, :, k] .* Z)
    end
    return X̄, p̄
end

# Orthogonal congruence U A Uᵀ slice-wise
function np_conj(U, A::AbstractArray{<:Real,3})
    B = similar(A)
    for k in axes(A, 3)
        B[:, :, k] = U * A[:, :, k] * U'
    end
    return B
end

# Gradients of Σ Ȳ ∘ l(X) with respect to X and to the exponent (through Zygote)
function np_grads(l::NorPow, X, Ȳ)
    gX = Zygote.gradient(x -> sum(Ȳ .* l(x)), X)[1]
    gl = Zygote.gradient(m -> sum(Ȳ .* m(X)), l)[1]
    return gX, gl.p[1]
end

# Loss used for finite differences
np_loss(l::NorPow, X, Ȳ) = sum(Ȳ .* l(X))

# ------------------------------------------------------------
# NorPow tests
# ------------------------------------------------------------

@testset "NorPow" begin

    Random.seed!(1234)

    # ========================================================
    @testset "Constructors" begin

        # Defaults
        l = NorPow()
        @test l isa NorPow{Float64}
        @test l isa FluxSPDlayers.DomainAgnosticLayer
        @test l.p isa Vector{Float64}
        @test l.p == [1.0]
        @test !l.threaded

        # Float32
        l32 = NorPow(type = Float32)
        @test l32 isa NorPow{Float32}
        @test l32.p isa Vector{Float32}
        @test l32.p == Float32[1]

        # Custom options (init_p converted to `type`)
        lc = NorPow(type = Float32, init_p = 0.5, threaded = true)
        @test lc.p isa Vector{Float32} && lc.p == Float32[0.5]
        @test lc.threaded
        @test NorPow(init_p = -2).p == [-2.0]
        @test NorPow(init_p = 0).p == [0.0]

        # Raw field constructor
        ld = NorPow([0.3], true)
        @test ld isa NorPow{Float64}
        @test ld.p == [0.3] && ld.threaded

        # Distinct layers do not share parameter storage
        la, lb = NorPow(), NorPow()
        la.p .= 5.0
        @test lb.p[1] == 1.0
    end

    # ========================================================
    @testset "Metadata: dims, parameters, learnable, show" begin
        l = np_layer(0.3)

        @test dims(l) == "agnostic"
        @test parameters(l) == 1

        p = learnable(l)
        @test p isa NamedTuple
        @test keys(p) == (:p,)
        @test p.p == 0.3

        s = sprint(show, NorPow())
        @test occursin("NorPow", s)
        @test occursin("Float64", s)
        @test occursin("p=1.0", s)
        @test occursin("Float32", sprint(show, NorPow(type = Float32)))
    end

    # ========================================================
    @testset "Forward pass" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        # Initial layer is the identity map
        @test NorPow()(X) ≈ X

        for p in (-1.5, -1.0, -0.3, 0.0, 0.5, 1.0, 2.0, 3.3)
            l = np_layer(p)
            Y = l(X)

            @test size(Y) == size(X)
            @test eltype(Y) == Float64
            @test all(isfinite, Y)

            # agrees with the independent reference
            @test Y ≈ np_expected(X, p)

            for k in 1:nb
                Xk, Yk = X[:, :, k], Y[:, :, k]
                λx = eigvals(Symmetric(Xk))
                # symmetric, SPD, eigenvalues λᵖ
                @test issymmetric(Yk) || Yk ≈ Yk'
                @test minimum(eigvals(Symmetric(Yk))) > 0
                @test eigvals(Symmetric(Yk)) ≈ sort(λx .^ p)
                # logdet(Xᵖ) = p logdet(X)
                @test logdet(Symmetric(Yk)) ≈ p * logdet(Symmetric(Xk)) atol = 1e-10
                # same eigenvectors: Y commutes with X
                @test Yk * Xk ≈ Xk * Yk
            end
        end

        # Special exponents
        Id = repeat(Matrix(1.0I, n, n), 1, 1, nb)
        @test np_layer(0.0)(X) ≈ Id atol = 1e-10                    # p = 0: identity matrix
        X2 = similar(X)
        Xinv = similar(X)
        for k in 1:nb
            X2[:, :, k] = X[:, :, k]^2
            Xinv[:, :, k] = inv(Symmetric(X[:, :, k]))
        end
        @test np_layer(2.0)(X) ≈ X2
        @test np_layer(-1.0)(X) ≈ Xinv
        Yh = np_layer(0.5)(X)                                        # square root
        for k in 1:nb
            @test Yh[:, :, k] * Yh[:, :, k] ≈ X[:, :, k]
        end

        # Input is not mutated, output does not alias input
        l = np_layer(0.7)
        Xc = copy(X)
        Y = l(X)
        @test X == Xc
        Y .= 0
        @test X == Xc

        # The identity is a fixed point for any p; cI maps to cᵖ I
        for p in (-2.0, 0.0, 0.4, 3.0)
            @test np_layer(p)(Id) ≈ Id
            Xc3 = repeat(3.0 .* Matrix(1.0I, n, n), 1, 1, 2)
            @test np_layer(p)(Xc3) ≈ repeat(3.0^p .* Matrix(1.0I, n, n), 1, 1, 2)
        end

        # The eigenvalue 1 is a fixed point; p < 0 reverses the order of the eigenvalues
        A, U = np_with_spectrum([5.0, 1.0, 0.2, 0.01])
        Aa = reshape(A, n, n, 1)
        for p in (-0.7, 0.4, 2.0)
            Ap = np_layer(p)(Aa)[:, :, 1]
            @test eigvals(Symmetric(Ap)) ≈ sort([5.0, 1.0, 0.2, 0.01] .^ p)
            @test Ap * U[:, 2] ≈ U[:, 2] atol = 1e-8               # eigenvector of λ = 1 is untouched
        end
        Aneg = np_layer(-1.0)(Aa)[:, :, 1]
        @test eigvals(Symmetric(Aneg)) ≈ sort(1 ./ [5.0, 1.0, 0.2, 0.01])

        # Powers compose: (Xᵖ)ᵠ = Xᵖᵠ and XᵖXᵠ = Xᵖ⁺ᵠ
        p, q = 0.7, -1.3
        @test np_layer(q)(np_layer(p)(X)) ≈ np_layer(p * q)(X)
        Yp, Yq, Ypq = np_layer(p)(X), np_layer(q)(X), np_layer(p + q)(X)
        for k in 1:nb
            @test Yp[:, :, k] * Yq[:, :, k] ≈ Ypq[:, :, k]
        end

        # Scaling: (cX)ᵖ = cᵖ Xᵖ
        for c in (1e-3, 0.37, 4.2, 1e3)
            @test l(c .* X) ≈ c^0.7 .* l(X)
        end

        # Inversion: (X⁻¹)ᵖ = X⁻ᵖ
        @test l(Xinv) ≈ np_layer(-0.7)(X)

        # Invariance to orthogonal congruence: f(U X Uᵀ) = U f(X) Uᵀ
        Uo = Matrix(qr(randn(n, n)).Q)
        @test l(np_conj(Uo, X)) ≈ np_conj(Uo, l(X))

        # Batch independence
        Y = l(X)
        for k in 1:nb
            @test l(X[:, :, k:k])[:, :, 1] ≈ Y[:, :, k]
        end

        # Any matrix order; n = 1 gives the scalar power
        for m in (1, 2, 7)
            Xm = random_spd_batch(Float64, m, 2)
            @test l(Xm) ≈ np_expected(Xm, 0.7)
        end
        X1 = random_spd_batch(Float64, 1, 3)
        @test l(X1) ≈ X1 .^ 0.7

        # Empty batch
        @test size(l(zeros(3, 3, 0))) == (3, 3, 0)

        # `threaded` has no effect
        Xlarge = random_spd_batch(Float64, 5, 30)
        @test np_layer(0.7; threaded = true)(Xlarge) ≈ l(Xlarge)

        # Views (non-owning arrays) are accepted
        Xbig = random_spd_batch(Float64, n, 6)
        Xv = @view Xbig[:, :, 2:5]
        @test l(Xv) ≈ l(Xbig[:, :, 2:5])

        # Float32 forward
        X32 = random_spd_batch(Float32, 4, 2)
        l32 = np_layer(0.7; T = Float32)
        Y32 = l32(X32)
        @test eltype(Y32) == Float32
        @test all(isfinite, Y32)
        @test Float64.(Y32) ≈ l(Float64.(X32)) rtol = 1e-3 atol = 1e-4
        @test eltype(NorPow(type = Float32)(X32)) == Float32
    end

    # ========================================================
    @testset "Invalid inputs" begin
        # layer and input must share the floating-point type
        @test_throws MethodError NorPow(type = Float32)(random_spd_batch(Float64, 3, 2))
        @test_throws MethodError NorPow()(random_spd_batch(Float32, 3, 2))
    end

    # ========================================================
    @testset "Backward pass: formulas (Zygote)" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)
        Ȳ = randn(n, n, nb)                       # deliberately NOT symmetric

        for p in (-1.2, -0.5, 0.0, 0.5, 1.0, 2.0, 2.7)
            l = np_layer(p)
            gX, gp = np_grads(l, X, Ȳ)

            @test size(gX) == size(X)
            @test eltype(gX) == Float64
            @test all(isfinite, gX) && isfinite(gp)

            # agrees with the independent divided-difference formulas
            X̄ref, p̄ref = np_expected_pullback(X, p, Ȳ)
            @test np_symb(gX) ≈ X̄ref atol = 1e-10
            @test gp ≈ p̄ref atol = 1e-10

            # only the symmetric part of Ȳ matters
            gXs, gps = np_grads(l, X, np_symb(Ȳ))
            @test np_symb(gXs) ≈ np_symb(gX) atol = 1e-10
            @test gps ≈ gp atol = 1e-10
        end

        # Closed forms, with Ȳ_s the symmetric part of Ȳ
        Ȳs = np_symb(Ȳ)
        logX = similar(X)
        for k in 1:nb; logX[:, :, k] = log(Symmetric(X[:, :, k])); end

        #   p = 0 : Y = I does not depend on X, p̄ = ⟨Ȳ, log X⟩
        gX0, gp0 = np_grads(np_layer(0.0), X, Ȳ)
        @test np_symb(gX0) ≈ zeros(n, n, nb) atol = 1e-10
        @test gp0 ≈ sum(Ȳ .* logX)

        #   p = 1 : X̄ = Ȳ_s,  p̄ = ⟨Ȳ, X log X⟩
        gX1, gp1 = np_grads(np_layer(1.0), X, Ȳ)
        @test np_symb(gX1) ≈ Ȳs
        XlogX = similar(X)
        for k in 1:nb; XlogX[:, :, k] = X[:, :, k] * logX[:, :, k]; end
        @test gp1 ≈ sum(Ȳ .* XlogX)

        #   p = 2 : d(X²)[Δ] = ΔX + XΔ ⇒ X̄ = Ȳ_s X + X Ȳ_s
        gX2, _ = np_grads(np_layer(2.0), X, Ȳ)
        for k in 1:nb
            @test np_symb(gX2)[:, :, k] ≈ Ȳs[:, :, k] * X[:, :, k] + X[:, :, k] * Ȳs[:, :, k]
        end

        #   p = −1 : d(X⁻¹)[Δ] = −X⁻¹ΔX⁻¹ ⇒ X̄ = −X⁻¹ Ȳ_s X⁻¹
        gXm, _ = np_grads(np_layer(-1.0), X, Ȳ)
        for k in 1:nb
            Xi = inv(Symmetric(X[:, :, k]))
            @test np_symb(gXm)[:, :, k] ≈ -Xi * Ȳs[:, :, k] * Xi
        end

        # Repeated eigenvalues: X = cI ⇒ Γ ≡ p c^(p−1), X̄ = p c^(p−1) Ȳ_s, p̄ = cᵖ log(c) tr(Ȳ)
        c, p = 2.0, 0.7
        Xcc = repeat(c .* Matrix(1.0I, n, n), 1, 1, 2)
        Ȳc = randn(n, n, 2)
        gXc, gpc = np_grads(np_layer(p), Xcc, Ȳc)
        @test np_symb(gXc) ≈ p * c^(p - 1) .* np_symb(Ȳc)
        @test gpc ≈ c^p * log(c) * sum(tr(Ȳc[:, :, k]) for k in 1:2)

        # n = 1: X̄ = p x^(p−1) ȳ, p̄ = Σ ȳ xᵖ log x
        X1 = random_spd_batch(Float64, 1, 3)
        Ȳ1 = randn(1, 1, 3)
        gX1d, gp1d = np_grads(np_layer(0.6), X1, Ȳ1)
        @test np_symb(gX1d) ≈ 0.6 .* X1 .^ (0.6 - 1) .* Ȳ1
        @test gp1d ≈ sum(Ȳ1 .* X1 .^ 0.6 .* log.(X1))

        # The exponent gradient sums over the batch; X̄ is computed matrix by matrix
        l = np_layer(0.7)
        gX, gp = np_grads(l, X, Ȳ)
        gpsum = 0.0
        for k in 1:nb
            gXk, gpk = np_grads(l, X[:, :, k:k], Ȳ[:, :, k:k])
            @test gXk[:, :, 1] ≈ gX[:, :, k]
            gpsum += gpk
        end
        @test gp ≈ gpsum

        # Linearity in Ȳ
        Ȳ2 = randn(n, n, nb)
        gXa, gpa = np_grads(l, X, Ȳ)
        gXb, gpb = np_grads(l, X, Ȳ2)
        gXab, gpab = np_grads(l, X, 2 .* Ȳ .+ 3 .* Ȳ2)
        @test np_symb(gXab) ≈ 2 .* np_symb(gXa) .+ 3 .* np_symb(gXb)
        @test gpab ≈ 2 * gpa + 3 * gpb

        # Orthogonal equivariance of the gradient
        U = Matrix(qr(randn(n, n)).Q)
        gXU, gpU = np_grads(l, np_conj(U, X), np_conj(U, Ȳ))
        @test np_symb(gXU) ≈ np_conj(U, np_symb(gX))
        @test gpU ≈ gp

        # Scaling: (cX)ᵖ = cᵖ Xᵖ ⇒ X̄(cX) = c^(p−1) X̄(X)
        c = 2.5
        gXs, _ = np_grads(l, c .* X, Ȳ)
        @test np_symb(gXs) ≈ c^(0.7 - 1) .* np_symb(gX)

        # views
        Xbig = random_spd_batch(Float64, n, 6)
        Ȳv = randn(n, n, 4)
        gXv, gpv = np_grads(l, @view(Xbig[:, :, 2:5]), Ȳv)
        gXr, gpr = np_grads(l, Xbig[:, :, 2:5], Ȳv)
        @test gXv ≈ gXr
        @test gpv ≈ gpr

        # empty batch
        gXe = Zygote.gradient(x -> sum(l(x)), zeros(3, 3, 0))[1]
        @test gXe === nothing || size(gXe) == (3, 3, 0)
    end

    # ========================================================
    @testset "Backward pass: finite differences" begin
        n, nb = 3, 3
        X = np_spd(Float64, n, nb)                  # eigenvalues from ≈ 0.5 to a few units
        Ȳ = randn(n, n, nb)

        for p in (-1.5, -0.5, 0.3, 1.0, 2.0)
            l = np_layer(p)
            gX, gp = np_grads(l, X, Ȳ)

            # exponent
            fd_p = np_fd_grad(v -> np_loss(np_layer(v[1]), X, Ȳ), [p])
            @test [gp] ≈ fd_p rtol = 1e-5 atol = 1e-6

            # input: finite differences of the layer applied to the symmetrized input
            fd_X = np_fd_grad(x -> np_loss(l, np_symb(x), Ȳ), X)
            @test np_symb(gX) ≈ fd_X rtol = 1e-5 atol = 1e-6

            # input: directional derivative along a random symmetric direction
            Δ = np_symb(randn(n, n, nb))
            h = 1e-6
            dd = (np_loss(l, X .+ h .* Δ, Ȳ) - np_loss(l, X .- h .* Δ, Ȳ)) / 2h
            @test sum(gX .* Δ) ≈ dd rtol = 1e-5 atol = 1e-6
        end

        # strongly anisotropic input
        Xbad = cat((Matrix(Diagonal([20.0, 2.0, 0.2])) .+ 0.01 for _ in 1:2)...; dims = 3)
        Ȳb = randn(3, 3, 2)
        for p in (-0.5, 0.5)
            l = np_layer(p)
            gX, gp = np_grads(l, Xbad, Ȳb)
            @test [gp] ≈ np_fd_grad(v -> np_loss(np_layer(v[1]), Xbad, Ȳb), [p]) rtol = 1e-4 atol = 1e-6
            @test np_symb(gX) ≈ np_fd_grad(x -> np_loss(l, np_symb(x), Ȳb), Xbad) rtol = 1e-4 atol = 1e-6
        end

        # n = 1 edge case
        X1 = random_spd_batch(Float64, 1, 2)
        Ȳ1 = randn(1, 1, 2)
        l = np_layer(0.7)
        gX1, gp1 = np_grads(l, X1, Ȳ1)
        @test [gp1] ≈ np_fd_grad(v -> np_loss(np_layer(v[1]), X1, Ȳ1), [0.7]) rtol = 1e-5 atol = 1e-7
        @test gX1 ≈ np_fd_grad(x -> np_loss(l, x, Ȳ1), X1) rtol = 1e-5 atol = 1e-7
    end

    # ========================================================
    @testset "Backward pass: Flux and Zygote gradients" begin
        n, nb = 4, 3
        X = np_spd(Float64, n, nb)

        for p in (-0.8, 0.5, 1.0, 1.7), threaded in (false, true)
            l = np_layer(p; threaded = threaded)
            Y = l(X)

            # reference with Ȳ = 2Y  (loss = Σ Y²)
            X̄ref, p̄ref = np_expected_pullback(X, p, 2 .* Y)

            value, grads = Flux.withgradient(m -> sum(abs2, m(X)), l)
            g = grads[1]
            @test value ≈ sum(abs2, Y)
            @test g !== nothing
            @test g.p[1] ≈ p̄ref
            @test length(g.p) == 1

            # gradient with respect to the input through Zygote
            gX = Zygote.gradient(x -> sum(abs2, l(x)), X)[1]
            @test np_symb(gX) ≈ X̄ref
        end

        # Float32 gradients keep their type and agree with Float64
        X32 = np_spd(Float32, 4, 2)
        Ȳ32 = randn(Float32, 4, 4, 2)
        l32 = np_layer(0.7; T = Float32)
        gX32, gp32 = np_grads(l32, X32, Ȳ32)
        @test eltype(gX32) == Float32
        @test gp32 isa Float32
        gX64, gp64 = np_grads(np_layer(0.7), Float64.(X32), Float64.(Ȳ32))
        @test gX32 ≈ gX64 rtol = 1e-2 atol = 1e-3
        @test gp32 ≈ gp64 rtol = 1e-2 atol = 1e-3
    end

    # ========================================================
    @testset "Learning: gradient descent recovers a target exponent" begin
        n, nb = 4, 12
        X = np_spd(Float64, n, nb)

        p_target = 0.4
        Tg = np_layer(p_target)(X)

        l = NorPow()                                    # p = 1, identity
        loss(m) = sum(abs2, m(X) .- Tg) / sum(abs2, Tg)
        loss0 = loss(l)
        @test loss0 > 1e-6                              # the problem is not trivial

        # gradient descent with step-size backtracking: the loss never increases
        cur = loss0
        lr  = 0.1
        for _ in 1:200
            _, gr = Flux.withgradient(loss, l)
            g = gr[1]
            saved = copy(l.p)
            accepted = false
            for _ in 1:30
                l.p .= saved .- lr .* g.p
                newl = loss(l)
                if isfinite(newl) && newl <= cur
                    cur = newl
                    lr *= 1.5
                    accepted = true
                    break
                end
                lr /= 2
            end
            if !accepted                               # restore and stop
                l.p .= saved
                break
            end
        end

        @test cur ≤ loss0
        @test cur < 0.1 * loss0
        @test abs(l.p[1] - p_target) < abs(1.0 - p_target) / 2
        Yl = l(X)
        for k in 1:nb                                   # still a valid layer: output SPD
            @test minimum(eigvals(Symmetric(Yl[:, :, k]))) > 0
        end
    end

    # ========================================================
    @testset "Integration: NorPow followed by BiDMap" begin
        n, nb = 4, 3
        X = np_spd(Float64, n, nb)

        for p in (0.6, 1.4), threaded in (false, true)
            layers = (np_layer(p; threaded = threaded), BiDMap(n; threaded = threaded))
            f(m) = sum(abs2, m[2](m[1](X)))

            value, grads = Flux.withgradient(f, layers)
            Y = layers[2](layers[1](X))                     # BiDMap is identity at init
            @test Y ≈ layers[1](X)
            @test value ≈ sum(abs2, Y)

            # BiDMap gradient for L = Σ Y² (closed form, see BiDMap tests)
            gd = grads[1][2].d_raw
            g  = [2 * sum(abs2, Y[k, :, :]) + 2 * sum(abs2, Y[:, k, :]) for k in 1:n]
            @test gd ≈ g

            # NorPow gradient flows through BiDMap and matches the reference (BiDMap is identity, Ȳ = 2Y)
            _, p̄ref = np_expected_pullback(X, p, 2 .* Y)
            @test grads[1][1].p[1] ≈ p̄ref
        end
    end

end