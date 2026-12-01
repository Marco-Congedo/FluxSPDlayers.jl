# ==============================================================
#   Test unit for ReEig
#   Y = U max(Λ, ϵ) Uᵀ,   X = U Λ Uᵀ
#
#   The forward pass and the rrule are those of `relur`
#   (ChainRulesSPD), already tested on their own. Here the layer is tested
#   as a user sees it: forward, Zygote gradients, options, integration.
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
# Helpers (prefixed `re_` to avoid clashes with other test files)
# ------------------------------------------------------------

# symmetric part of a batch
re_symb(X) = (X .+ permutedims(X, (2, 1, 3))) ./ 2

# Central finite-difference gradient of a scalar function f at array x
function re_fd_grad(f, x::AbstractArray{<:Real}; h = 1e-6)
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

# SPD (or symmetric) matrix with prescribed eigenvalues and random eigenvectors
function re_with_spectrum(λ::AbstractVector)
    n = length(λ)
    U = Matrix(qr(randn(n, n)).Q)
    return U * Diagonal(λ) * U', U
end

# Batch of nb matrices with the same spectrum and different eigenvectors
re_batch_with_spectrum(λ, nb) = cat((re_with_spectrum(λ)[1] for _ in 1:nb)...; dims = 3)

# Independent reference forward pass
function re_expected(X::AbstractArray{T,3}, ϵ) where {T}
    Y = similar(X, T)
    for k in axes(X, 3)
        E = eigen(Symmetric(X[:, :, k]))
        Y[:, :, k] = E.vectors * Diagonal(max.(E.values, ϵ)) * E.vectors'
    end
    return Y
end

# Independent reference pullback: X̄ = U (Γ ∘ (Uᵀ Ȳ_s U)) Uᵀ, Γ = divided differences of max(·, ϵ)
function re_expected_pullback(X::AbstractArray{T,3}, ϵ, Ȳ) where {T}
    X̄ = similar(X, T)
    for k in axes(X, 3)
        E = eigen(Symmetric(X[:, :, k]))
        λ, U = E.values, E.vectors
        n  = length(λ)
        Ys = (Ȳ[:, :, k] + Ȳ[:, :, k]') / 2
        M  = U' * Ys * U
        Γ  = [i == j || λ[i] == λ[j] ? (λ[i] > ϵ ? one(T) : zero(T)) :
                (max(λ[i], ϵ) - max(λ[j], ϵ)) / (λ[i] - λ[j]) for i in 1:n, j in 1:n]
        X̄[:, :, k] = U * (Γ .* M) * U'
    end
    return X̄
end

# Orthogonal congruence U A Uᵀ slice-wise
function re_conj(U, A::AbstractArray{<:Real,3})
    B = similar(A)
    for k in axes(A, 3)
        B[:, :, k] = U * A[:, :, k] * U'
    end
    return B
end

# Gradient of Σ Ȳ ∘ l(X) with respect to X (through Zygote)
re_grad(l::ReEig, X, Ȳ) = Zygote.gradient(x -> sum(Ȳ .* l(x)), X)[1]

# Loss used for finite differences
re_loss(l::ReEig, X, Ȳ) = sum(Ȳ .* l(X))

# ------------------------------------------------------------
# ReEig tests
# ------------------------------------------------------------

@testset "ReEig" begin

    Random.seed!(1234)

    # ========================================================
    @testset "Constructors" begin

        # Defaults
        l = ReEig()
        @test l isa ReEig{Float64}
        @test l isa FluxSPDlayers.DomainInvariantLayer
        @test l.ϵ == 1e-3
        @test !l.threaded

        # Float32
        l32 = ReEig(type = Float32)
        @test l32 isa ReEig{Float32}
        @test l32.ϵ isa Float32
        @test l32.ϵ === 1.0f-3

        # Custom options (ϵ converted to `type`)
        lc = ReEig(type = Float32, ϵ = 0.25, threaded = true)
        @test lc.ϵ === 0.25f0
        @test lc.threaded

        # ϵ must be positive
        @test_throws ArgumentError ReEig(ϵ = 0)
        @test_throws ArgumentError ReEig(ϵ = -1e-3)

        # Raw field constructor
        ld = ReEig(0.1, true)
        @test ld isa ReEig{Float64}
        @test ld.ϵ == 0.1 && ld.threaded
    end

    # ========================================================
    @testset "Metadata: dims, parameters, learnable, show" begin
        l = ReEig()
        @test dims(l) == "agnostic"
        @test parameters(l) == 0
        @test learnable(l) === nothing

        s = sprint(show, ReEig())
        @test occursin("ReEig", s)
        @test occursin("ϵ", s)
        @test occursin("0.5", sprint(show, ReEig(ϵ = 0.5)))
    end

    # ========================================================
    @testset "Forward pass" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)         # eigenvalues ≥ 1

        # all eigenvalues above ϵ: identity map
        l = ReEig()
        @test l(X) ≈ X

        for ϵ in (0.5, 2.0, 5.0)
            le = ReEig(ϵ = ϵ)
            Y = le(X)

            @test size(Y) == size(X)
            @test eltype(Y) == Float64
            @test all(isfinite, Y)

            # agrees with the independent reference
            @test Y ≈ re_expected(X, ϵ)

            Z = random_spd_batch(Float64, n, nb)
            for k in 1:nb
                Xk, Yk = X[:, :, k], Y[:, :, k]
                λx = eigvals(Symmetric(Xk))
                λy = eigvals(Symmetric(Yk))
                # symmetric, SPD, eigenvalues max(λ, ϵ) ≥ ϵ, same eigenvectors
                @test issymmetric(Yk) || Yk ≈ Yk'
                @test minimum(λy) ≥ ϵ - 1e-10
                @test λy ≈ sort(max.(λx, ϵ))
                @test Yk * Xk ≈ Xk * Yk
                # Y ⪰ X (Loewner order) and the trace/logdet can only increase
                @test minimum(eigvals(Symmetric(Yk - Xk))) ≥ -1e-10
                @test tr(Yk) ≥ tr(Xk) - 1e-10
                @test tr(Yk) ≈ sum(max.(λx, ϵ))
                @test logdet(Symmetric(Yk)) ≥ logdet(Symmetric(Xk)) - 1e-10
            end

            # idempotent
            @test le(Y) ≈ Y

            # non-expansive (projection onto the closed convex set {X ⪰ ϵI}) in Frobenius norm
            Y2 = le(Z)
            for k in 1:nb
                @test norm(Y[:, :, k] - Y2[:, :, k]) ≤ norm(X[:, :, k] - Z[:, :, k]) + 1e-10
            end
        end

        # Input is not mutated, output does not alias input
        l2 = ReEig(ϵ = 2.0)
        Xc = copy(X)
        Y = l2(X)
        @test X == Xc
        Y .= 0
        @test X == Xc

        # Spectrum with eigenvalues below ϵ: explicit reconstruction
        ϵ = 1e-3
        λ = [3.0, 1.0, 0.0005, 1e-7]
        A, U = re_with_spectrum(λ)
        Aa = repeat(A, 1, 1, 2)
        Ya = ReEig(ϵ = ϵ)(Aa)
        for k in 1:2
            @test Ya[:, :, k] ≈ U * Diagonal(max.(λ, ϵ)) * U' atol = 1e-8
            @test eigvals(Symmetric(Ya[:, :, k])) ≈ sort(max.(λ, ϵ)) atol = 1e-8
        end

        # Rank-deficient input: finite output, SPD with smallest eigenvalue ϵ
        v  = randn(3)
        Xs = repeat(v * v', 1, 1, 2)
        Ys = ReEig(ϵ = ϵ)(Xs)
        @test all(isfinite, Ys)
        for k in 1:2
            @test minimum(eigvals(Symmetric(Ys[:, :, k]))) ≈ ϵ atol = 1e-8
            @test isposdef(Symmetric(Ys[:, :, k]))
        end

        # Symmetric indefinite input: all negative eigenvalues are lifted to ϵ
        Xind = repeat([1.0 2.0; 2.0 1.0], 1, 1, 2)                  # eigenvalues −1, 3
        Yind = ReEig(ϵ = ϵ)(Xind)
        @test eigvals(Symmetric(Yind[:, :, 1])) ≈ [ϵ, 3.0] atol = 1e-8

        # Identity and X = cI
        Id = repeat(Matrix(1.0I, n, n), 1, 1, 2)
        @test ReEig(ϵ = 0.5)(Id) ≈ Id
        @test ReEig(ϵ = 2.0)(Id) ≈ repeat(2.0 .* Matrix(1.0I, n, n), 1, 1, 2)      # all rectified
        Xc3 = repeat(3.0 .* Matrix(1.0I, n, n), 1, 1, 2)
        @test ReEig(ϵ = 2.0)(Xc3) ≈ Xc3
        @test ReEig(ϵ = 4.0)(Xc3) ≈ repeat(4.0 .* Matrix(1.0I, n, n), 1, 1, 2)

        # Invariance to orthogonal congruence: f(U X Uᵀ) = U f(X) Uᵀ
        Uo = Matrix(qr(randn(n, n)).Q)
        @test l2(re_conj(Uo, X)) ≈ re_conj(Uo, l2(X))

        # Batch independence
        Y = l2(X)
        for k in 1:nb
            @test l2(X[:, :, k:k])[:, :, 1] ≈ Y[:, :, k]
        end

        # Any matrix order; n = 1 gives max(x, ϵ)
        for m in (1, 2, 7)
            Xm = random_spd_batch(Float64, m, 2)
            @test l2(Xm) ≈ re_expected(Xm, 2.0)
        end
        X1 = random_spd_batch(Float64, 1, 3)
        @test l2(X1) ≈ max.(X1, 2.0)

        # Empty batch
        @test size(l2(zeros(3, 3, 0))) == (3, 3, 0)

        # `threaded` has no effect
        Xlarge = random_spd_batch(Float64, 5, 30)
        @test ReEig(ϵ = 2.0, threaded = true)(Xlarge) ≈ l2(Xlarge)

        # Views (non-owning arrays) are accepted
        Xbig = random_spd_batch(Float64, n, 6)
        Xv = @view Xbig[:, :, 2:5]
        @test l2(Xv) ≈ l2(Xbig[:, :, 2:5])

        # Float32 forward
        X32 = random_spd_batch(Float32, 4, 2)
        l32 = ReEig(type = Float32, ϵ = 2.0)
        Y32 = l32(X32)
        @test eltype(Y32) == Float32
        @test all(isfinite, Y32)
        @test Float64.(Y32) ≈ l2(Float64.(X32)) rtol = 1e-3 atol = 1e-4
        @test eltype(ReEig(type = Float32)(X32)) == Float32
    end

    # ========================================================
    @testset "Invalid inputs" begin
        # layer and input must share the floating-point type
        @test_throws MethodError ReEig(type = Float32)(random_spd_batch(Float64, 3, 2))
        @test_throws MethodError ReEig()(random_spd_batch(Float32, 3, 2))
    end

    # ========================================================
    @testset "Backward pass: formulas (Zygote)" begin
        n, nb = 4, 3
        Ȳ = randn(n, n, nb)                       # deliberately NOT symmetric
        X = random_spd_batch(Float64, n, nb)

        for ϵ in (0.5, 2.0, 5.0)
            l = ReEig(ϵ = ϵ)
            gX = re_grad(l, X, Ȳ)

            @test size(gX) == size(X)
            @test eltype(gX) == Float64
            @test all(isfinite, gX)

            # agrees with the independent divided-difference formula
            @test re_symb(gX) ≈ re_expected_pullback(X, ϵ, Ȳ) atol = 1e-10

            # only the symmetric part of Ȳ matters
            @test re_symb(re_grad(l, X, re_symb(Ȳ))) ≈ re_symb(gX) atol = 1e-10
        end

        # No eigenvalue rectified: identity map, X̄ = Ȳ_s
        Ȳs = re_symb(Ȳ)
        @test re_symb(re_grad(ReEig(ϵ = 0.5), X, Ȳ)) ≈ Ȳs

        # All eigenvalues rectified: constant map, X̄ = 0
        Xsmall = re_batch_with_spectrum([1e-4, 2e-4, 5e-4, 8e-4], nb)
        @test re_symb(re_grad(ReEig(), Xsmall, Ȳ)) ≈ zeros(n, n, nb) atol = 1e-10

        # Mixed spectrum: block structure of U' X̄ U in the eigenbasis of X
        ϵ = 1.0
        λ = [3.0, 1.5, 0.5, 0.01]
        A, U = re_with_spectrum(λ)
        Aa = repeat(A, 1, 1, 2)
        Ȳa = randn(n, n, 2)
        gA = re_symb(re_grad(ReEig(ϵ = ϵ), Aa, Ȳa))
        act = findall(λ .> ϵ)
        rec = findall(λ .≤ ϵ)
        for k in 1:2
            M  = U' * gA[:, :, k] * U
            Mȳ = U' * re_symb(Ȳa)[:, :, k] * U
            for i in act, j in act
                @test M[i, j] ≈ Mȳ[i, j] atol = 1e-8             # active block: Γ = 1
            end
            for i in rec, j in rec
                @test M[i, j] ≈ 0 atol = 1e-8                    # rectified block: Γ = 0
            end
            for i in act, j in rec                               # cross block: Γ = (λᵢ−ϵ)/(λᵢ−λⱼ)
                @test M[i, j] ≈ (λ[i] - ϵ) / (λ[i] - λ[j]) * Mȳ[i, j] atol = 1e-8
            end
        end

        # Repeated eigenvalues: X = cI
        Xcc = repeat(3.0 .* Matrix(1.0I, n, n), 1, 1, 2)
        Ȳc = randn(n, n, 2)
        @test re_symb(re_grad(ReEig(ϵ = 2.0), Xcc, Ȳc)) ≈ re_symb(Ȳc)            # active: Γ ≡ 1
        @test re_symb(re_grad(ReEig(ϵ = 4.0), Xcc, Ȳc)) ≈ zeros(n, n, 2) atol = 1e-10   # rectified

        # n = 1: X̄ = ȳ if x > ϵ, 0 otherwise
        X1 = [0.2, 0.9, 1.7]; X1 = reshape(X1, 1, 1, 3)
        Ȳ1 = randn(1, 1, 3)
        @test re_symb(re_grad(ReEig(ϵ = 1.0), X1, Ȳ1)) ≈ Ȳ1 .* (X1 .> 1.0) atol = 1e-10

        # Each matrix of the batch is treated independently
        l = ReEig(ϵ = 2.0)
        gX = re_grad(l, X, Ȳ)
        for k in 1:nb
            @test re_grad(l, X[:, :, k:k], Ȳ[:, :, k:k])[:, :, 1] ≈ gX[:, :, k]
        end

        # Linearity in Ȳ
        Ȳ2 = randn(n, n, nb)
        @test re_symb(re_grad(l, X, 2 .* Ȳ .+ 3 .* Ȳ2)) ≈
              2 .* re_symb(gX) .+ 3 .* re_symb(re_grad(l, X, Ȳ2))

        # Orthogonal equivariance of the gradient
        Uo = Matrix(qr(randn(n, n)).Q)
        @test re_symb(re_grad(l, re_conj(Uo, X), re_conj(Uo, Ȳ))) ≈ re_conj(Uo, re_symb(gX))

        # views
        Xbig = random_spd_batch(Float64, n, 6)
        Ȳv = randn(n, n, 4)
        @test re_grad(l, @view(Xbig[:, :, 2:5]), Ȳv) ≈ re_grad(l, Xbig[:, :, 2:5], Ȳv)

        # empty batch
        gXe = Zygote.gradient(x -> sum(l(x)), zeros(3, 3, 0))[1]
        @test gXe === nothing || size(gXe) == (3, 3, 0)
    end

    # ========================================================
    @testset "Backward pass: finite differences" begin
        n, nb = 4, 2
        ϵ = 1.0
        # spectrum with two active and two rectified eigenvalues, well away from ϵ
        X = cat((re_with_spectrum([3.0, 1.8, 0.5, 0.01])[1] for _ in 1:nb)...; dims = 3)
        Ȳ = randn(n, n, nb)
        l = ReEig(ϵ = ϵ)
        gX = re_grad(l, X, Ȳ)

        # finite differences of the layer applied to the symmetrized input
        fd_X = re_fd_grad(x -> re_loss(l, re_symb(x), Ȳ), X)
        @test re_symb(gX) ≈ fd_X rtol = 1e-5 atol = 1e-7

        # directional derivative along a random symmetric direction
        Δ = re_symb(randn(n, n, nb))
        h = 1e-6
        dd = (re_loss(l, X .+ h .* Δ, Ȳ) - re_loss(l, X .- h .* Δ, Ȳ)) / 2h
        @test sum(gX .* Δ) ≈ dd rtol = 1e-5 atol = 1e-7

        # random SPD input with the threshold crossing part of the spectrum
        Xr = random_spd_batch(Float64, 3, 3)
        Ȳr = randn(3, 3, 3)
        lr = ReEig(ϵ = 1.5)
        @test re_symb(re_grad(lr, Xr, Ȳr)) ≈ re_fd_grad(x -> re_loss(lr, re_symb(x), Ȳr), Xr) rtol = 1e-5 atol = 1e-6

        # no eigenvalue rectified, all rectified
        for (λ, e) in (([3.0, 2.0, 1.5], 0.5), ([1e-4, 3e-4, 6e-4], 1e-3))
            Xe = cat((re_with_spectrum(λ)[1] for _ in 1:2)...; dims = 3)
            Ȳe = randn(3, 3, 2)
            le = ReEig(ϵ = e)
            @test re_symb(re_grad(le, Xe, Ȳe)) ≈ re_fd_grad(x -> re_loss(le, re_symb(x), Ȳe), Xe) rtol = 1e-5 atol = 1e-7
        end

        # n = 1 edge case
        X1 = reshape([0.2, 1.7], 1, 1, 2)
        Ȳ1 = randn(1, 1, 2)
        l1 = ReEig(ϵ = 1.0)
        @test re_grad(l1, X1, Ȳ1) ≈ re_fd_grad(x -> re_loss(l1, x, Ȳ1), X1) rtol = 1e-5 atol = 1e-7
    end

    # ========================================================
    @testset "Backward pass: Zygote gradients" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        for ϵ in (0.5, 2.0), threaded in (false, true)
            l = ReEig(ϵ = ϵ, threaded = threaded)
            Y = l(X)
            value, grads = Zygote.withgradient(x -> sum(abs2, l(x)), X)
            @test value ≈ sum(abs2, Y)
            gX = grads[1]
            @test gX !== nothing
            @test all(isfinite, gX)
            # d ‖Y‖² = 2⟨Y, dY⟩, i.e. cotangent Ȳ = 2Y
            @test re_symb(gX) ≈ re_expected_pullback(X, ϵ, 2 .* Y) atol = 1e-10
        end

        # Float32 gradients keep their type and agree with Float64
        X32 = random_spd_batch(Float32, 4, 2)
        Ȳ32 = randn(Float32, 4, 4, 2)
        g32 = re_grad(ReEig(type = Float32, ϵ = 2.0), X32, Ȳ32)
        @test eltype(g32) == Float32
        g64 = re_grad(ReEig(ϵ = 2.0), Float64.(X32), Float64.(Ȳ32))
        @test g32 ≈ g64 rtol = 1e-2 atol = 1e-3
    end

    # ========================================================
    @testset "Integration: ReEig and BiDMap" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        # ReEig followed by BiDMap
        for threaded in (false, true)
            layers = (ReEig(ϵ = 2.0, threaded = threaded), BiDMap(n; threaded = threaded))
            f(m) = sum(abs2, m[2](m[1](X)))

            value, grads = Flux.withgradient(f, layers)
            Y = layers[2](layers[1](X))                     # BiDMap is identity at init
            @test Y ≈ layers[1](X)
            @test value ≈ sum(abs2, Y)

            # BiDMap gradient for L = Σ Y² (closed form, see BiDMap tests)
            gd = grads[1][2].d_raw
            g  = [2 * sum(abs2, Y[k, :, :]) + 2 * sum(abs2, Y[:, k, :]) for k in 1:n]
            @test gd ≈ g
        end

        # BiDMap followed by ReEig: the gradient flows back through the rectification
        for threaded in (false, true)
            layers = (BiDMap(n; threaded = threaded), ReEig(ϵ = 2.0, threaded = threaded))
            f(m) = sum(abs2, m[2](m[1](X)))

            value, grads = Flux.withgradient(f, layers)
            @test value ≈ sum(abs2, layers[2](X))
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
            @test gd ≈ re_fd_grad(fd_loss, d0) rtol = 1e-4 atol = 1e-6
        end
    end

end