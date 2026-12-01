# ==============================================================
#   Test unit for PowCho
#   L Lᵀ = X (+ ϵI if robust),   Y_ij = L_ij (i>j),  Y_ii = g_λᵢ(L_ii),
#   Y_ij = 0 (i<j),   g_λ(d) = (d^λ − 1)/λ,  g_0 = log
#
#   Assumes (as in runtests.jl): Test, LinearAlgebra, Random, Flux, Zygote,
#   FluxSPDlayers are loaded; ChainRulesCore is bound; `test_rrule` is imported;
#   `powcho_batch` is imported from FluxSPDlayers; BiDMap is available;
#   `random_spd_batch(T, n, nb)` is defined.
# ==============================================================

# ------------------------------------------------------------
# Helpers (prefixed `pc_` to avoid clashes with other test files)
# ------------------------------------------------------------

# Independent Box-Cox map and its λ-derivative (Taylor series near λ = 0)
function pc_bc(d, λ)
    ld = log(d)
    abs(λ) < 1e-3 ?
        ld + λ * ld^2 / 2 + λ^2 * ld^3 / 6 + λ^3 * ld^4 / 24 + λ^4 * ld^5 / 120 :
        (d^λ - 1) / λ
end

# ∂g/∂λ = ld² f(x), x = λ ld, f(x) = (eˣ(x−1)+1)/x² = Σ (m+1) xᵐ/(m+2)!
function pc_dbc(d, λ)
    ld = log(d)
    x  = λ * ld
    abs(x) < 1e-2 ?
        ld^2 * (1/2 + x/3 + x^2/8 + x^3/30 + x^4/144) :
        (d^λ * (λ * ld - 1) + 1) / λ^2
end

# symmetric part of a batch
pc_symb(X) = (X .+ permutedims(X, (2, 1, 3))) ./ 2

# SPD batch, optionally scaled (scaling moves the diagonal of L below / above 1)
pc_spd(::Type{T}, n, nb; s = 1.0) where {T} = T(s) .* random_spd_batch(T, n, nb)

# Central finite-difference gradient of a scalar function f at array x
function pc_fd_grad(f, x::AbstractArray{<:Real}; h = 1e-6)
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

# Layer from the exponents λ
pc_layer(λ::AbstractVector; robust = true, ϵ = sqrt(eps(Float64)), threaded = false, T = Float64) =
    PowCho(T.(λ), length(λ), robust, T(ϵ), threaded)

# Layer with generic random exponents
pc_randlayer(n::Int, ::Type{T} = Float64; robust = true, threaded = false, scale = 0.7) where {T} =
    PowCho(T.(scale .* randn(n)), n, robust, sqrt(eps(T)), threaded)

# Copy of a layer with other exponents / other threading mode
pc_with(l::PowCho; λ = l.λ) = PowCho(copy(λ), l.n, l.robust, l.ϵ, l.threaded)
pc_thr(l::PowCho, threaded::Bool) = PowCho(copy(l.λ), l.n, l.robust, l.ϵ, threaded)

# Independent reference forward pass
function pc_expected(X::AbstractArray{T,3}, λ, ϵ, robust) where {T}
    Y = zeros(T, size(X))
    for k in axes(X, 3)
        A = Matrix(X[:, :, k])
        robust && (A += ϵ * I)
        L = Matrix(cholesky(Symmetric(A)).L)
        Y[:, :, k] = tril(L, -1) + Diagonal([pc_bc(L[j, j], λ[j]) for j in 1:size(L, 1)])
    end
    return Y
end

# Independent reference pullback (Murray 2016, explicit inverse)
function pc_expected_pullback(X::AbstractArray{T,3}, λ, ϵ, robust, Ȳ) where {T}
    n = size(X, 1)
    X̄ = similar(X)
    λ̄ = zeros(T, n)
    for k in axes(X, 3)
        A = Matrix(X[:, :, k])
        robust && (A += ϵ * I)
        L  = Matrix(cholesky(Symmetric(A)).L)
        Yb = Ȳ[:, :, k]
        L̄  = tril(Yb, -1)
        for j in 1:n
            d = L[j, j]
            L̄[j, j] = Yb[j, j] * d^(λ[j] - 1)
            λ̄[j]   += Yb[j, j] * pc_dbc(d, λ[j])
        end
        M  = L' * L̄
        P  = tril(M, -1) + Diagonal(diag(M) ./ 2)
        Li = inv(L)
        S  = Li' * P * Li
        X̄[:, :, k] = (S + S') / 2
    end
    return X̄, λ̄
end

# Run the custom rrule by hand
pc_rule(l::PowCho, X) =
    ChainRulesCore.rrule(powcho_batch, X, l.λ, l.ϵ, l.robust, l.threaded)

# Loss used for finite differences
pc_loss(l::PowCho, X, Ȳ) = sum(Ȳ .* l(X))

# Wrapper exposing only the differentiable arguments, with symmetrized input.
# The layer reads only the lower triangle of X and returns a cotangent that is
# symmetric, so raw finite differences are comparable only after symmetrizing X.
pc_fwd(X, λ; eps0, robust, threaded) = powcho_batch(pc_symb(X), λ, eps0, robust, threaded)

function ChainRulesCore.rrule(::typeof(pc_fwd), X, λ; eps0, robust, threaded)
    Y, pb = ChainRulesCore.rrule(powcho_batch, pc_symb(X), λ, eps0, robust, threaded)
    function pc_fwd_pullback(Ȳ)
        _, X̄, λ̄, _, _, _ = pb(Ȳ)
        return ChainRulesCore.NoTangent(), pc_symb(X̄), λ̄
    end
    return Y, pc_fwd_pullback
end

# ------------------------------------------------------------
# PowCho tests
# ------------------------------------------------------------

@testset "PowCho" begin

    Random.seed!(1234)

    # ========================================================
    @testset "Constructors" begin
        n = 4

        # Defaults
        l = PowCho(n)
        @test l isa PowCho{Float64}
        @test l isa FluxSPDlayers.DomainAgnosticLayer
        @test l.λ isa Vector{Float64}
        @test l.λ == zeros(n)
        @test l.n == n
        @test l.robust
        @test l.ϵ == sqrt(eps(Float64))
        @test !l.threaded

        # Float32
        l32 = PowCho(n; type = Float32)
        @test l32 isa PowCho{Float32}
        @test l32.λ isa Vector{Float32}
        @test l32.ϵ isa Float32
        @test l32.ϵ == sqrt(eps(Float32))

        # Custom options (converted to `type`)
        lc = PowCho(3; type = Float32, robust = false, ϵ = 1e-3, init_λ = 0.5, threaded = true)
        @test !lc.robust && lc.threaded
        @test lc.ϵ === 1.0f-3
        @test lc.λ == fill(0.5f0, 3)
        @test PowCho(3; init_λ = -0.25).λ == fill(-0.25, 3)

        # Invalid arguments
        @test_throws ArgumentError PowCho(0)
        @test_throws ArgumentError PowCho(-3)
        @test_throws ArgumentError PowCho(3; ϵ = 0)
        @test_throws ArgumentError PowCho(3; ϵ = -1e-3)

        # Raw field constructor
        ld = PowCho([0.3, -0.2], 2, false, 1e-4, true)
        @test ld isa PowCho{Float64}
        @test ld.λ == [0.3, -0.2] && ld.n == 2 && !ld.robust && ld.ϵ == 1e-4 && ld.threaded

        # Distinct layers do not share parameter storage
        la, lb = PowCho(n), PowCho(n)
        la.λ .= 5.0
        @test all(lb.λ .== 0.0)
    end

    # ========================================================
    @testset "Metadata: dims, parameters, learnable, show" begin
        n = 4
        l = pc_randlayer(n)

        @test dims(l) == (n, n)               # NOT agnostic: λ is tied to n
        @test parameters(l) == n
        @test parameters(PowCho(7)) == 7

        p = learnable(l)
        @test p isa NamedTuple
        @test keys(p) == (:λ,)
        @test p.λ == l.λ

        s = sprint(show, PowCho(n))
        @test occursin("PowCho", s)
        @test occursin("n=4", s)
        @test occursin("robust=true", s)
        @test occursin("robust=false", sprint(show, PowCho(n; robust = false)))
    end

    # ========================================================
    @testset "Box-Cox map" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        # special exponents, no diagonal loading
        cases = ((1.0,  d -> d - 1),
                 (2.0,  d -> (d^2 - 1) / 2),
                 (-1.0, d -> 1 - 1 / d),
                 (0.5,  d -> 2 * (sqrt(d) - 1)),
                 (0.0,  d -> log(d)))
        for (λv, g) in cases
            Y = pc_layer(fill(λv, n); robust = false)(X)
            for k in 1:nb
                L = cholesky(Symmetric(X[:, :, k])).L
                @test diag(Y[:, :, k]) ≈ g.(diag(L))
                @test tril(Y[:, :, k], -1) ≈ tril(Matrix(L), -1)
            end
        end

        # λ = 1 : Y + I is exactly the Cholesky factor
        Y1 = pc_layer(ones(n); robust = false)(X)
        for k in 1:nb
            Lk = Y1[:, :, k] + I
            @test Lk * Lk' ≈ X[:, :, k]
        end

        # continuity at λ → 0, forward
        Y0 = pc_layer(zeros(n); robust = false)(X)
        for λv in (1e-300, 1e-12, 1e-9, 1e-6, -1e-9, -1e-6)
            Yλ = pc_layer(fill(λv, n); robust = false)(X)
            @test Yλ ≈ Y0 rtol = 1e-5 atol = 1e-5
        end
        @test pc_layer(fill(1e-9, n); robust = false)(X) ≈ Y0 rtol = 1e-7

        # g_λ(c d) = c^λ g_λ(d) + g_λ(c)
        λv = [0.7, -0.4, 1.3, 0.0]
        Yb = pc_layer(λv; robust = false)(X)
        c = 1.9
        Yc = pc_layer(λv; robust = false)(c^2 .* X)       # L scales by c
        for k in 1:nb, j in 1:n
            gc = λv[j] == 0 ? log(c) : (c^λv[j] - 1) / λv[j]
            @test Yc[j, j, k] ≈ c^λv[j] * Yb[j, j, k] + gc
            for i in (j + 1):n
                @test Yc[i, j, k] ≈ c * Yb[i, j, k]       # off-diagonal part scales with c
            end
        end
    end

    # ========================================================
    @testset "Forward pass" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        for robust in (false, true), threaded in (false, true)
            l = pc_randlayer(n; robust = robust, threaded = threaded)
            Y = l(X)

            @test size(Y) == size(X)
            @test eltype(Y) == Float64
            @test all(isfinite, Y)

            # agrees with the independent reference
            @test Y ≈ pc_expected(X, l.λ, l.ϵ, robust)

            # powcho_batch and functor agree
            @test powcho_batch(X, l.λ, l.ϵ, robust, threaded) == Y

            for k in 1:nb
                Yk = Y[:, :, k]
                @test all(iszero, triu(Yk, 1))            # lower triangular, exact zeros
                @test !issymmetric(Yk)
            end
        end

        # default init is the logarithm of the diagonal: Σ diag(Y) = ½ logdet(X + ϵI)
        l0 = PowCho(n)
        Y0 = l0(X)
        for k in 1:nb
            @test sum(diag(Y0[:, :, k])) ≈ logdet(Symmetric(X[:, :, k] + l0.ϵ * I)) / 2
        end
        l0nr = PowCho(n; robust = false)
        for k in 1:nb
            @test sum(diag(l0nr(X)[:, :, k])) ≈ logdet(Symmetric(X[:, :, k])) / 2
        end

        # type stability (serial)
        l = pc_randlayer(n)
        @test (@inferred l(X)) ≈ l(X)

        # Input is not mutated, output does not alias input
        Xc = copy(X)
        Y = l(X)
        @test X == Xc
        Y .= 0
        @test X == Xc

        # Robust: diagonal loading X + ϵI before the factorization
        ϵb = 0.5
        lr  = pc_layer(l.λ; robust = true, ϵ = ϵb)
        lnr = pc_layer(l.λ; robust = false)
        Xe = copy(X)
        for k in 1:nb; Xe[:, :, k] += ϵb * I; end
        @test lr(X) ≈ lnr(Xe)

        # Robust: rank-deficient input is accepted and gives finite output
        v  = randn(3)
        Xs = repeat(v * v', 1, 1, 2)
        @test all(isfinite, PowCho(3)(Xs))
        # Not robust: non positive definite input throws
        Xnpd = repeat([1.0 2.0; 2.0 1.0], 1, 1, 2)
        @test_throws PosDefException PowCho(2; robust = false)(Xnpd)

        # Each λᵢ acts only on the i-th diagonal entry
        Y = l(X)
        λ2 = copy(l.λ); λ2[2] += 0.8
        Y2 = pc_with(l; λ = λ2)(X)
        @test Y2[2, 2, :] != Y[2, 2, :]
        Y2[2, 2, :] .= Y[2, 2, :]
        @test Y2 == Y

        # Not invariant to the order of the variables (Cholesky factor)
        perm = reverse(1:n)
        @test norm(l(X[perm, perm, :]) - l(X)[perm, perm, :]) > 1e-3

        # Batch independence
        Y = l(X)
        for k in 1:nb
            @test l(X[:, :, k:k])[:, :, 1] ≈ Y[:, :, k]
        end

        # Threaded and serial agree, also on a larger batch
        Xlarge = random_spd_batch(Float64, 5, 60)
        for robust in (false, true)
            ls = pc_randlayer(5; robust = robust)
            @test pc_thr(ls, true)(Xlarge) ≈ ls(Xlarge)
        end

        # n = 1: Y = g_λ(√(x + ϵ))
        l1 = pc_randlayer(1)
        X1 = random_spd_batch(Float64, 1, 3)
        for k in 1:3
            @test l1(X1)[1, 1, k] ≈ pc_bc(sqrt(X1[1, 1, k] + l1.ϵ), l1.λ[1])
        end

        # Empty batch
        @test size(PowCho(3)(zeros(3, 3, 0))) == (3, 3, 0)
        @test size(PowCho(3; threaded = true)(zeros(3, 3, 0))) == (3, 3, 0)

        # Views (non-owning arrays) are accepted
        Xbig = random_spd_batch(Float64, n, 6)
        Xv = @view Xbig[:, :, 2:5]
        for threaded in (false, true)
            lv = pc_thr(l, threaded)
            @test lv(Xv) ≈ lv(Xbig[:, :, 2:5])
        end

        # Float32 forward
        X32 = random_spd_batch(Float32, 4, 2)
        l32 = pc_randlayer(4, Float32)
        Y32 = l32(X32)
        @test eltype(Y32) == Float32
        @test all(isfinite, Y32)
        l64 = PowCho(Float64.(l32.λ), 4, l32.robust, Float64(l32.ϵ), false)
        @test Float64.(Y32) ≈ l64(Float64.(X32)) rtol = 1e-3 atol = 1e-4
        @test eltype(PowCho(4; type = Float32)(X32)) == Float32
    end

    # ========================================================
    @testset "Invalid inputs" begin
        # layer and input must share the floating-point type
        @test_throws MethodError PowCho(3; type = Float32)(random_spd_batch(Float64, 3, 2))
        @test_throws MethodError PowCho(3)(random_spd_batch(Float32, 3, 2))
        # the order of the input must match the layer
        @test_throws DimensionMismatch PowCho(3)(random_spd_batch(Float64, 4, 2))
        @test_throws DimensionMismatch PowCho(5; threaded = true)(random_spd_batch(Float64, 4, 2))
    end

    # ========================================================
    @testset "Backward pass: formulas (rrule by hand)" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)
        Ȳ = randn(n, n, nb)                       # deliberately full (upper part is ignored)

        for robust in (false, true), threaded in (false, true)
            l = pc_randlayer(n; robust = robust, threaded = threaded)

            Y, pb = pc_rule(l, X)
            @test Y ≈ l(X)

            out = pb(Ȳ)
            @test length(out) == 6
            @test out[1] isa ChainRulesCore.NoTangent
            @test out[4] isa ChainRulesCore.NoTangent
            @test out[5] isa ChainRulesCore.NoTangent
            @test out[6] isa ChainRulesCore.NoTangent
            X̄, λ̄ = out[2], out[3]
            @test size(X̄) == size(X)
            @test eltype(X̄) == Float64
            for k in 1:nb
                @test issymmetric(X̄[:, :, k])
            end
            @test λ̄ isa Vector{Float64}
            @test length(λ̄) == n
            @test all(isfinite, X̄) && all(isfinite, λ̄)

            # agrees with the independent closed-form pullback
            X̄ref, λ̄ref = pc_expected_pullback(X, l.λ, l.ϵ, robust, Ȳ)
            @test X̄ ≈ X̄ref
            @test λ̄ ≈ λ̄ref

            # only the lower triangle of Ȳ matters (the upper triangle of Y is constant)
            Ȳl = copy(Ȳ)
            for k in 1:nb; Ȳl[:, :, k] = tril(Ȳ[:, :, k]); end
            outl = pb(Ȳl)
            @test outl[2] ≈ X̄
            @test outl[3] ≈ λ̄

            # thunked cotangent accepted
            out3 = pb(ChainRulesCore.@thunk(Ȳ))
            @test out3[2] ≈ X̄
            @test out3[3] ≈ λ̄
        end

        # Closed form at λ = 0, no loading: λ̄ᵢ = ½ Σ_batch Ȳᵢᵢ log²(Lᵢᵢ)
        l = pc_layer(zeros(n); robust = false)
        _, pb = pc_rule(l, X)
        _, X̄, λ̄, _, _, _ = pb(Ȳ)
        λ̄exp = zeros(n)
        for k in 1:nb
            L = cholesky(Symmetric(X[:, :, k])).L
            for j in 1:n
                λ̄exp[j] += Ȳ[j, j, k] * log(L[j, j])^2 / 2
            end
        end
        @test λ̄ ≈ λ̄exp

        # The λ-derivative is continuous at λ = 0
        for λv in (1e-12, 1e-9, -1e-9)
            lλ = pc_layer(fill(λv, n); robust = false)
            λ̄λ = pc_rule(lλ, X)[2](Ȳ)[3]
            @test λ̄λ ≈ λ̄ rtol = 1e-6 atol = 1e-8
        end

        # The λ-derivative agrees with the reference on both sides of the series switch |λ log d| = ½
        for λv in (0.05, 0.3, 0.9, 2.0, -0.3, -2.0)
            lλ = pc_layer(fill(λv, n); robust = false)
            λ̄λ = pc_rule(lλ, X)[2](Ȳ)[3]
            @test λ̄λ ≈ pc_expected_pullback(X, lλ.λ, lλ.ϵ, false, Ȳ)[2]
        end

        # n = 1, no loading: X̄ = ȳ L^(λ−2)/2, λ̄ = ȳ ∂g/∂λ
        X1 = random_spd_batch(Float64, 1, 2)
        Ȳ1 = randn(1, 1, 2)
        l1 = pc_layer([0.6]; robust = false)
        _, pb1 = pc_rule(l1, X1)
        _, X̄1, λ̄1, _, _, _ = pb1(Ȳ1)
        L1 = sqrt.(X1[1, 1, :])
        @test X̄1[1, 1, :] ≈ Ȳ1[1, 1, :] .* L1 .^ (0.6 - 2) ./ 2
        @test λ̄1[1] ≈ sum(Ȳ1[1, 1, k] * pc_dbc(L1[k], 0.6) for k in 1:2)

        # Shared exponents: λ̄ sums over the batch, X̄ is computed matrix by matrix
        l = pc_randlayer(n)
        o = pc_rule(l, X)[2](Ȳ)
        λ̄sum = zeros(n)
        for k in 1:nb
            ok = pc_rule(l, X[:, :, k:k])[2](Ȳ[:, :, k:k])
            @test ok[2][:, :, 1] ≈ o[2][:, :, k]
            λ̄sum .+= ok[3]
        end
        @test o[3] ≈ λ̄sum

        # Linearity in Ȳ
        Ȳ2 = randn(n, n, nb)
        pbl = pc_rule(l, X)[2]
        oa, ob, oab = pbl(Ȳ), pbl(Ȳ2), pbl(2 .* Ȳ .+ 3 .* Ȳ2)
        @test oab[2] ≈ 2 .* oa[2] .+ 3 .* ob[2]
        @test oab[3] ≈ 2 .* oa[3] .+ 3 .* ob[3]

        # Threaded and serial pullbacks agree, also on a larger batch
        Xlarge = random_spd_batch(Float64, 5, 60)
        Ȳlarge = randn(5, 5, 60)
        for robust in (false, true)
            ls = pc_randlayer(5; robust = robust)
            os = pc_rule(ls, Xlarge)[2](Ȳlarge)
            ot = pc_rule(pc_thr(ls, true), Xlarge)[2](Ȳlarge)
            @test ot[2] ≈ os[2]
            @test ot[3] ≈ os[3]
        end

        # views
        Xbig = random_spd_batch(Float64, n, 6)
        Xv = @view Xbig[:, :, 2:5]
        Ȳv = randn(n, n, 4)
        oref = pc_rule(l, Xbig[:, :, 2:5])[2](Ȳv)
        for threaded in (false, true)
            ov = pc_rule(pc_thr(l, threaded), Xv)[2](Ȳv)
            @test ov[2] ≈ oref[2]
            @test ov[3] ≈ oref[3]
        end

        # empty batch
        for threaded in (false, true)
            l0 = pc_randlayer(3; threaded = threaded)
            _, pb0 = pc_rule(l0, zeros(3, 3, 0))
            o0 = pb0(zeros(3, 3, 0))
            @test size(o0[2]) == (3, 3, 0)
            @test o0[3] == zeros(3)
        end
    end

    # ========================================================
    @testset "Backward pass: finite differences" begin
        n, nb = 4, 3
        Ȳ = randn(n, n, nb)

        # inputs with the diagonal of L mostly above 1, mostly below 1, and mixed
        for s in (1.0, 0.3, 4.0)
            X = pc_spd(Float64, n, nb; s = s)
            for robust in (false, true), threaded in (false, true)
                l = pc_randlayer(n; robust = robust, threaded = threaded)
                _, pb = pc_rule(l, X)
                _, ∂X, ∂λ, _, _, _ = pb(Ȳ)

                # parameters
                fd_λ = pc_fd_grad(v -> pc_loss(pc_with(l; λ = v), X, Ȳ), l.λ)
                @test ∂λ ≈ fd_λ rtol = 1e-5 atol = 1e-7

                # input: finite differences of the layer applied to the symmetrized input
                fd_X = pc_fd_grad(x -> pc_loss(l, pc_symb(x), Ȳ), X)
                @test ∂X ≈ fd_X rtol = 1e-5 atol = 1e-7

                # input: directional derivative along a random symmetric direction
                Δ = pc_symb(randn(n, n, nb))
                h = 1e-6
                dd = (pc_loss(l, X .+ h .* Δ, Ȳ) - pc_loss(l, X .- h .* Δ, Ȳ)) / 2h
                @test sum(∂X .* Δ) ≈ dd rtol = 1e-5 atol = 1e-7
            end
        end

        # a range of exponent vectors: zero, tiny, positive, negative, large
        X = pc_spd(Float64, n, nb)
        for λv in ([0.0, 0.0, 0.0, 0.0], fill(1e-9, n), [0.3, -0.3, 1.0, 2.5],
                   [-2.0, 0.05, 0.0, 6.0], 2 .* randn(n))
            l = pc_layer(λv; robust = false)
            _, pb = pc_rule(l, X)
            _, ∂X, ∂λ, _, _, _ = pb(Ȳ)
            @test ∂λ ≈ pc_fd_grad(v -> pc_loss(pc_with(l; λ = v), X, Ȳ), l.λ) rtol = 1e-5 atol = 1e-7
            @test ∂X ≈ pc_fd_grad(x -> pc_loss(l, pc_symb(x), Ȳ), X) rtol = 1e-5 atol = 1e-7
        end

        # strongly anisotropic inputs
        Xbad = cat((Matrix(Diagonal([20.0, 2.0, 0.2, 0.02])) .+ 0.01 for _ in 1:2)...; dims = 3)
        Ȳb = randn(4, 4, 2)
        for robust in (false, true)
            l = pc_layer([0.4, -0.5, 0.2, 0.9]; robust = robust)
            _, pb = pc_rule(l, Xbad)
            _, ∂X, ∂λ, _, _, _ = pb(Ȳb)
            @test ∂λ ≈ pc_fd_grad(v -> pc_loss(pc_with(l; λ = v), Xbad, Ȳb), l.λ) rtol = 1e-4 atol = 1e-6
            @test ∂X ≈ pc_fd_grad(x -> pc_loss(l, pc_symb(x), Ȳb), Xbad) rtol = 1e-4 atol = 1e-6
        end

        # n = 1 edge case
        X1 = random_spd_batch(Float64, 1, 2)
        Ȳ1 = randn(1, 1, 2)
        for robust in (false, true)
            l = pc_randlayer(1; robust = robust)
            _, pb = pc_rule(l, X1)
            _, ∂X1, ∂λ1, _, _, _ = pb(Ȳ1)
            @test ∂λ1 ≈ pc_fd_grad(v -> pc_loss(pc_with(l; λ = v), X1, Ȳ1), l.λ) rtol = 1e-5 atol = 1e-7
            @test ∂X1 ≈ pc_fd_grad(x -> pc_loss(l, pc_symb(x), Ȳ1), X1) rtol = 1e-5 atol = 1e-7
        end
    end

    # ========================================================
    @testset "Backward pass: ChainRulesTestUtils" begin
        n, nb = 3, 2
        X = random_spd_batch(Float64, n, nb)

        for robust in (false, true), threaded in (false, true)
            test_rrule(pc_fwd, X, [0.3, -0.2, 0.8];
                       fkwargs = (eps0 = 1e-6, robust = robust, threaded = threaded),
                       check_inferred = false, rtol = 1e-6, atol = 1e-6)
        end
    end

    # ========================================================
    @testset "Backward pass: Flux and Zygote gradients" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        for robust in (false, true), threaded in (false, true)
            l = pc_randlayer(n; robust = robust, threaded = threaded)
            Y = l(X)

            # reference: custom rule with Ȳ = 2Y  (loss = Σ Y²)
            _, pb = pc_rule(l, X)
            _, ∂X, ∂λ, _, _, _ = pb(2 .* Y)

            value, grads = Flux.withgradient(m -> sum(abs2, m(X)), l)
            g = grads[1]
            @test value ≈ sum(abs2, Y)
            @test g !== nothing
            @test g.λ ≈ ∂λ
            @test length(g.λ) == n

            # gradient with respect to the input through Zygote
            gX = Zygote.gradient(x -> sum(abs2, l(x)), X)[1]
            @test gX ≈ ∂X
        end

        # Float32 gradients keep their type and agree with Float64
        X32 = random_spd_batch(Float32, 4, 2)
        Ȳ32 = randn(Float32, 4, 4, 2)
        for robust in (false, true)
            l32 = pc_randlayer(4, Float32; robust = robust)
            l64 = PowCho(Float64.(l32.λ), 4, robust, Float64(l32.ϵ), false)

            o32 = pc_rule(l32, X32)[2](Ȳ32)
            @test eltype(o32[2]) == Float32
            @test o32[3] isa Vector{Float32}

            o64 = pc_rule(l64, Float64.(X32))[2](Float64.(Ȳ32))
            @test o32[2] ≈ o64[2] rtol = 1e-2 atol = 1e-3
            @test o32[3] ≈ o64[3] rtol = 1e-2 atol = 1e-3
        end
    end

    # ========================================================
    @testset "Learning: gradient descent recovers target exponents" begin
        n, nb = 4, 12
        X = random_spd_batch(Float64, n, nb)

        l_target = pc_layer([0.8, -0.5, 0.4, 1.2])
        Tg = l_target(X)

        l = PowCho(n)                                   # default initialization (log)
        loss(m) = sum(abs2, m(X) .- Tg) / sum(abs2, Tg)
        loss0 = loss(l)
        @test loss0 > 1e-6                              # the problem is not trivial

        # gradient descent with step-size backtracking: the loss never increases
        cur = loss0
        lr  = 0.1
        for _ in 1:200
            _, gr = Flux.withgradient(loss, l)
            g = gr[1]
            saved = copy(l.λ)
            accepted = false
            for _ in 1:30
                l.λ .= saved .- lr .* g.λ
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
                l.λ .= saved
                break
            end
        end

        @test cur ≤ loss0
        @test cur < 0.5 * loss0
        @test all(isfinite, l.λ)
        Yl = l(X)
        for k in 1:nb                                   # only the diagonal has been learned:
            @test tril(Yl[:, :, k], -1) == tril(Tg[:, :, k], -1)    # off-diagonal part is untouched
            @test all(iszero, triu(Yl[:, :, k], 1))
        end
    end

    # ========================================================
    @testset "Integration: BiDMap followed by PowCho" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        for robust in (false, true), threaded in (false, true)
            layers = (BiDMap(n; threaded = threaded),
                      pc_randlayer(n; robust = robust, threaded = threaded))
            f(m) = sum(abs2, m[2](m[1](X)))

            value, grads = Flux.withgradient(f, layers)
            Y = layers[2](layers[1](X))                     # BiDMap is identity at init
            @test Y ≈ layers[2](X)
            @test value ≈ sum(abs2, Y)

            # PowCho gradients match the stand-alone rule (BiDMap is identity, Ȳ = 2Y)
            _, pb = pc_rule(layers[2], X)
            _, _, ∂λ, _, _, _ = pb(2 .* Y)
            @test grads[1][2].λ ≈ ∂λ

            # gradients flow back to BiDMap
            @test all(isfinite, grads[1][1].d_raw)
            @test any(!iszero, grads[1][1].d_raw)
        end
    end

end