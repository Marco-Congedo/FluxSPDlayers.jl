# ==============================================================
#   Test unit for PolyAct
#   Y_ij = P(X_ij),  P(x) = Σ_{k=k0}^{K} a_k x^k / k!,
#   a_k = softexp(α_k) > 0,   k0 = 0 if zeroterm, else 1
#
#   Assumes (as in runtests.jl): Test, LinearAlgebra, Random, Flux, Zygote,
#   FluxSPDlayers are loaded; ChainRulesCore is bound; `test_rrule` is imported;
#   `polyact_batch` is imported from FluxSPDlayers; BiDMap is available;
#   `random_spd_batch(T, n, nb)` is defined.
# ==============================================================

# ------------------------------------------------------------
# Helpers (prefixed `pa_` to avoid clashes with other test files)
# ------------------------------------------------------------

# Independent implementation of the parametrization (does not use the package's)
pa_sig(x) = 1 / (1 + exp(-x))
pa_softplus(x) = max(x, zero(x)) + log1p(exp(-abs(x)))
pa_softexp(α, κ, ϵ)  = ϵ + (1 - ϵ) * pa_softplus(κ * α) / pa_softplus(κ)
pa_dsoftexp(α, κ, ϵ) = (1 - ϵ) * κ * pa_sig(κ * α) / pa_softplus(κ)
# inverse of softexp, for a > ϵ
function pa_isoftexp(a, κ, ϵ)
    y = (a - ϵ) / (1 - ϵ) * pa_softplus(κ)
    return (y + log(-expm1(-y))) / κ
end

# Applied coefficients of a layer, from the independent reference
pa_coefs(l::PolyAct) = [pa_softexp(a, l.curvature, l.c_min) for a in l.α]

# Polynomial and derivative, scalar
function pa_poly(x, a, K, zeroterm)
    k0 = zeroterm ? 0 : 1
    return sum(a[k - k0 + 1] * x^k / factorial(k) for k in k0:K)
end
function pa_dpoly(x, a, K, zeroterm)
    k0 = zeroterm ? 0 : 1
    return sum(a[k - k0 + 1] * x^(k - 1) / factorial(k - 1) for k in max(k0, 1):K)
end

# Independent reference forward pass (entry-wise)
pa_expected(X, a, K, zeroterm) = map(x -> pa_poly(x, a, K, zeroterm), X)

# Independent reference pullback
function pa_expected_pullback(X, l::PolyAct, Ȳ)
    a  = pa_coefs(l)
    k0 = l.zeroterm ? 0 : 1
    X̄  = Ȳ .* map(x -> pa_dpoly(x, a, l.K, l.zeroterm), X)
    ᾱ  = map(eachindex(l.α)) do i
        p = k0 + i - 1
        sum(Ȳ .* X .^ p) / factorial(p) * pa_dsoftexp(l.α[i], l.curvature, l.c_min)
    end
    return X̄, ᾱ
end

# Central finite-difference gradient of a scalar function f at array x
function pa_fd_grad(f, x::AbstractArray{<:Real}; h = 1e-6)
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

# Layer with prescribed applied coefficients a (a[1] is a₀ if zeroterm)
function pa_layer(a::AbstractVector; zeroterm = false, κ = 6, ϵ = 1e-4,
                  oddonly = true, threaded = false, T = Float64)
    K = length(a) - (zeroterm ? 1 : 0)
    α = T[pa_isoftexp(ai, κ, ϵ) for ai in a]
    return PolyAct(α, K, zeroterm, oddonly, T(κ), T(ϵ), threaded)
end

# Layer with generic random raw parameters (default init plus a random shift)
function pa_randlayer(K::Int, ::Type{T} = Float64; zeroterm = false, threaded = false,
                      scale = 0.4, kwargs...) where {T}
    l = PolyAct(K; type = T, zeroterm = zeroterm, threaded = threaded, kwargs...)
    l.α .+= T(scale) .* randn(T, length(l.α))
    return l
end

# Copy of a layer with other raw parameters
pa_with(l::PolyAct; α = l.α) =
    PolyAct(copy(α), l.K, l.zeroterm, l.oddonly, l.curvature, l.c_min, l.threaded)

# Same layer, other threading mode
pa_thr(l::PolyAct, threaded::Bool) =
    PolyAct(copy(l.α), l.K, l.zeroterm, l.oddonly, l.curvature, l.c_min, threaded)

# SPD batch with moderate entries (powers do not blow up)
pa_spd(::Type{T}, n, nb; s = 0.4) where {T} = T(s) .* random_spd_batch(T, n, nb)

# Run the custom rrule by hand
pa_rule(l::PolyAct, X) =
    ChainRulesCore.rrule(polyact_batch, X, l.α, l.K, l.zeroterm,
                         l.curvature, l.c_min, l.threaded)

# Loss used for finite differences
pa_loss(l::PolyAct, X, Ȳ) = sum(Ȳ .* l(X))

# Wrapper exposing only the differentiable arguments; the other arguments are
# keywords so that FiniteDifferences never has to perturb them.
pa_fwd(X, α; K, zeroterm, curvature, c_min, threaded) =
    polyact_batch(X, α, K, zeroterm, curvature, c_min, threaded)

function ChainRulesCore.rrule(::typeof(pa_fwd), X, α; K, zeroterm, curvature, c_min, threaded)
    Y, pb = ChainRulesCore.rrule(polyact_batch, X, α, K, zeroterm, curvature, c_min, threaded)
    function pa_fwd_pullback(Ȳ)
        out = pb(Ȳ)
        return ChainRulesCore.NoTangent(), out[2], out[3]
    end
    return Y, pa_fwd_pullback
end

# ------------------------------------------------------------
# PolyAct tests
# ------------------------------------------------------------

@testset "PolyAct" begin

    Random.seed!(1234)

    # ========================================================
    @testset "Constructors" begin

        # Defaults
        l = PolyAct(3)
        @test l isa PolyAct{Float64}
        @test l isa FluxSPDlayers.DomainAgnosticLayer
        @test l.α isa Vector{Float64}
        @test length(l.α) == 3
        @test l.K == 3
        @test !l.zeroterm
        @test l.oddonly
        @test l.curvature == 6.0
        @test l.c_min == sqrt(eps(Float64))
        @test !l.threaded
        @test all(isfinite, l.α)

        # zeroterm adds one parameter
        lz = PolyAct(3; zeroterm = true)
        @test length(lz.α) == 4
        @test lz.zeroterm

        # Float32
        l32 = PolyAct(3; type = Float32)
        @test l32 isa PolyAct{Float32}
        @test l32.α isa Vector{Float32}
        @test l32.curvature isa Float32
        @test l32.c_min isa Float32
        @test l32.c_min == sqrt(eps(Float32))

        # Custom options (converted to `type`)
        lc = PolyAct(2; type = Float32, curvature = 2, c_min = 0.1, oddonly = false,
                     zeroterm = true, threaded = true)
        @test lc.curvature === 2.0f0
        @test lc.c_min === 0.1f0
        @test !lc.oddonly && lc.zeroterm && lc.threaded
        @test length(lc.α) == 3

        # Invalid arguments
        @test_throws ArgumentError PolyAct(0)
        @test_throws ArgumentError PolyAct(-2)
        @test_throws ArgumentError PolyAct(3; curvature = 0)
        @test_throws ArgumentError PolyAct(3; curvature = -1)
        @test_throws ArgumentError PolyAct(3; c_min = 0)
        @test_throws ArgumentError PolyAct(3; c_min = 1)
        @test_throws ArgumentError PolyAct(3; c_min = -0.1)
        @test_throws ArgumentError PolyAct(3; c_min = 1.5)

        # Raw field constructor
        ld = PolyAct([0.3, 0.1], 2, false, true, 4.0, 0.01, true)
        @test ld isa PolyAct{Float64}
        @test ld.α == [0.3, 0.1] && ld.K == 2 && ld.curvature == 4.0 && ld.threaded

        # Distinct layers do not share parameter storage
        la, lb = PolyAct(3), PolyAct(3)
        la.α .= 5.0
        @test all(lb.α .!= 5.0)
    end

    # ========================================================
    @testset "Metadata: dims, parameters, learnable, show" begin
        l = PolyAct(4)
        @test dims(l) == "agnostic"
        @test parameters(l) == 4
        @test parameters(PolyAct(4; zeroterm = true)) == 5
        @test parameters(PolyAct(1)) == 1

        p = learnable(l)
        @test p isa NamedTuple
        @test keys(p) == (:α,)
        @test length(p.α) == 4
        @test p.α ≈ pa_coefs(l)
        @test all(p.α .> l.c_min)

        s = sprint(show, PolyAct(3))
        @test occursin("Polynomial Activation", s)
        @test occursin("K=3", s)
        @test occursin("zeroterm=false", s)
        @test occursin("zeroterm=true", sprint(show, PolyAct(3; zeroterm = true)))
    end

    # ========================================================
    @testset "Initialization of the coefficients" begin
        for K in (1, 2, 3, 5), zt in (false, true), oo in (false, true)
            for (κ, ϵ) in ((6.0, 1e-4), (2.0, 0.05), (15.0, 1e-8))
                l = PolyAct(K; zeroterm = zt, oddonly = oo, curvature = κ, c_min = ϵ)
                a = learnable(l).α
                @test a ≈ pa_coefs(l)
                k0 = zt ? 0 : 1
                for k in k0:K
                    t = k == 0 ? 0.01 / K :
                        k == 1 ? 1 / K :
                        (oo && iseven(k)) ? ϵ : 1 / K^2
                    @test a[k - k0 + 1] ≈ ϵ + (1 - ϵ) * t rtol = 1e-6
                end
            end
        end

        # K = 1 (no zero term): a₁ = 1, so the initial layer is the identity map
        X = pa_spd(Float64, 4, 3)
        @test PolyAct(1)(X) ≈ X
        # K = 1 with zero term: Y = X + a₀ 11ᵀ, a₀ = c_min + (1-c_min) 0.01
        lz = PolyAct(1; zeroterm = true)
        a0 = lz.c_min + (1 - lz.c_min) * 0.01
        @test lz(X) ≈ X .+ a0
    end

    # ========================================================
    @testset "Forward pass" begin
        n, nb = 4, 3
        X = pa_spd(Float64, n, nb)

        for K in (1, 2, 4), zt in (false, true), threaded in (false, true)
            l = pa_randlayer(K; zeroterm = zt, threaded = threaded)
            a = pa_coefs(l)
            Y = l(X)

            @test size(Y) == size(X)
            @test eltype(Y) == Float64
            @test all(isfinite, Y)

            # agrees with the independent reference
            @test Y ≈ pa_expected(X, a, K, zt)

            # polyact_batch and functor agree
            @test polyact_batch(X, l.α, K, zt, l.curvature, l.c_min, threaded) == Y

            for k in 1:nb
                Yk = Y[:, :, k]
                # symmetric, SPD (Schur product theorem), positive diagonal
                @test issymmetric(Yk)
                @test minimum(eigvals(Symmetric(Yk))) > 0
                @test all(diag(Yk) .> 0)
            end
        end

        # type stability (serial)
        l = pa_randlayer(3)
        @test (@inferred l(X)) ≈ l(X)

        # Input is not mutated, output does not alias input
        Xc = copy(X)
        Y = l(X)
        @test X == Xc
        Y .= 0
        @test X == Xc

        # Prescribed coefficients: Y = Σ a_k X∘k / k!
        a = [1.0, 0.5, 0.25, 0.125]
        la = pa_layer(a)
        @test learnable(la).α ≈ a
        @test la(X) ≈ X .+ 0.5 .* X .^ 2 ./ 2 .+ 0.25 .* X .^ 3 ./ 6 .+ 0.125 .* X .^ 4 ./ 24
        laz = pa_layer([0.7; a]; zeroterm = true)
        @test laz.K == 4
        @test laz(X) ≈ 0.7 .+ la(X)

        # a_k = 1 for all k: truncated exponential, Y ≈ exp(X) - 1 for small entries
        lex = pa_layer(ones(10))
        Xs = 0.1 .* X
        @test lex(Xs) ≈ exp.(Xs) .- 1 atol = 1e-8
        lexz = pa_layer(ones(11); zeroterm = true)
        @test lexz(Xs) ≈ exp.(Xs) atol = 1e-8

        # Entry-wise: changing one entry changes only that entry of the output
        Y = l(X)
        X2 = copy(X); X2[1, 2, 1] += 0.3
        Y2 = l(X2)
        @test count(Y2 .!= Y) == 1
        @test Y2[1, 2, 1] ≠ Y[1, 2, 1]

        # Permutation equivariance (entry-wise map), but not orthogonal equivariance
        perm = randperm(n)
        @test l(X[perm, perm, :]) ≈ l(X)[perm, perm, :]
        U = Matrix(qr(randn(n, n)).Q)
        XU = similar(X)
        for k in 1:nb; XU[:, :, k] = U * X[:, :, k] * U'; end
        YU = similar(X)
        for k in 1:nb; YU[:, :, k] = U * l(X)[:, :, k] * U'; end
        @test norm(l(XU) - YU) > 1e-3

        # Linear map when K = 1: homogeneous of degree 1
        l1 = pa_randlayer(1)
        for c in (1e-3, 0.37, 4.2)
            @test l1(c .* X) ≈ c .* l1(X)
        end

        # SPD for extreme raw parameters
        for K in (1, 3), zt in (false, true), α in (-50.0, -5.0, 0.0, 5.0, 20.0)
            lx = PolyAct(K; zeroterm = zt)
            lx.α .= α
            Yx = lx(X)
            @test all(isfinite, Yx)
            for k in 1:nb
                @test minimum(eigvals(Symmetric(Yx[:, :, k]))) > 0
            end
        end

        # Batch independence
        Y = l(X)
        for k in 1:nb
            @test l(X[:, :, k:k])[:, :, 1] ≈ Y[:, :, k]
        end

        # Threaded and serial agree, also on a larger batch
        Xlarge = pa_spd(Float64, 5, 60)
        for zt in (false, true)
            ls = pa_randlayer(3; zeroterm = zt)
            @test pa_thr(ls, true)(Xlarge) ≈ ls(Xlarge)
        end

        # Domain-agnostic: any matrix order
        for m in (1, 3, 7)
            Xm = pa_spd(Float64, m, 2)
            @test l(Xm) ≈ pa_expected(Xm, pa_coefs(l), l.K, l.zeroterm)
        end

        # Empty batch
        @test size(l(zeros(3, 3, 0))) == (3, 3, 0)
        @test size(PolyAct(3; threaded = true)(zeros(3, 3, 0))) == (3, 3, 0)

        # Views (non-owning arrays) are accepted
        Xbig = pa_spd(Float64, 4, 6)
        Xv = @view Xbig[:, :, 2:5]
        for threaded in (false, true)
            lv = pa_thr(l, threaded)
            @test lv(Xv) ≈ lv(Xbig[:, :, 2:5])
        end

        # Float32 forward
        X32 = pa_spd(Float32, 4, 2)
        l32 = pa_randlayer(3, Float32)
        Y32 = l32(X32)
        @test eltype(Y32) == Float32
        @test all(isfinite, Y32)
        l64 = PolyAct(Float64.(l32.α), l32.K, l32.zeroterm, l32.oddonly,
                      Float64(l32.curvature), Float64(l32.c_min), false)
        @test Float64.(Y32) ≈ l64(Float64.(X32)) rtol = 1e-3 atol = 1e-4
        @test eltype(PolyAct(3; type = Float32)(X32)) == Float32
    end

    # ========================================================
    @testset "Invalid inputs" begin
        # layer and input must share the floating-point type
        @test_throws MethodError PolyAct(3; type = Float32)(pa_spd(Float64, 3, 2))
        @test_throws MethodError PolyAct(3)(pa_spd(Float32, 3, 2))
    end

    # ========================================================
    @testset "Backward pass: formulas (rrule by hand)" begin
        n, nb = 4, 3
        X = pa_spd(Float64, n, nb)
        Ȳ = randn(n, n, nb)                       # deliberately NOT symmetric

        for K in (1, 2, 4), zt in (false, true), threaded in (false, true)
            l = pa_randlayer(K; zeroterm = zt, threaded = threaded)

            Y, pb = pa_rule(l, X)
            @test Y ≈ l(X)

            out = pb(Ȳ)
            @test length(out) == 8
            @test out[1] isa ChainRulesCore.NoTangent
            for i in 4:8
                @test out[i] isa ChainRulesCore.NoTangent
            end
            X̄, ᾱ = out[2], out[3]
            @test size(X̄) == size(X)
            @test eltype(X̄) == Float64
            @test ᾱ isa Vector{Float64}
            @test length(ᾱ) == length(l.α)
            @test all(isfinite, X̄) && all(isfinite, ᾱ)

            # agrees with the independent closed-form pullback
            X̄ref, ᾱref = pa_expected_pullback(X, l, Ȳ)
            @test X̄ ≈ X̄ref
            @test ᾱ ≈ ᾱref

            # thunked cotangent accepted
            out3 = pb(ChainRulesCore.@thunk(Ȳ))
            @test out3[2] ≈ X̄
            @test out3[3] ≈ ᾱ
        end

        # K = 1: X̄ = a₁ Ȳ and ᾱ = ⟨Ȳ, X⟩ softexp'(α)
        l = pa_randlayer(1)
        _, X̄, ᾱ, _... = pa_rule(l, X)[2](Ȳ)
        @test X̄ ≈ pa_coefs(l)[1] .* Ȳ
        @test ᾱ[1] ≈ sum(Ȳ .* X) * pa_dsoftexp(l.α[1], l.curvature, l.c_min)

        # zero term: ᾱ₀ = ⟨Ȳ, 1⟩ softexp'(α₀)  (power 0)
        lz = pa_randlayer(2; zeroterm = true)
        oz = pa_rule(lz, X)[2](Ȳ)
        @test oz[3][1] ≈ sum(Ȳ) * pa_dsoftexp(lz.α[1], lz.curvature, lz.c_min)

        # Linearity in Ȳ
        l = pa_randlayer(3)
        pbl = pa_rule(l, X)[2]
        Ȳ2 = randn(n, n, nb)
        oa, ob, oab = pbl(Ȳ), pbl(Ȳ2), pbl(2 .* Ȳ .+ 3 .* Ȳ2)
        @test oab[2] ≈ 2 .* oa[2] .+ 3 .* ob[2]
        @test oab[3] ≈ 2 .* oa[3] .+ 3 .* ob[3]

        # Entry-wise structure: X̄ is zero where Ȳ is zero
        Ȳs = copy(Ȳ); Ȳs[2, 3, :] .= 0
        @test all(pbl(Ȳs)[2][2, 3, :] .== 0)

        # Threaded and serial pullbacks agree, also on a larger batch
        Xlarge = pa_spd(Float64, 5, 60)
        Ȳlarge = randn(5, 5, 60)
        for zt in (false, true)
            ls = pa_randlayer(3; zeroterm = zt)
            os = pa_rule(ls, Xlarge)[2](Ȳlarge)
            ot = pa_rule(pa_thr(ls, true), Xlarge)[2](Ȳlarge)
            @test ot[2] ≈ os[2]
            @test ot[3] ≈ os[3]
        end

        # Permutation equivariance of the gradient
        perm = randperm(n)
        o  = pa_rule(l, X)[2](Ȳ)
        oP = pa_rule(l, X[perm, perm, :])[2](Ȳ[perm, perm, :])
        @test oP[2] ≈ o[2][perm, perm, :]
        @test oP[3] ≈ o[3]

        # Vanishing but finite gradient for very negative raw parameters
        lneg = PolyAct(3)
        lneg.α .= -200.0
        oneg = pa_rule(lneg, X)[2](Ȳ)
        @test all(isfinite, oneg[2]) && all(isfinite, oneg[3])
        @test all(abs.(oneg[3]) .< 1e-6)

        # views
        Xbig = pa_spd(Float64, 4, 6)
        Xv = @view Xbig[:, :, 2:5]
        Ȳv = randn(4, 4, 4)
        oref = pa_rule(l, Xbig[:, :, 2:5])[2](Ȳv)
        for threaded in (false, true)
            ov = pa_rule(pa_thr(l, threaded), Xv)[2](Ȳv)
            @test ov[2] ≈ oref[2]
            @test ov[3] ≈ oref[3]
        end

        # empty batch
        for threaded in (false, true), zt in (false, true)
            l0 = pa_randlayer(3; zeroterm = zt, threaded = threaded)
            _, pb0 = pa_rule(l0, zeros(3, 3, 0))
            o0 = pb0(zeros(3, 3, 0))
            @test size(o0[2]) == (3, 3, 0)
            @test o0[3] == zeros(length(l0.α))
        end
    end

    # ========================================================
    @testset "Backward pass: finite differences" begin
        n, nb = 4, 3
        X = pa_spd(Float64, n, nb)
        Ȳ = randn(n, n, nb)

        for K in (1, 2, 4), zt in (false, true), threaded in (false, true)
            l = pa_randlayer(K; zeroterm = zt, threaded = threaded)
            _, pb = pa_rule(l, X)
            _, ∂X, ∂α, _... = pb(Ȳ)

            # parameters
            fd_α = pa_fd_grad(v -> pa_loss(pa_with(l; α = v), X, Ȳ), l.α)
            @test ∂α ≈ fd_α rtol = 1e-5 atol = 1e-6

            # input: the map is entry-wise, so raw (non-symmetrized) finite differences apply
            fd_X = pa_fd_grad(x -> pa_loss(l, x, Ȳ), X)
            @test ∂X ≈ fd_X rtol = 1e-5 atol = 1e-6
        end

        # other curvature / lower bound
        for (κ, ϵ) in ((1.5, 0.1), (20.0, 0.01))
            l = pa_randlayer(3; zeroterm = true, curvature = κ, c_min = ϵ)
            _, pb = pa_rule(l, X)
            _, ∂X, ∂α, _... = pb(Ȳ)
            @test ∂α ≈ pa_fd_grad(v -> pa_loss(pa_with(l; α = v), X, Ȳ), l.α) rtol = 1e-5 atol = 1e-6
            @test ∂X ≈ pa_fd_grad(x -> pa_loss(l, x, Ȳ), X) rtol = 1e-5 atol = 1e-6
        end

        # n = 1 edge case
        X1 = pa_spd(Float64, 1, 2)
        Ȳ1 = randn(1, 1, 2)
        l = pa_randlayer(3; zeroterm = true)
        _, pb = pa_rule(l, X1)
        _, ∂X1, ∂α1, _... = pb(Ȳ1)
        @test ∂α1 ≈ pa_fd_grad(v -> pa_loss(pa_with(l; α = v), X1, Ȳ1), l.α) rtol = 1e-5 atol = 1e-6
        @test ∂X1 ≈ pa_fd_grad(x -> pa_loss(l, x, Ȳ1), X1) rtol = 1e-5 atol = 1e-6
    end

    # ========================================================
    @testset "Backward pass: ChainRulesTestUtils" begin
        n, nb = 3, 2
        X = pa_spd(Float64, n, nb)

        for K in (1, 3), zt in (false, true), threaded in (false, true)
            l = pa_randlayer(K; zeroterm = zt)
            test_rrule(pa_fwd, X, copy(l.α);
                       fkwargs = (K = K, zeroterm = zt, curvature = l.curvature,
                                  c_min = l.c_min, threaded = threaded),
                       check_inferred = false, rtol = 1e-5, atol = 1e-5)
        end
    end

    # ========================================================
    @testset "Backward pass: Flux and Zygote gradients" begin
        n, nb = 4, 3
        X = pa_spd(Float64, n, nb)

        for K in (1, 3), zt in (false, true), threaded in (false, true)
            l = pa_randlayer(K; zeroterm = zt, threaded = threaded)
            Y = l(X)

            # reference: custom rule with Ȳ = 2Y  (loss = Σ Y²)
            _, pb = pa_rule(l, X)
            _, ∂X, ∂α, _... = pb(2 .* Y)

            value, grads = Flux.withgradient(m -> sum(abs2, m(X)), l)
            g = grads[1]
            @test value ≈ sum(abs2, Y)
            @test g !== nothing
            @test g.α ≈ ∂α
            @test length(g.α) == length(l.α)

            # gradient with respect to the input through Zygote
            gX = Zygote.gradient(x -> sum(abs2, l(x)), X)[1]
            @test gX ≈ ∂X
        end

        # Float32 gradients keep their type and agree with Float64
        X32 = pa_spd(Float32, 4, 2)
        Ȳ32 = randn(Float32, 4, 4, 2)
        for zt in (false, true)
            l32 = pa_randlayer(3, Float32; zeroterm = zt)
            l64 = PolyAct(Float64.(l32.α), l32.K, l32.zeroterm, l32.oddonly,
                          Float64(l32.curvature), Float64(l32.c_min), false)

            o32 = pa_rule(l32, X32)[2](Ȳ32)
            @test eltype(o32[2]) == Float32
            @test o32[3] isa Vector{Float32}

            o64 = pa_rule(l64, Float64.(X32))[2](Float64.(Ȳ32))
            @test o32[2] ≈ o64[2] rtol = 1e-3 atol = 1e-3
            @test o32[3] ≈ o64[3] rtol = 1e-3 atol = 1e-3
        end
    end

    # ========================================================
    @testset "Learning: gradient descent recovers target coefficients" begin
        n, nb = 4, 12
        X = pa_spd(Float64, n, nb)

        l_target = PolyAct(3)
        l_target.α .+= [0.4, -0.2, 0.3]
        Tg = l_target(X)

        l = PolyAct(3)                                  # default initialization
        loss(m) = sum(abs2, m(X) .- Tg) / sum(abs2, Tg)
        loss0 = loss(l)
        @test loss0 > 1e-6                              # the problem is not trivial

        # gradient descent with step-size backtracking: the loss never increases
        cur = loss0
        lr  = 1.0
        for _ in 1:200
            _, gr = Flux.withgradient(loss, l)
            g = gr[1]
            saved = copy(l.α)
            accepted = false
            for _ in 1:30
                l.α .= saved .- lr .* g.α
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
                l.α .= saved
                break
            end
        end

        @test cur ≤ loss0
        @test cur < 0.9 * loss0
        @test all(isfinite, l.α)
        Yl = l(X)
        for k in 1:nb                                   # still a valid layer: output SPD
            @test minimum(eigvals(Symmetric(Yl[:, :, k]))) > 0
        end
    end

    # ========================================================
    @testset "Integration: PolyAct followed by BiDMap" begin
        n, nb = 4, 3
        X = pa_spd(Float64, n, nb)

        for zt in (false, true), threaded in (false, true)
            layers = (pa_randlayer(3; zeroterm = zt, threaded = threaded),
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

            # PolyAct gradients flow through BiDMap and match the stand-alone rule
            _, pb = pa_rule(layers[1], X)
            _, _, ∂α, _... = pb(2 .* Y)                     # BiDMap is identity, Ȳ = 2Y
            @test grads[1][1].α ≈ ∂α
        end
    end

end