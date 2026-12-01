# ==============================================================
#   Test unit for NorScal
#   Y = c X,   c = softexp(α) = c_min + (1-c_min) softplus(κα)/softplus(κ)
#
#   Assumes (as in runtests.jl): Test, LinearAlgebra, Random, Flux, Zygote,
#   FluxSPDlayers are loaded; ChainRulesCore is bound; `test_rrule` is imported;
#   `norscal_batch` is imported from FluxSPDlayers; BiDMap is available;
#   `random_spd_batch(T, n, nb)` is defined.
# ==============================================================

# ------------------------------------------------------------
# Helpers (prefixed `ns_` to avoid clashes with other test files)
# ------------------------------------------------------------

# Independent implementations of the parametrization (do not use the package's)
ns_sig(x) = 1 / (1 + exp(-x))
ns_softplus(x) = max(x, zero(x)) + log1p(exp(-abs(x)))            # stable
ns_softexp(α, κ, ϵ) = ϵ + (1 - ϵ) * ns_softplus(κ * α) / ns_softplus(κ)
ns_dsoftexp(α, κ, ϵ) = (1 - ϵ) * κ * ns_sig(κ * α) / ns_softplus(κ)

# symmetric part of a batch
ns_symb(X) = (X .+ permutedims(X, (2, 1, 3))) ./ 2

# Central finite-difference gradient of a scalar function f at array x
function ns_fd_grad(f, x::AbstractArray{<:Real}; h = 1e-6)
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

# Layer from the raw parameter α (stored in a one-element vector)
ns_layer(α; κ = 6, c_min = 1e-4, threaded = false, T = Float64) =
    NorScal(T[α], T(κ), T(c_min), threaded)

# Layer with a generic random raw parameter
ns_randlayer(::Type{T} = Float64; κ = 6, c_min = 1e-4, threaded = false) where {T} =
    ns_layer(0.5 + randn(); κ = κ, c_min = c_min, threaded = threaded, T = T)

# Copy of a layer with another raw parameter
ns_with(l::NorScal; c_raw = l.c_raw) =
    NorScal(copy(c_raw), l.curvature, l.c_min, l.threaded)

# Applied scalar of a layer, from the independent reference
ns_c(l::NorScal) = ns_softexp(l.c_raw[1], l.curvature, l.c_min)

# Orthogonal congruence U A Uᵀ slice-wise
function ns_conj(U, A::AbstractArray{<:Real,3})
    B = similar(A)
    for k in axes(A, 3)
        B[:, :, k] = U * A[:, :, k] * U'
    end
    return B
end

# Run the custom rrule by hand
ns_rule(l::NorScal, X) =
    ChainRulesCore.rrule(norscal_batch, X, l.c_raw, l.curvature, l.c_min, l.threaded)

# Loss used for finite differences
ns_loss(l::NorScal, X, Ȳ) = sum(Ȳ .* l(X))

# Wrapper exposing only the differentiable arguments; `curvature`, `c_min` and
# `threaded` are keywords so that FiniteDifferences never perturbs them.
ns_fwd(X, c_raw; curvature, c_min, threaded) =
    norscal_batch(X, c_raw, curvature, c_min, threaded)

function ChainRulesCore.rrule(::typeof(ns_fwd), X, c_raw; curvature, c_min, threaded)
    Y, pb = ChainRulesCore.rrule(norscal_batch, X, c_raw, curvature, c_min, threaded)  # real rule
    function ns_fwd_pullback(Ȳ)
        _, X̄, c̄, _, _, _ = pb(Ȳ)
        return ChainRulesCore.NoTangent(), X̄, c̄
    end
    return Y, ns_fwd_pullback
end

# ------------------------------------------------------------
# NorScal tests
# ------------------------------------------------------------

@testset "NorScal" begin

    Random.seed!(1234)

    # ========================================================
    @testset "Constructors" begin

        # Defaults
        l = NorScal()
        @test l isa NorScal{Float64}
        @test l isa FluxSPDlayers.DomainAgnosticLayer
        @test l.c_raw isa Vector{Float64}
        @test l.c_raw == [1.0]
        @test l.curvature == 6.0
        @test l.c_min == 1e-4
        @test !l.threaded

        # Float32
        l32 = NorScal(type = Float32)
        @test l32 isa NorScal{Float32}
        @test l32.c_raw isa Vector{Float32}
        @test l32.curvature isa Float32
        @test l32.c_min isa Float32

        # Custom options (converted to `type`)
        lc = NorScal(type = Float32, curvature = 2, c_min = 0.1, threaded = true)
        @test lc.curvature === 2.0f0
        @test lc.c_min === 0.1f0
        @test lc.threaded
        @test lc.c_raw == Float32[1]

        # curvature must be positive
        @test_throws ArgumentError NorScal(curvature = 0)
        @test_throws ArgumentError NorScal(curvature = -1)

        # c_min must be in (0, 1)
        @test_throws ArgumentError NorScal(c_min = 0)
        @test_throws ArgumentError NorScal(c_min = 1)
        @test_throws ArgumentError NorScal(c_min = -0.1)
        @test_throws ArgumentError NorScal(c_min = 1.5)

        # Raw field constructor
        ld = NorScal([0.3], 4.0, 0.01, true)
        @test ld isa NorScal{Float64}
        @test ld.c_raw == [0.3] && ld.curvature == 4.0 && ld.c_min == 0.01 && ld.threaded

        # Distinct layers do not share parameter storage
        la, lb = NorScal(), NorScal()
        la.c_raw .= 5.0
        @test lb.c_raw[1] == 1.0
    end

    # ========================================================
    @testset "Metadata: dims, parameters, learnable, show" begin
        l = ns_layer(0.3; κ = 4, c_min = 0.01)

        @test dims(l) == "agnostic"
        @test parameters(l) == 1

        p = learnable(l)
        @test p isa NamedTuple
        @test keys(p) == (:c,)
        @test length(p.c) == 1
        @test p.c[1] ≈ ns_softexp(0.3, 4.0, 0.01)

        # at initialization the applied scalar is 1, for any curvature and c_min
        for κ in (0.5, 1, 6, 30), ϵ in (1e-6, 1e-4, 0.3, 0.9)
            @test learnable(NorScal(curvature = κ, c_min = ϵ)).c[1] ≈ 1
        end

        @test occursin("NorScal", sprint(show, NorScal()))
        @test occursin("Float32", sprint(show, NorScal(type = Float32)))
    end

    # ========================================================
    @testset "Parametrization softexp (via the applied scalar)" begin
        n = 3
        X = random_spd_batch(Float64, n, 2)

        for κ in (0.5, 6.0, 25.0), ϵ in (1e-4, 0.2)
            αs = range(-4, 4; length = 17)
            cs = Float64[]
            for α in αs
                l = ns_layer(α; κ = κ, c_min = ϵ)
                c = learnable(l).c[1]
                @test c ≈ ns_softexp(α, κ, ϵ)
                @test c ≥ ϵ          # may equal c_min to machine precision when κα ≪ 0
                @test l(X) ≈ c .* X
                push!(cs, c)
            end
            @test issorted(cs)                          # non-decreasing (flat at c_min in floating point)
            @test cs[end] > cs[1]
            # strictly increasing where the parametrization is not saturated
            unsat = [c for (c, α) in zip(cs, αs) if κ * α > -10]
            @test issorted(unsat; lt = <)
            @test ns_softexp(1.0, κ, ϵ) ≈ 1             # fixed point α = 1
        end

        # α → -∞ : c → c_min, never below it
        for α in (-20.0, -100.0, -1000.0)
            c = learnable(ns_layer(α)).c[1]
            @test c ≥ 1e-4
            @test c ≈ 1e-4 rtol = 1e-3
        end

        # κ → ∞ : c → c_min + (1-c_min) max(α, 0)
        ϵ = 1e-3
        for α in (-2.0, 0.0, 0.5, 2.5)
            c = learnable(ns_layer(α; κ = 400, c_min = ϵ)).c[1]
            @test c ≈ ϵ + (1 - ϵ) * max(α, 0) atol = 5e-3
        end

        # large α stays finite (no overflow in softplus)
        @test isfinite(learnable(ns_layer(1e3; κ = 6)).c[1])
        @test isfinite(learnable(ns_layer(-1e3; κ = 6)).c[1])
    end

    # ========================================================
    @testset "Forward pass" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        # Initial layer is the identity map
        for κ in (1.0, 6.0, 20.0), ϵ in (1e-4, 0.5)
            @test NorScal(curvature = κ, c_min = ϵ)(X) ≈ X
        end

        for threaded in (false, true)
            l = ns_randlayer(; threaded = threaded)
            c = ns_c(l)
            Y = l(X)

            @test size(Y) == size(X)
            @test eltype(Y) == Float64
            @test all(isfinite, Y)

            # agrees with the independent reference
            @test Y ≈ c .* X

            # norscal_batch and functor agree
            @test norscal_batch(X, l.c_raw, l.curvature, l.c_min, threaded) == Y

            for k in 1:nb
                Yk, Xk = Y[:, :, k], X[:, :, k]

                # symmetric, SPD
                @test issymmetric(Yk)
                @test minimum(eigvals(Symmetric(Yk))) > 0

                # eigenvalues scaled by c, condition number unchanged
                @test eigvals(Symmetric(Yk)) ≈ c .* eigvals(Symmetric(Xk))
                @test cond(Yk) ≈ cond(Xk)
                @test tr(Yk) ≈ c * tr(Xk)
                @test logdet(Symmetric(Yk)) ≈ logdet(Symmetric(Xk)) + n * log(c)
            end
        end

        # type stability (serial)
        l = ns_randlayer()
        @test (@inferred l(X)) ≈ l(X)

        # Input is not mutated, output does not alias input
        Xc = copy(X)
        Y = l(X)
        @test X == Xc
        Y .= 0
        @test X == Xc
        lt = NorScal(copy(l.c_raw), l.curvature, l.c_min, true)
        Yt = lt(X); Yt .= 0
        @test X == Xc

        # SPD for any α, including extreme values
        for α in (-1000.0, -50.0, -5.0, 0.0, 1.0, 5.0, 50.0)
            Yx = ns_layer(α)(X)
            @test all(isfinite, Yx)
            for k in 1:nb
                @test minimum(eigvals(Symmetric(Yx[:, :, k]))) > 0
            end
        end

        # Linearity in X: homogeneity and additivity
        for c in (1e-3, 0.37, 4.2, 1e3)
            @test l(c .* X) ≈ c .* l(X)
        end
        X2 = random_spd_batch(Float64, n, nb)
        @test l(X .+ X2) ≈ l(X) .+ l(X2)

        # Composition: scalars multiply
        l1, l2 = ns_layer(0.7), ns_layer(2.1)
        @test l2(l1(X)) ≈ (ns_c(l1) * ns_c(l2)) .* X

        # Orthogonal equivariance: f(U X Uᵀ) = U f(X) Uᵀ
        U = Matrix(qr(randn(n, n)).Q)
        @test l(ns_conj(U, X)) ≈ ns_conj(U, l(X))

        # Batch independence
        Y = l(X)
        for k in 1:nb
            @test l(X[:, :, k:k])[:, :, 1] ≈ Y[:, :, k]
        end

        # Threaded and serial agree, also on a larger batch
        Xlarge = random_spd_batch(Float64, 5, 60)
        ls = ns_randlayer()
        lt = NorScal(copy(ls.c_raw), ls.curvature, ls.c_min, true)
        @test lt(Xlarge) ≈ ls(Xlarge)

        # Domain-agnostic: any matrix order
        for m in (1, 3, 7)
            Xm = random_spd_batch(Float64, m, 2)
            @test l(Xm) ≈ ns_c(l) .* Xm
        end

        # Empty batch
        @test size(l(zeros(3, 3, 0))) == (3, 3, 0)
        @test size(NorScal(threaded = true)(zeros(3, 3, 0))) == (3, 3, 0)

        # Views (non-owning arrays) are accepted
        Xbig = random_spd_batch(Float64, 4, 6)
        Xv = @view Xbig[:, :, 2:5]
        for threaded in (false, true)
            lv = NorScal(copy(l.c_raw), l.curvature, l.c_min, threaded)
            @test lv(Xv) ≈ lv(Xbig[:, :, 2:5])
        end

        # Float32 forward
        X32 = random_spd_batch(Float32, 4, 2)
        l32 = ns_randlayer(Float32)
        @test eltype(l32(X32)) == Float32
        @test all(isfinite, l32(X32))
        l64 = NorScal(Float64.(l32.c_raw), Float64(l32.curvature), Float64(l32.c_min), false)
        @test Float64.(l32(X32)) ≈ l64(Float64.(X32)) rtol = 1e-4
        @test eltype(NorScal(type = Float32)(X32)) == Float32
    end

    # ========================================================
    @testset "Invalid inputs" begin
        # layer and input must share the floating-point type
        @test_throws MethodError NorScal(type = Float32)(random_spd_batch(Float64, 3, 2))
        @test_throws MethodError NorScal()(random_spd_batch(Float32, 3, 2))
    end

    # ========================================================
    @testset "Backward pass: formulas (rrule by hand)" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)
        Ȳ = randn(n, n, nb)                       # deliberately NOT symmetric

        for (κ, ϵ) in ((6.0, 1e-4), (1.0, 0.1), (20.0, 0.5)), threaded in (false, true)
            l = ns_randlayer(; κ = κ, c_min = ϵ, threaded = threaded)
            α = l.c_raw[1]
            c = ns_c(l)

            Y, pb = ns_rule(l, X)
            @test Y ≈ l(X)

            out = pb(Ȳ)
            @test length(out) == 6
            @test out[1] isa ChainRulesCore.NoTangent
            @test out[4] isa ChainRulesCore.NoTangent
            @test out[5] isa ChainRulesCore.NoTangent
            @test out[6] isa ChainRulesCore.NoTangent

            # X̄ = c Ȳ (the layer is a scalar multiple of the identity map)
            X̄ = out[2]
            @test size(X̄) == size(X)
            @test eltype(X̄) == Float64
            @test X̄ ≈ c .* Ȳ

            # ᾱ = ⟨Ȳ, X⟩ softexp'(α), summed over the batch
            ᾱ = out[3]
            @test ᾱ isa Vector{Float64}
            @test length(ᾱ) == 1
            @test ᾱ[1] ≈ sum(Ȳ .* X) * ns_dsoftexp(α, κ, ϵ)

            # thunked cotangent accepted
            out3 = pb(ChainRulesCore.@thunk(Ȳ))
            @test out3[2] ≈ X̄
            @test out3[3] ≈ ᾱ
        end

        # At initialization c = 1: X̄ = Ȳ, softexp'(1) = (1-ϵ) κ σ(κ)/softplus(κ)
        l = NorScal()
        _, pb = ns_rule(l, X)
        _, X̄, ᾱ, _, _, _ = pb(Ȳ)
        @test X̄ ≈ Ȳ
        @test ᾱ[1] ≈ sum(Ȳ .* X) * ns_dsoftexp(1.0, 6.0, 1e-4)

        # Only the c̄ part sees X; ᾱ is linear in X and in Ȳ
        l = ns_randlayer()
        o  = ns_rule(l, X)[2](Ȳ)
        X2 = random_spd_batch(Float64, n, nb)
        Ȳ2 = randn(n, n, nb)
        @test ns_rule(l, X .+ X2)[2](Ȳ)[3] ≈ o[3] .+ ns_rule(l, X2)[2](Ȳ)[3]
        @test ns_rule(l, X)[2](2 .* Ȳ .+ 3 .* Ȳ2)[3] ≈ 2 .* o[3] .+ 3 .* ns_rule(l, X)[2](Ȳ2)[3]
        @test ns_rule(l, X)[2](2 .* Ȳ .+ 3 .* Ȳ2)[2] ≈ 2 .* o[2] .+ 3 .* ns_rule(l, X)[2](Ȳ2)[2]

        # Threaded and serial pullbacks agree
        lt = NorScal(copy(l.c_raw), l.curvature, l.c_min, true)
        ot = ns_rule(lt, X)[2](Ȳ)
        @test ot[2] ≈ o[2]
        @test ot[3] ≈ o[3]

        # Homogeneity: Y linear in X ⇒ X̄ independent of X, ᾱ scales with c
        c = 2.5
        oc = ns_rule(l, c .* X)[2](Ȳ)
        @test oc[2] ≈ o[2]
        @test oc[3] ≈ c .* o[3]

        # Orthogonal equivariance of the gradient
        U = Matrix(qr(randn(n, n)).Q)
        oU = ns_rule(l, ns_conj(U, X))[2](ns_conj(U, Ȳ))
        @test oU[2] ≈ ns_conj(U, o[2])
        @test oU[3] ≈ o[3]

        # Vanishing gradient for very negative α (c saturates at c_min) but still finite
        lneg = ns_layer(-200.0)
        oneg = ns_rule(lneg, X)[2](Ȳ)
        @test all(isfinite, oneg[2]) && all(isfinite, oneg[3])
        @test abs(oneg[3][1]) < 1e-6

        # views
        Xbig = random_spd_batch(Float64, 4, 6)
        Xv = @view Xbig[:, :, 2:5]
        Ȳv = randn(4, 4, 4)
        oref = ns_rule(l, Xbig[:, :, 2:5])[2](Ȳv)
        for threaded in (false, true)
            lv = NorScal(copy(l.c_raw), l.curvature, l.c_min, threaded)
            ov = ns_rule(lv, Xv)[2](Ȳv)
            @test ov[2] ≈ oref[2]
            @test ov[3] ≈ oref[3]
        end

        # empty batch
        for threaded in (false, true)
            _, pb0 = ns_rule(ns_randlayer(; threaded = threaded), zeros(3, 3, 0))
            o0 = pb0(zeros(3, 3, 0))
            @test size(o0[2]) == (3, 3, 0)
            @test o0[3] == [0.0]
        end
    end

    # ========================================================
    @testset "Backward pass: finite differences" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)
        Ȳ = randn(n, n, nb)

        for (κ, ϵ) in ((6.0, 1e-4), (1.5, 0.1), (20.0, 0.5)), threaded in (false, true)
            l = ns_randlayer(; κ = κ, c_min = ϵ, threaded = threaded)
            _, pb = ns_rule(l, X)
            _, ∂X, ∂α, _, _, _ = pb(Ȳ)

            # parameter
            fd_α = ns_fd_grad(v -> ns_loss(ns_with(l; c_raw = v), X, Ȳ), l.c_raw)
            @test ∂α ≈ fd_α rtol = 1e-5 atol = 1e-7

            # input: the map is c·X, so raw (non-symmetrized) finite differences apply
            fd_X = ns_fd_grad(x -> ns_loss(l, x, Ȳ), X)
            @test ∂X ≈ fd_X rtol = 1e-5 atol = 1e-7
        end

        # a range of raw values, from the flat to the linear regime of softexp
        for α in (-3.0, -0.5, 0.0, 1.0, 2.0, 5.0)
            l = ns_layer(α)
            _, pb = ns_rule(l, X)
            _, ∂X, ∂α, _, _, _ = pb(Ȳ)
            @test ∂α ≈ ns_fd_grad(v -> ns_loss(ns_with(l; c_raw = v), X, Ȳ), l.c_raw) rtol = 1e-5 atol = 1e-7
            @test ∂X ≈ ns_fd_grad(x -> ns_loss(l, x, Ȳ), X) rtol = 1e-5 atol = 1e-7
        end

        # n = 1 edge case
        X1 = random_spd_batch(Float64, 1, 2)
        Ȳ1 = randn(1, 1, 2)
        l = ns_randlayer()
        _, pb = ns_rule(l, X1)
        _, ∂X1, ∂α1, _, _, _ = pb(Ȳ1)
        @test ∂α1 ≈ ns_fd_grad(v -> ns_loss(ns_with(l; c_raw = v), X1, Ȳ1), l.c_raw) rtol = 1e-5 atol = 1e-7
        @test ∂X1 ≈ ns_fd_grad(x -> ns_loss(l, x, Ȳ1), X1) rtol = 1e-5 atol = 1e-7
    end

    # ========================================================
    @testset "Backward pass: ChainRulesTestUtils" begin
        n, nb = 3, 2
        X = random_spd_batch(Float64, n, nb)

        for (κ, ϵ) in ((6.0, 1e-4), (2.0, 0.2)), threaded in (false, true)
            test_rrule(ns_fwd, X, [0.7];
                       fkwargs = (curvature = κ, c_min = ϵ, threaded = threaded),
                       check_inferred = false, rtol = 1e-6, atol = 1e-6)
        end
    end

    # ========================================================
    @testset "Backward pass: Flux and Zygote gradients" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        for threaded in (false, true)
            l = ns_randlayer(; threaded = threaded)
            Y = l(X)

            # reference: custom rule with Ȳ = 2Y  (loss = Σ Y²)
            _, pb = ns_rule(l, X)
            _, ∂X, ∂α, _, _, _ = pb(2 .* Y)

            value, grads = Flux.withgradient(m -> sum(abs2, m(X)), l)
            g = grads[1]
            @test value ≈ sum(abs2, Y)
            @test g !== nothing
            @test g.c_raw ≈ ∂α
            @test length(g.c_raw) == 1

            # closed form: L = c² ΣX² ⇒ dL/dα = 2 c softexp'(α) ΣX²
            α = l.c_raw[1]
            @test g.c_raw[1] ≈ 2 * ns_c(l) * ns_dsoftexp(α, l.curvature, l.c_min) * sum(abs2, X)

            # gradient with respect to the input through Zygote
            gX = Zygote.gradient(x -> sum(abs2, l(x)), X)[1]
            @test gX ≈ ∂X
            @test gX ≈ 2 * ns_c(l)^2 .* X
        end

        # Float32 gradients keep their type and agree with Float64
        X32 = random_spd_batch(Float32, 4, 2)
        Ȳ32 = randn(Float32, 4, 4, 2)
        l32 = ns_randlayer(Float32)
        l64 = NorScal(Float64.(l32.c_raw), Float64(l32.curvature), Float64(l32.c_min), false)

        o32 = ns_rule(l32, X32)[2](Ȳ32)
        @test eltype(o32[2]) == Float32
        @test o32[3] isa Vector{Float32}

        o64 = ns_rule(l64, Float64.(X32))[2](Float64.(Ȳ32))
        @test o32[2] ≈ o64[2] rtol = 1e-3 atol = 1e-4
        @test o32[3] ≈ o64[3] rtol = 1e-3 atol = 1e-4
    end

    # ========================================================
    @testset "Learning: gradient descent recovers a target scale" begin
        n, nb = 4, 12
        X = random_spd_batch(Float64, n, nb)

        l_target = ns_layer(2.2)
        ct = ns_c(l_target)
        Tg = l_target(X)

        l = NorScal()                                   # identity initialization
        loss(m) = sum(abs2, m(X) .- Tg) / sum(abs2, Tg)
        loss0 = loss(l)
        @test loss0 > 1e-6                              # the problem is not trivial

        # gradient descent with step-size backtracking: the loss never increases
        cur = loss0
        lr  = 1.0
        for _ in 1:150
            _, gr = Flux.withgradient(loss, l)
            g = gr[1]
            saved = copy(l.c_raw)
            accepted = false
            for _ in 1:30
                l.c_raw .= saved .- lr .* g.c_raw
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
                l.c_raw .= saved
                break
            end
        end

        @test cur ≤ loss0
        @test cur < 1e-4 * loss0
        @test all(isfinite, l.c_raw)
        @test abs(ns_c(l) - ct) < 0.05 * ct
        Yl = l(X)
        for k in 1:nb                                   # still a valid layer: output SPD
            @test minimum(eigvals(Symmetric(Yl[:, :, k]))) > 0
        end
    end

    # ========================================================
    @testset "Integration: NorScal followed by BiDMap" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        for threaded in (false, true)
            layers = (ns_randlayer(; threaded = threaded),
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

            # NorScal gradient flows through BiDMap and matches the stand-alone rule
            _, pb = ns_rule(layers[1], X)
            _, _, ∂α, _, _, _ = pb(2 .* Y)                  # BiDMap is identity, Ȳ = 2Y
            @test grads[1][1].c_raw ≈ ∂α
        end
    end

end