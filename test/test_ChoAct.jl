# ==============================================================
#   Test unit for ChoAct
#   Y = M Mᵀ,  L Lᵀ = X + eI,  M = warp(L)
#
#   Assumes (as in runtests.jl): Test, LinearAlgebra, Random, Flux, Zygote,
#   FluxSPDlayers are loaded; ChainRulesCore is bound (using ChainRulesCore: ChainRulesCore, ...);
#   `test_rrule` is imported; `choact_batch` and `_choact_params` are imported from FluxSPDlayers;
#   `random_spd_batch(T, n, nb)` is defined.
#   Internal helpers are reached as `FluxSPDlayers._name`.
# ==============================================================

# ------------------------------------------------------------
# Helpers (prefixed `ca_` to avoid clashes with other test files)
# ------------------------------------------------------------

# softplus, independent of the package under test
ca_sp(x) = log1p(exp(x))

# symmetrization of a batch: (X + Xᵀ)/2 slice-wise
ca_symb(X) = (X .+ permutedims(X, (2, 1, 3))) ./ 2

# Central finite-difference gradient of a scalar function f at array x
function ca_fd_grad(f, x::AbstractArray{<:Real}; h = 1e-6)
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

# Layer from the four raw scalars (stored in one-element vectors)
ca_layer(a_raw, b_raw, e_raw, μ; e_min = 1e-4, threaded = false, T = Float64) =
    ChoAct(T[a_raw], T[b_raw], T[e_raw], T[μ], T(e_min), threaded)

# Layer with generic random parameters (a, b > 1, moderate e)
ca_randlayer(::Type{T} = Float64; threaded = false, e_min = 1e-4) where {T} =
    ChoAct(T[0.4 * randn()], T[0.4 * randn()], T[-1.0 + 0.3 * randn()],
           T[0.2 * randn()], T(e_min), threaded)

# Copy of a layer with some raw parameters replaced
ca_with(l::ChoAct; a = l.a_raw, b = l.b_raw, e = l.e_raw, μ = l.μ) =
    ChoAct(copy(a), copy(b), copy(e), copy(μ), l.e_min, l.threaded)

# Independent reference forward pass, written differently from the layer
function ca_expected(X::AbstractArray{T,3}, a, b, e, μ) where {T}
    s(x, c) = c * sinh(asinh(x) / c)
    Y = similar(X)
    for k in axes(X, 3)
        L = Matrix(cholesky(Symmetric(X[:, :, k] + e * I, :L)).L)
        M = [i > j ? s(L[i, j], b) :
             i == j ? exp(μ + s(log(L[i, i]) - μ, a)) : zero(T)
             for i in axes(L, 1), j in axes(L, 2)]
        Y[:, :, k] = Matrix(Symmetric(M * M'))
    end
    return Y
end

# Run the custom rrule by hand
ca_rule(l::ChoAct, X) =
    ChainRulesCore.rrule(choact_batch, X, l.a_raw, l.b_raw, l.e_raw, l.μ, l.e_min, l.threaded)

# Loss used for finite differences
ca_loss(l::ChoAct, X, Ȳ) = sum(Ȳ .* l(X))

# Wrapper exposing only the differentiable arguments, with symmetrized input.
# The layer reads only the lower triangle of X, so its gradient is the symmetric
# one; FiniteDifferences would otherwise perturb the entries of X independently.
# Non-differentiable fields (e_min, threaded) are keyword arguments, so that
# FiniteDifferences never rebuilds a struct with perturbed Bool/clamp fields.
choact_fwd_sym(X, a_raw, b_raw, e_raw, μ; e_min, threaded) =
    choact_batch(ca_symb(X), a_raw, b_raw, e_raw, μ, e_min, threaded)

function ChainRulesCore.rrule(::typeof(choact_fwd_sym), X, a_raw, b_raw, e_raw, μ;
                              e_min, threaded)
    Y, pb = ChainRulesCore.rrule(choact_batch, ca_symb(X), a_raw, b_raw, e_raw, μ,
                                 e_min, threaded)                 # the real rule under test
    function choact_fwd_sym_pullback(Ȳ)
        _, X̄, ā, b̄, ē, μ̄, _, _ = pb(Ȳ)
        return ChainRulesCore.NoTangent(), ca_symb(X̄), ā, b̄, ē, μ̄
    end
    return Y, choact_fwd_sym_pullback
end

# ------------------------------------------------------------
# ChoAct tests
# ------------------------------------------------------------

@testset "ChoAct" begin

    Random.seed!(1234)

    # ========================================================
    @testset "Constructors" begin

        # Defaults
        l = ChoAct()
        @test l isa ChoAct{Float64}
        for f in (:a_raw, :b_raw, :e_raw, :μ)
            @test getfield(l, f) isa Vector{Float64}
            @test length(getfield(l, f)) == 1
        end
        @test l.e_min == eps(Float64)
        @test l.e_min isa Float64
        @test !l.threaded
        p = learnable(l)
        @test p.a ≈ 1.05
        @test p.b ≈ 1.05
        @test p.e ≈ sqrt(eps(Float64)) rtol = 1e-6
        @test p.μ == 0

        # Float32
        l32 = ChoAct(type = Float32)
        @test l32 isa ChoAct{Float32}
        @test l32.a_raw isa Vector{Float32}
        @test l32.e_min isa Float32
        @test l32.e_min == eps(Float32)
        @test learnable(l32).e ≈ sqrt(eps(Float32)) rtol = 1e-2

        # Custom values are recovered through the parametrization
        lc = ChoAct(init_a = 2.0, init_b = 1.5, init_μ = 0.4, init_e = 0.1,
                    e_min = 0.01, threaded = true)
        pc = learnable(lc)
        @test pc.a ≈ 2.0
        @test pc.b ≈ 1.5
        @test pc.e ≈ 0.1
        @test pc.μ ≈ 0.4
        @test lc.e_min == 0.01
        @test lc.threaded

        # Real arguments are converted to `type`
        lt = ChoAct(type = Float32, init_e = 2, e_min = 1)
        @test lt.e_min === 1f0

        # Argument validation
        @test_throws ArgumentError ChoAct(init_a = 1)
        @test_throws ArgumentError ChoAct(init_a = 0.5)
        @test_throws ArgumentError ChoAct(init_b = 1)
        @test_throws ArgumentError ChoAct(init_b = 0.9)
        @test_throws ArgumentError ChoAct(e_min = -1e-3)
        @test_throws ArgumentError ChoAct(init_e = 1e-3, e_min = 1e-3)
        @test_throws ArgumentError ChoAct(init_e = 1e-3, e_min = 2e-3)

        # Raw field constructor
        ld = ChoAct([0.1], [0.2], [-1.0], [0.3], 1e-4, false)
        @test ld isa ChoAct{Float64}
        @test learnable(ld).μ == 0.3

        # Distinct layers do not share parameter storage
        la, lb = ChoAct(), ChoAct()
        la.a_raw .= 5.0
        @test lb.a_raw[1] != 5.0
    end

    # ========================================================
    @testset "Metadata: dims, parameters, learnable, show" begin
        l = ca_layer(0.3, -0.2, -1.0, 0.25; e_min = 1e-3)

        @test dims(l) == "agnostic"
        @test parameters(l) == 4

        p = learnable(l)
        @test p isa NamedTuple
        @test keys(p) == (:a, :b, :e, :μ)
        @test p.a ≈ 1 + ca_sp(0.3)
        @test p.b ≈ 1 + ca_sp(-0.2)
        @test p.e ≈ 1e-3 + ca_sp(-1.0)
        @test p.μ == 0.25

        # _choact_params agrees with learnable
        a, b, e = _choact_params(l.a_raw, l.b_raw, l.e_raw, l.e_min)
        @test (a, b, e) == (p.a, p.b, p.e)

        # Constraints hold for extreme raw values
        for r in (-30.0, -5.0, 0.0, 5.0, 30.0)
            q = learnable(ca_layer(r, r, r, 0.0; e_min = 1e-3))
            @test q.a ≥ 1
            @test q.b ≥ 1
            @test q.e ≥ 1e-3
            @test isfinite(q.a) && isfinite(q.b) && isfinite(q.e)
        end

        # show
        s = sprint(show, l)
        @test occursin("ChoAct", s)
        @test occursin("a=", s)
        @test occursin("μ=", s)
    end

    # ========================================================
    @testset "Scalar warp s_c" begin
        xs = [-50.0, -5.0, -1.0, -0.1, 0.0, 0.3, 2.0, 50.0]

        for c in (1.0, 1.3, 2.0, 10.0), x in xs
            s = FluxSPDlayers._sasinh(x, c)
            @test abs(s) ≤ abs(x) * (1 + 1e-12)          # compressive
            @test FluxSPDlayers._sasinh(-x, c) ≈ -s          # odd
            @test s ≈ c * sinh(asinh(x) / c)
        end

        for x in xs
            @test FluxSPDlayers._sasinh(x, 1.0) ≈ x          # identity for c = 1
            @test FluxSPDlayers._sasinh(x, 1e6) ≈ asinh(x) rtol = 1e-6   # limit c → ∞
        end

        # strictly increasing
        for c in (1.0, 2.0, 5.0)
            vals = [FluxSPDlayers._sasinh(x, c) for x in xs]
            @test issorted(vals; lt = <=)
        end

        # derivatives against finite differences
        h = 1e-6
        for c in (1.0, 1.5, 3.0), x in (-3.0, -0.2, 0.5, 4.0)
            dx, dc = FluxSPDlayers._sasinh_grads(x, c)
            fdx = (FluxSPDlayers._sasinh(x + h, c) - FluxSPDlayers._sasinh(x - h, c)) / 2h
            fdc = (FluxSPDlayers._sasinh(x, c + h) - FluxSPDlayers._sasinh(x, c - h)) / 2h
            @test dx ≈ fdx rtol = 1e-6 atol = 1e-8
            @test dc ≈ fdc rtol = 1e-6 atol = 1e-8
        end
    end

    # ========================================================
    @testset "Forward pass" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        for threaded in (false, true)
            l = ca_randlayer(; threaded = threaded)
            p = learnable(l)
            Y = l(X)

            @test size(Y) == size(X)
            @test eltype(Y) == Float64
            @test all(isfinite, Y)

            # agrees with the independent reference implementation
            @test Y ≈ ca_expected(X, p.a, p.b, p.e, p.μ)

            # output symmetric and SPD
            for k in 1:nb
                Yk = Y[:, :, k]
                @test issymmetric(Yk)
                @test minimum(eigvals(Symmetric(Yk))) > 0
            end

            # choact_batch and functor agree
            @test choact_batch(X, l.a_raw, l.b_raw, l.e_raw, l.μ, l.e_min, threaded) == Y
        end

        l = ca_randlayer()

        # Input is not mutated, output does not alias input
        Xc = copy(X)
        Y = l(X)
        @test X == Xc
        Y .= 0
        @test X == Xc

        # a = b = 1 (raw very negative): Y = X + eI
        e = 1e-2
        l1 = ca_layer(-40.0, -40.0, log(expm1(e - 1e-4)), 0.7; e_min = 1e-4)
        @test learnable(l1).a == 1
        @test learnable(l1).b == 1
        @test l1(X) ≈ X .+ reshape(learnable(l1).e .* Matrix(I, n, n), n, n, 1) rtol = 1e-10

        # Fixed point of the diagonal map: pivots equal to e^μ are left unchanged
        μ = 0.3
        lfp = ca_layer(0.5, 0.5, -1.0, μ)
        ef = learnable(lfp).e
        Xfp = repeat((exp(2μ) - ef) .* Matrix(1.0I, n, n), 1, 1, 2)
        @test lfp(Xfp) ≈ repeat(exp(2μ) .* Matrix(1.0I, n, n), 1, 1, 2)

        # Output floor: det(Y) ≥ min(e, e^{2μ})^n, also with small eigenvalues
        Xs = 0.01 .* random_spd_batch(Float64, n, 4)
        for μ in (-3.0, 0.0, 1.0)
            lf = ca_layer(0.5, 0.5, -3.0, μ; e_min = 1e-3)
            ef = learnable(lf).e
            Yf = lf(Xs)
            for k in axes(Yf, 3)
                @test det(Yf[:, :, k]) ≥ min(ef, exp(2μ))^n * (1 - 1e-6)
            end
        end

        # Compressive: no overflow on very large inputs
        Xbig = 1e8 .* X
        Ybig = l(Xbig)
        @test all(isfinite, Ybig)
        @test all(>(0), [Ybig[i, i, k] for i in 1:n, k in 1:nb])

        # Threaded and serial agree, also on a larger batch
        Xlarge = random_spd_batch(Float64, 5, 40)
        ls = ca_randlayer()
        lt = ChoAct(copy(ls.a_raw), copy(ls.b_raw), copy(ls.e_raw), copy(ls.μ), ls.e_min, true)
        @test lt(Xlarge) ≈ ls(Xlarge)

        # Batch independence
        Y = l(X)
        for k in 1:nb
            @test l(X[:, :, k:k])[:, :, 1] ≈ Y[:, :, k]
        end

        # Domain-agnostic: the same layer works for any order
        for m in (1, 3, 7)
            Xm = random_spd_batch(Float64, m, 2)
            Ym = l(Xm)
            p = learnable(l)
            @test size(Ym) == size(Xm)
            @test Ym ≈ ca_expected(Xm, p.a, p.b, p.e, p.μ)
        end

        # The Cholesky factor depends on the variable order: not permutation invariant
        perm = [4, 3, 2, 1]
        lp = ca_layer(1.0, 1.0, -1.0, 0.0)
        Yp  = lp(X)[perm, perm, :]
        Ypp = lp(X[perm, perm, :])
        @test norm(Yp - Ypp) > 1e-3

        # Float32 forward
        X32 = random_spd_batch(Float32, 4, 2)
        l32 = ChoAct(type = Float32)
        Y32 = l32(X32)
        @test eltype(Y32) == Float32
        @test all(isfinite, Y32)
        l32 = ca_randlayer(Float32)
        l64 = ChoAct(Float64.(l32.a_raw), Float64.(l32.b_raw), Float64.(l32.e_raw),
                     Float64.(l32.μ), Float64(l32.e_min), false)
        @test Float64.(l32(X32)) ≈ l64(Float64.(X32)) rtol = 1e-3
    end

    # ========================================================
    @testset "Invalid inputs" begin
        l = ChoAct()

        # not square
        @test_throws DimensionMismatch l(randn(3, 4, 2))

        # not positive definite (even after the shift)
        Xneg = repeat(-Matrix(1.0I, 3, 3), 1, 1, 2)
        @test_throws PosDefException l(Xneg)

        # layer and input must share the floating-point type
        @test_throws MethodError ChoAct(type = Float32)(random_spd_batch(Float64, 3, 2))
        @test_throws MethodError ChoAct()(random_spd_batch(Float32, 3, 2))
    end

    # ========================================================
    @testset "Backward pass: structure and symmetry (rrule by hand)" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)
        Ȳ = randn(n, n, nb)                     # deliberately NOT symmetric
        l = ca_randlayer()

        Y, pb = ca_rule(l, X)
        @test Y ≈ l(X)

        out = pb(Ȳ)
        @test length(out) == 8
        ∂f, ∂X, ∂a, ∂b, ∂e, ∂μ, ∂emin, ∂thr = out

        @test ∂f isa ChainRulesCore.NoTangent
        @test ∂emin isa ChainRulesCore.NoTangent
        @test ∂thr isa ChainRulesCore.NoTangent

        @test size(∂X) == size(X)
        @test eltype(∂X) == Float64
        for k in 1:nb
            @test issymmetric(∂X[:, :, k])
        end
        for g in (∂a, ∂b, ∂e, ∂μ)
            @test g isa Vector{Float64}
            @test length(g) == 1
            @test all(isfinite, g)
        end

        # Only the symmetric part of Ȳ matters (Y is symmetrized)
        out2 = pb((Ȳ .+ permutedims(Ȳ, (2, 1, 3))) ./ 2)
        @test out2[2] ≈ ∂X
        @test out2[3] ≈ ∂a
        @test out2[6] ≈ ∂μ

        # Thunked cotangent accepted
        out3 = pb(ChainRulesCore.@thunk(Ȳ))
        @test out3[2] ≈ ∂X
        @test out3[4] ≈ ∂b

        # Threaded pullback equals serial pullback
        lt = ChoAct(copy(l.a_raw), copy(l.b_raw), copy(l.e_raw), copy(l.μ), l.e_min, true)
        _, pbt = ca_rule(lt, X)
        outt = pbt(Ȳ)
        @test outt[2] ≈ ∂X
        for i in 3:6
            @test outt[i] ≈ out[i]
        end
    end

    # ========================================================
    @testset "Backward pass: finite differences" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)
        Ȳ = randn(n, n, nb)

        for threaded in (false, true), e_min in (1e-4, 1e-2)
            l = ca_randlayer(; threaded = threaded, e_min = e_min)
            _, pb = ca_rule(l, X)
            _, ∂X, ∂a, ∂b, ∂e, ∂μ, _, _ = pb(Ȳ)

            # raw parameters
            fd_a = ca_fd_grad(v -> ca_loss(ca_with(l; a = v), X, Ȳ), l.a_raw)
            fd_b = ca_fd_grad(v -> ca_loss(ca_with(l; b = v), X, Ȳ), l.b_raw)
            fd_e = ca_fd_grad(v -> ca_loss(ca_with(l; e = v), X, Ȳ), l.e_raw)
            fd_μ = ca_fd_grad(v -> ca_loss(ca_with(l; μ = v), X, Ȳ), l.μ)
            @test ∂a ≈ fd_a rtol = 1e-5 atol = 1e-7
            @test ∂b ≈ fd_b rtol = 1e-5 atol = 1e-7
            @test ∂e ≈ fd_e rtol = 1e-5 atol = 1e-7
            @test ∂μ ≈ fd_μ rtol = 1e-5 atol = 1e-7

            # input: finite differences of the layer applied to the symmetrized input
            fd_X = ca_fd_grad(x -> ca_loss(l, ca_symb(x), Ȳ), X)
            @test ∂X ≈ fd_X rtol = 1e-5 atol = 1e-7

            # input: directional derivative along a random symmetric direction
            Δ = ca_symb(randn(n, n, nb))
            h = 1e-6
            dd = (ca_loss(l, X .+ h .* Δ, Ȳ) - ca_loss(l, X .- h .* Δ, Ȳ)) / 2h
            @test sum(∂X .* Δ) ≈ dd rtol = 1e-5 atol = 1e-7
        end

        # extreme-ish parameters (large a, b, strong shift of the centre)
        l = ca_layer(3.0, 3.0, 0.0, -1.0)
        _, pb = ca_rule(l, X)
        _, ∂X, ∂a, ∂b, ∂e, ∂μ, _, _ = pb(Ȳ)
        fd_a = ca_fd_grad(v -> ca_loss(ca_with(l; a = v), X, Ȳ), l.a_raw)
        fd_μ = ca_fd_grad(v -> ca_loss(ca_with(l; μ = v), X, Ȳ), l.μ)
        @test ∂a ≈ fd_a rtol = 1e-5 atol = 1e-7
        @test ∂μ ≈ fd_μ rtol = 1e-5 atol = 1e-7

        # n = 1 and nb = 1 edge cases
        X1 = random_spd_batch(Float64, 1, 2)
        Ȳ1 = randn(1, 1, 2)
        l = ca_randlayer()
        _, pb = ca_rule(l, X1)
        _, ∂X1, ∂a1, _, _, ∂μ1, _, _ = pb(Ȳ1)
        @test ∂a1 ≈ ca_fd_grad(v -> ca_loss(ca_with(l; a = v), X1, Ȳ1), l.a_raw) rtol = 1e-5 atol = 1e-7
        @test ∂μ1 ≈ ca_fd_grad(v -> ca_loss(ca_with(l; μ = v), X1, Ȳ1), l.μ) rtol = 1e-5 atol = 1e-7
        @test ∂X1 ≈ ca_fd_grad(x -> ca_loss(l, ca_symb(x), Ȳ1), X1) rtol = 1e-5 atol = 1e-7
    end

    # ========================================================
    @testset "Backward pass: ChainRulesTestUtils" begin
        n, nb = 3, 2
        X = random_spd_batch(Float64, n, nb)

        for threaded in (false, true)
            a_raw, b_raw = [0.3], [-0.2]
            e_raw, μ     = [-1.0], [0.15]
            test_rrule(choact_fwd_sym, X, a_raw, b_raw, e_raw, μ;
                       fkwargs = (e_min = 1e-4, threaded = threaded),
                       check_inferred = false, rtol = 1e-6, atol = 1e-6)
        end
    end

    # ========================================================
    @testset "Backward pass: Flux and Zygote gradients" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        for threaded in (false, true)
            l = ca_randlayer(; threaded = threaded)
            Y = l(X)

            # reference: custom rule with Ȳ = 2Y  (loss = Σ Y²)
            _, pb = ca_rule(l, X)
            _, ∂X, ∂a, ∂b, ∂e, ∂μ, _, _ = pb(2 .* Y)

            value, grads = Flux.withgradient(m -> sum(abs2, m(X)), l)
            g = grads[1]
            @test value ≈ sum(abs2, Y)
            @test g !== nothing
            @test g.a_raw ≈ ∂a
            @test g.b_raw ≈ ∂b
            @test g.e_raw ≈ ∂e
            @test g.μ ≈ ∂μ
            for f in (:a_raw, :b_raw, :e_raw, :μ)
                @test length(getfield(g, f)) == 1
                @test all(isfinite, getfield(g, f))
            end

            # gradient with respect to the input through Zygote
            gX = Zygote.gradient(x -> sum(abs2, l(x)), X)[1]
            @test gX !== nothing
            @test size(gX) == size(X)
            @test gX ≈ ∂X
        end

        # Float32 gradients keep their type and agree with Float64
        X32 = random_spd_batch(Float32, 4, 2)
        Ȳ32 = randn(Float32, 4, 4, 2)
        l32 = ca_randlayer(Float32)
        l64 = ChoAct(Float64.(l32.a_raw), Float64.(l32.b_raw), Float64.(l32.e_raw),
                     Float64.(l32.μ), Float64(l32.e_min), false)

        _, pb32 = ca_rule(l32, X32)
        out32 = pb32(Ȳ32)
        @test eltype(out32[2]) == Float32
        for i in 3:6
            @test eltype(out32[i]) == Float32
        end

        _, pb64 = ca_rule(l64, Float64.(X32))
        out64 = pb64(Float64.(Ȳ32))
        @test out32[2] ≈ out64[2] rtol = 1e-2 atol = 1e-3
        for i in 3:6
            @test out32[i] ≈ out64[i] rtol = 1e-2 atol = 1e-3
        end
    end

    # ========================================================
    @testset "Learning: gradient descent recovers a target activation" begin
        n, nb = 4, 8
        X = random_spd_batch(Float64, n, nb)

        # target: a layer with clearly different parameters
        l_target = ca_layer(1.5, 1.0, -1.5, 0.5; e_min = 1e-4)
        Tg = l_target(X)

        l = ChoAct()                              # default initialization
        loss(m) = sum(abs2, m(X) .- Tg) / sum(abs2, Tg)
        loss0 = loss(l)
        @test loss0 > 1e-3                        # the problem is not trivial

        # gradient descent with step-size backtracking: the loss never increases
        cur = loss0
        lr  = 1.0
        for _ in 1:150
            _, gr = Flux.withgradient(loss, l)
            g = gr[1]
            saved = (copy(l.a_raw), copy(l.b_raw), copy(l.e_raw), copy(l.μ))
            accepted = false
            for _ in 1:30
                l.a_raw .= saved[1] .- lr .* g.a_raw
                l.b_raw .= saved[2] .- lr .* g.b_raw
                l.e_raw .= saved[3] .- lr .* g.e_raw
                l.μ     .= saved[4] .- lr .* g.μ
                newl = loss(l)
                if isfinite(newl) && newl <= cur
                    cur = newl
                    lr *= 1.5
                    accepted = true
                    break
                end
                lr /= 2
            end
            if !accepted                          # restore and stop
                l.a_raw .= saved[1]; l.b_raw .= saved[2]
                l.e_raw .= saved[3]; l.μ     .= saved[4]
                break
            end
        end

        @test cur ≤ loss0
        @test cur < 0.9 * loss0
        @test all(isfinite, learnable(l) |> values |> collect)
        # still a valid layer: output SPD
        Yl = l(X)
        for k in 1:nb
            @test minimum(eigvals(Symmetric(Yl[:, :, k]))) > 0
        end
    end

end