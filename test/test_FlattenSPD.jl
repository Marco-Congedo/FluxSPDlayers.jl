# ==============================================================
#   Test unit for FlattenSPD
#   y = vech_w((X + Xᵀ)/2),   w = offdiag_w
#
#   Assumes (as in runtests.jl): Test, LinearAlgebra, Random, Flux, Zygote,
#   FluxSPDlayers are loaded; ChainRulesCore is bound; `test_rrule` is imported;
#   NorScal is available; `random_spd_batch(T, n, nb)` is defined.
# ==============================================================

import FluxSPDlayers: flattenspd_forward

# ------------------------------------------------------------
# Helpers (prefixed `fs_` to avoid clashes with other test files)
# ------------------------------------------------------------

# Independent reference for one matrix (does not use the package's kernels)
fs_vech(X, w) = [i == j ? X[i, i] : w * (X[i, j] + X[j, i]) / 2
                 for j in axes(X, 1) for i in j:size(X, 1)]

# Reference for a batch
function fs_ref(X, w)
    n, nb = size(X, 1), size(X, 3)
    Y = zeros(eltype(X), n * (n + 1) ÷ 2, nb)
    for b in 1:nb
        Y[:, b] = fs_vech(X[:, :, b], w)
    end
    return Y
end

# Central finite-difference gradient of a scalar function f at array x
function fs_fd_grad(f, x::AbstractArray{<:Real}; h = 1e-6)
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

# Run the custom rrule by hand
fs_rule(l::FlattenSPD, X) = ChainRulesCore.rrule(flattenspd_forward, l, X)

# Wrapper exposing only the differentiable argument; `w` and `threaded` are
# keywords so that FiniteDifferences never perturbs them.
fs_fwd(X; w, threaded) = flattenspd_forward(FlattenSPD(w, threaded), X)

function ChainRulesCore.rrule(::typeof(fs_fwd), X; w, threaded)
    Y, pb = fs_rule(FlattenSPD(w, threaded), X)                       # real rule
    fs_fwd_pullback(Ȳ) = (ChainRulesCore.NoTangent(), pb(Ȳ)[3])
    return Y, fs_fwd_pullback
end

const FS_WEIGHTS = (0.0, 1.0, sqrt(2), -3.0)

# ------------------------------------------------------------
# FlattenSPD tests
# ------------------------------------------------------------

@testset "FlattenSPD" begin

    Random.seed!(1234)

    # ========================================================
    @testset "Constructors and metadata" begin
        l = FlattenSPD()
        @test l isa FlattenSPD{Float64}
        @test l isa FluxSPDlayers.DomainInvariantLayer
        @test l.offdiag_w == sqrt(2)
        @test !l.threaded

        @test FlattenSPD(type = Float32).offdiag_w === sqrt(2.0f0)
        lc = FlattenSPD(type = Float32, offdiag_w = 2, threaded = true)
        @test lc.offdiag_w === 2.0f0
        @test lc.threaded

        @test dims(l) == "agnostic"
        @test parameters(l) == 0
        @test learnable(l) === nothing
        @test isempty(Flux.trainables(l))
        @test occursin("FlattenSPD", sprint(show, l))
    end

    # ========================================================
    @testset "Forward pass" begin
        # ordering and weighting, on an example written by hand
        S = reshape([1.0 2 3; 2 4 5; 3 5 6], 3, 3, 1)
        @test FlattenSPD(offdiag_w = 10)(S) == reshape([1.0, 20, 30, 4, 50, 6], 6, 1)

        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)
        Z = randn(n, n, nb)                                  # not symmetric

        for w in FS_WEIGHTS, threaded in (false, true)
            l = FlattenSPD(offdiag_w = w, threaded = threaded)
            Y = l(X)
            @test size(Y) == (n * (n + 1) ÷ 2, nb)
            @test Y ≈ fs_ref(X, w)
            @test flattenspd_forward(l, X) == Y
            # only the symmetric part counts
            @test l(Z) ≈ fs_ref(Z, w)
            @test l(Z) ≈ l(permutedims(Z, (2, 1, 3)))
            # linearity
            @test l(2 .* X .- 3 .* Z) ≈ 2 .* Y .- 3 .* l(Z)
        end

        # isometry with the default weight, plain half-vectorization with w = 1
        A, B = X[:, :, 1], X[:, :, 2]
        Y = FlattenSPD()(X)
        @test dot(Y[:, 1], Y[:, 2]) ≈ tr(A * B)
        @test norm(Y[:, 1]) ≈ norm(A)
        @test FlattenSPD(offdiag_w = 1)(X)[:, 1] ≈ [A[i, j] for j in 1:n for i in j:n]

        # type stability, input not mutated
        Xc = copy(X)
        @test (@inferred FlattenSPD()(X)) == Y
        @test X == Xc

        # any order, views, empty batch, Float32
        for m in (1, 2, 7)
            Xm = random_spd_batch(Float64, m, 2)
            @test FlattenSPD()(Xm) ≈ fs_ref(Xm, sqrt(2))
        end
        @test FlattenSPD()(@view X[:, :, 2:3]) ≈ Y[:, 2:3]
        for threaded in (false, true)
            @test size(FlattenSPD(threaded = threaded)(zeros(3, 3, 0))) == (6, 0)
        end
        Y32 = FlattenSPD(type = Float32)(Float32.(X))
        @test eltype(Y32) == Float32
        @test Y32 ≈ Float32.(Y)

        # threaded and serial agree on a larger batch
        Xl = random_spd_batch(Float64, 5, 60)
        @test FlattenSPD(threaded = true)(Xl) == FlattenSPD()(Xl)
    end

    # ========================================================
    @testset "Invalid inputs" begin
        @test_throws DimensionMismatch FlattenSPD()(zeros(3, 4, 2))
        @test_throws MethodError FlattenSPD()(zeros(3, 3))           # not a batch
        @test_throws MethodError FlattenSPD()(zeros(Int, 3, 3, 2))   # not floating point
    end

    # ========================================================
    @testset "Backward pass: formulas (rrule by hand)" begin
        n, nb = 4, 3
        m = n * (n + 1) ÷ 2
        X = random_spd_batch(Float64, n, nb)
        Ȳ = randn(m, nb)
        dX = randn(n, n, nb)                                 # not symmetric

        for w in FS_WEIGHTS, threaded in (false, true)
            l = FlattenSPD(offdiag_w = w, threaded = threaded)
            Y, pb = fs_rule(l, X)
            @test Y == l(X)

            out = pb(Ȳ)
            @test length(out) == 3
            @test out[1] isa ChainRulesCore.NoTangent
            @test out[2] isa ChainRulesCore.NoTangent
            X̄ = out[3]
            @test size(X̄) == size(X)

            # element-wise formula: ȳ on the diagonal, (w/2) ȳ on both sides of it
            for b in 1:nb
                k = 0
                E = zeros(n, n)
                for j in 1:n, i in j:n
                    k += 1
                    E[i, j] = E[j, i] = i == j ? Ȳ[k, b] : w / 2 * Ȳ[k, b]
                end
                @test X̄[:, :, b] ≈ E
                @test issymmetric(X̄[:, :, b])
            end

            # adjoint identity ⟨l(dX), Ȳ⟩ = ⟨dX, X̄⟩
            @test dot(l(dX), Ȳ) ≈ dot(dX, X̄) atol = 1e-10

            # the pullback of a linear map does not depend on X
            @test fs_rule(l, 2 .* X)[2](Ȳ)[3] == X̄

            # thunked and zero cotangents
            @test pb(ChainRulesCore.@thunk(Ȳ))[3] == X̄
            @test pb(ChainRulesCore.ZeroTangent())[3] isa ChainRulesCore.ZeroTangent
        end

        # isometry: with w = √2 the adjoint is the inverse
        l = FlattenSPD()
        Y, pb = fs_rule(l, X)
        @test pb(Y)[3] ≈ X

        # empty batch and Float32
        _, pb0 = fs_rule(l, zeros(3, 3, 0))
        @test size(pb0(zeros(6, 0))[3]) == (3, 3, 0)
        Y32, pb32 = fs_rule(FlattenSPD(type = Float32), Float32.(X))
        @test eltype(pb32(Y32)[3]) == Float32
    end

    # ========================================================
    @testset "Backward pass: finite differences and ChainRulesTestUtils" begin
        n, nb = 3, 2
        X = random_spd_batch(Float64, n, nb)
        Ȳ = randn(n * (n + 1) ÷ 2, nb)

        for w in FS_WEIGHTS, threaded in (false, true)
            l = FlattenSPD(offdiag_w = w, threaded = threaded)
            X̄ = fs_rule(l, X)[2](Ȳ)[3]
            @test X̄ ≈ fs_fd_grad(x -> sum(Ȳ .* l(x)), X) rtol = 1e-5 atol = 1e-7

            test_rrule(fs_fwd, X;
                       fkwargs = (w = w, threaded = threaded),
                       check_inferred = false, rtol = 1e-6, atol = 1e-6)
        end
    end

    # ========================================================
    @testset "Backward pass: Flux and Zygote gradients" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        for w in FS_WEIGHTS, threaded in (false, true)
            l = FlattenSPD(offdiag_w = w, threaded = threaded)

            # loss = Σ y²: gradient 2X on the diagonal, w²X off the diagonal
            E = w^2 .* X
            for i in 1:n
                E[i, i, :] .= 2 .* X[i, i, :]
            end
            @test Zygote.gradient(x -> sum(abs2, l(x)), X)[1] ≈ E

            # no parameters: no gradient with respect to the layer
            _, grads = Flux.withgradient(m -> sum(abs2, m(X)), l)
            @test grads[1] === nothing
        end
    end

    # ========================================================
    @testset "Integration: NorScal → FlattenSPD → Dense" begin
        n, nb = 4, 3
        m = n * (n + 1) ÷ 2
        X = random_spd_batch(Float64, n, nb)
        W, bias = randn(2, m), randn(2)

        for threaded in (false, true)
            ns = NorScal([0.7], 6.0, 1e-4, threaded)
            model = Chain(ns, FlattenSPD(threaded = threaded), Dense(copy(W), copy(bias)))
            loss(f) = sum(abs2, f(X))

            _, grads = Flux.withgradient(loss, model)
            g = grads[1].layers

            # upstream parameter: the gradient flows through FlattenSPD
            fd_α = fs_fd_grad(ns.c_raw) do α
                loss(Chain(NorScal(α, 6.0, 1e-4, threaded), model[2], model[3]))
            end
            @test g[1].c_raw ≈ fd_α rtol = 1e-5

            # downstream parameters
            fd_W = fs_fd_grad(V -> loss(Chain(ns, model[2], Dense(V, copy(bias)))), W)
            @test g[3].weight ≈ fd_W rtol = 1e-5
        end
    end

end