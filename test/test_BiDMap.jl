# ==============================================================
#   Test unit for BiDMap  (Y = D X D, D = diag(clamp(exp(d_raw), lo, hi)))
#
#   Assumes the same environment as before: Test, LinearAlgebra,
#   Random, Flux, ChainRulesCore, ChainRulesTestUtils are loaded, and
#   `random_spd_batch(T, n, nb)` is defined in the test helpers.
# ==============================================================

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

# Reference forward: Y_b = Diagonal(v) * X_b * Diagonal(v)
function expected_bidmap(X, v)
    Y = similar(X)
    for b in axes(X, 3)
        Y[:, :, b] = Diagonal(v) * X[:, :, b] * Diagonal(v)
    end
    return Y
end

# Central finite-difference gradient of a scalar function f at array x
function fd_grad(f, x::AbstractArray{<:Real}; h = 1e-6)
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

# Same layer with a different d_raw (all other fields kept)
withdraw(l::BiDMap, dr) = BiDMap(dr, l.clampdown, l.clampup, l.threaded)

# Run the custom rrule by hand: returns (Y, pullback)
rule(l, X) = ChainRulesCore.rrule(bidmap_forward, l, X)

# Wrapper exposing only the differentiable arguments (d_raw, X) so that
# FiniteDifferences never has to rebuild a BiDMap with perturbed Bool/clamp fields.
bidmap_fwd_raw(d_raw, X; clampdown = 1e-4, clampup = nothing, threaded = false) =
    bidmap_forward(BiDMap(d_raw, clampdown, clampup, threaded), X)

function ChainRulesCore.rrule(::typeof(bidmap_fwd_raw), d_raw, X;
                              clampdown = 1e-4, clampup = nothing, threaded = false)
    l = BiDMap(d_raw, clampdown, clampup, threaded)
    Y, pb = ChainRulesCore.rrule(bidmap_forward, l, X)       # the real rule under test
    function bidmap_fwd_raw_pullback(Ȳ)
        _, ∂l, ∂X = pb(Ȳ)
        return ChainRulesCore.NoTangent(), ∂l.d_raw, ∂X
    end
    return Y, bidmap_fwd_raw_pullback
end

# ------------------------------------------------------------
# BiDMap tests
# ------------------------------------------------------------

@testset "BiDMap" begin

    Random.seed!(1234)

    # ========================================================
    @testset "Constructors" begin
        p = 4

        # Default: identity scaling
        l = BiDMap(p)
        @test l isa BiDMap
        @test l isa BiDMap{Float64}
        @test l.d_raw isa Vector{Float64}
        @test length(l.d_raw) == p
        @test all(iszero, l.d_raw)
        @test l.clampdown == 1e-4
        @test l.clampdown isa Float64
        @test l.clampup === nothing
        @test !l.threaded

        # Float32
        l32 = BiDMap(p; type = Float32)
        @test l32 isa BiDMap{Float32}
        @test l32.d_raw isa Vector{Float32}
        @test l32.clampdown isa Float32
        @test l32.clampup === nothing

        # Real arguments are converted to `type`
        lc = BiDMap(p; type = Float32, clampdown = 1, clampup = 2)
        @test lc.clampdown === 1f0
        @test lc.clampup === 2f0
        @test lc.clampup isa Float32

        # Lower / upper clamp stored
        @test BiDMap(p; clampdown = 0.05).clampdown == 0.05
        @test BiDMap(p; clampup = 3.0).clampup == 3.0

        # Both clamps + threaded
        lboth = BiDMap(p; type = Float32, clampdown = 0.1, clampup = 2.0, threaded = true)
        @test lboth.clampdown == 0.1f0
        @test lboth.clampup == 2.0f0
        @test lboth.threaded

        # Raw field constructor
        ld = BiDMap(zeros(Float64, p), 1e-4, nothing, false)
        @test ld isa BiDMap{Float64}
        @test learnable(ld).d ≈ ones(p)

        # Distinct layers do not share parameter storage
        la, lb = BiDMap(p), BiDMap(p)
        la.d_raw .= 1.0
        @test all(iszero, lb.d_raw)

        # p = 1 edge case
        @test length(BiDMap(1).d_raw) == 1
    end

    # ========================================================
    @testset "Metadata: dims, parameters, learnable, show" begin
        p = 6
        l = BiDMap(p)
        @test dims(l) == (p, p)
        @test parameters(l) == p
        @test parameters(BiDMap(1)) == 1

        # learnable: named tuple with field d
        lr = learnable(l)
        @test lr isa NamedTuple
        @test keys(lr) == (:d,)
        @test lr.d ≈ ones(p)

        # exp parametrization, no clamp active
        l.d_raw .= [-0.5, -0.1, 0.0, 0.1, 0.5, 1.0]
        @test learnable(l).d ≈ exp.(l.d_raw)
        @test all(>(0), learnable(l).d)

        # learnable returns a fresh array (no aliasing with d_raw)
        v = learnable(l).d
        v .= 99.0
        @test learnable(l).d ≈ exp.(l.d_raw)

        # lower clamp
        ld = BiDMap(3; clampdown = 0.2)
        ld.d_raw .= [-10.0, log(0.5), 0.0]
        @test learnable(ld).d ≈ [0.2, 0.5, 1.0]

        # upper clamp
        lu = BiDMap(3; clampup = 2.0)
        lu.d_raw .= [10.0, log(0.5), 0.0]
        @test learnable(lu).d ≈ [2.0, 0.5, 1.0]

        # both clamps
        lb = BiDMap(4; clampdown = 0.2, clampup = 2.0)
        lb.d_raw .= [-10.0, log(0.5), log(1.5), 10.0]
        @test learnable(lb).d ≈ [0.2, 0.5, 1.5, 2.0]

        # Float32 stays Float32
        l32 = BiDMap(3; type = Float32, clampup = 2)
        l32.d_raw .= 5f0
        @test eltype(learnable(l32).d) == Float32
        @test all(learnable(l32).d .== 2f0)

        # show
        s = sprint(show, BiDMap(p))
        @test occursin("BiDMap", s)
        @test occursin(string(p), s)
    end

    # ========================================================
    @testset "Forward pass" begin
        n, nb = 5, 3
        X = random_spd_batch(Float64, n, nb)

        # Identity initialization, both execution modes
        for threaded in (false, true)
            l = BiDMap(n; threaded = threaded)
            Y = l(X)
            @test size(Y) == size(X)
            @test eltype(Y) == Float64
            @test Y ≈ X
        end

        # Type stability (non-threaded)
        @test (@inferred BiDMap(n)(X)) ≈ X

        # Non-trivial scaling, both execution modes
        for threaded in (false, true)
            l = BiDMap(n; threaded = threaded)
            l.d_raw .= 0.3 .* randn(n)
            v = learnable(l).d
            Y = l(X)

            @test Y ≈ expected_bidmap(X, v)
            @test all(isfinite, Y)

            # entry-wise formula Y_ij = d_i X_ij d_j
            for b in 1:nb, j in 1:n, i in 1:n
                @test Y[i, j, b] ≈ v[i] * X[i, j, b] * v[j]
            end

            # bidmap_forward and functor agree
            @test bidmap_forward(l, X) == Y

            # congruence by positive diagonal preserves symmetry and SPD
            for b in 1:nb
                Yb = Y[:, :, b]
                @test isapprox(Yb, Yb'; atol = 1e-12)
                @test minimum(eigvals(Symmetric(Yb))) > 0
            end
        end

        # Input is not mutated
        l = BiDMap(n); l.d_raw .= 0.3 .* randn(n)
        Xc = copy(X)
        _ = l(X)
        @test X == Xc

        # Output does not alias the input
        Y = l(X)
        Y .= 0
        @test X == Xc

        # Threaded and serial give identical results
        l.d_raw .= 0.4 .* randn(n)
        lt = BiDMap(copy(l.d_raw), l.clampdown, l.clampup, true)
        @test lt(X) ≈ l(X)

        # Batch independence: each slice equals the single-matrix result
        Y = l(X)
        for b in 1:nb
            @test l(X[:, :, b:b])[:, :, 1] ≈ Y[:, :, b]
        end

        # Single-matrix batch and p = 1
        @test size(l(X[:, :, 1:1])) == (n, n, 1)
        l1 = BiDMap(1); l1.d_raw .= 0.7
        X1 = random_spd_batch(Float64, 1, 2)
        @test l1(X1) ≈ X1 .* exp(0.7)^2

        # Uniform scale c: Y = c² X
        c = 2.0
        lc = BiDMap(n); lc.d_raw .= log(c)
        @test lc(X) ≈ c^2 .* X

        # Composition: two layers = one layer with summed raw parameters
        la = BiDMap(n); la.d_raw .= 0.2 .* randn(n)
        lb = BiDMap(n); lb.d_raw .= 0.2 .* randn(n)
        lab = BiDMap(n); lab.d_raw .= la.d_raw .+ lb.d_raw
        @test lb(la(X)) ≈ lab(X)

        # Permutation equivariance
        perm = randperm(n)
        lp = BiDMap(n); lp.d_raw .= 0.3 .* randn(n)
        lperm = BiDMap(n); lperm.d_raw .= lp.d_raw[perm]
        @test lp(X)[perm, perm, :] ≈ lperm(X[perm, perm, :])

        # Non-symmetric input is handled entry-wise (layer does not symmetrize)
        Xns = randn(n, n, nb)
        @test lp(Xns) ≈ expected_bidmap(Xns, learnable(lp).d)

        # Clamps act in the forward pass
        lcl = BiDMap(3; clampdown = 0.2, clampup = 2.0)
        lcl.d_raw .= [-10.0, 0.0, 10.0]          # v = [0.2, 1, 2]
        X3 = random_spd_batch(Float64, 3, 2)
        @test lcl(X3) ≈ expected_bidmap(X3, [0.2, 1.0, 2.0])

        # Float32 forward
        X32 = random_spd_batch(Float32, 4, 2)
        l32 = BiDMap(4; type = Float32)
        @test eltype(l32(X32)) == Float32
        @test l32(X32) ≈ X32
        l32.d_raw .= 0.3f0 .* randn(Float32, 4)
        @test l32(X32) ≈ expected_bidmap(X32, learnable(l32).d)

        # Mixed precision forward (Float32 layer, Float64 data) still works
        lm = BiDMap(4; type = Float32); lm.d_raw .= 0.2f0
        X64 = random_spd_batch(Float64, 4, 2)
        @test lm(X64) ≈ expected_bidmap(X64, Float64.(learnable(lm).d)) rtol = 1e-5

        # Larger batch, so threading actually splits work
        Xbig = random_spd_batch(Float64, 6, 64)
        lbig  = BiDMap(6); lbig.d_raw .= 0.3 .* randn(6)
        lbigt = BiDMap(copy(lbig.d_raw), lbig.clampdown, lbig.clampup, true)
        @test lbigt(Xbig) ≈ lbig(Xbig)
    end

    # ========================================================
    @testset "Backward pass: analytic formulas (rrule by hand)" begin
        n, nb = 4, 3
        X  = random_spd_batch(Float64, n, nb)
        Ȳ  = randn(n, n, nb)                  # deliberately NOT symmetric
        l  = BiDMap(n); l.d_raw .= 0.3 .* randn(n)
        v  = learnable(l).d

        Y, pb = rule(l, X)
        @test Y ≈ l(X)

        ∂f, ∂l, ∂X = pb(Ȳ)
        @test ∂f isa ChainRulesCore.NoTangent
        @test ∂X ≈ expected_bidmap(Ȳ, v)      # X̄ = D Ȳ D
        @test size(∂X) == size(X)
        @test size(∂l.d_raw) == (n,)

        # non-differentiable fields
        @test ∂l.clampdown isa ChainRulesCore.NoTangent
        @test ∂l.clampup   isa ChainRulesCore.NoTangent
        @test ∂l.threaded  isa ChainRulesCore.NoTangent

        # v̄_k = Σ_b Σ_j (Ȳ_kj X_kj + Ȳ_jk X_jk) v_j ;  d̄_k = v̄_k e^{d_k}
        v̄ = zeros(n)
        for b in 1:nb, k in 1:n, j in 1:n
            v̄[k] += (Ȳ[k, j, b] * X[k, j, b] + Ȳ[j, k, b] * X[j, k, b]) * v[j]
        end
        @test ∂l.d_raw ≈ v̄ .* exp.(l.d_raw)

        # Thunked cotangent accepted
        _, ∂l2, ∂X2 = pb(ChainRulesCore.@thunk(Ȳ))
        @test ∂l2.d_raw ≈ ∂l.d_raw
        @test ∂X2 ≈ ∂X

        # Threaded pullback equals serial pullback
        lt = BiDMap(copy(l.d_raw), l.clampdown, l.clampup, true)
        _, pbt = rule(lt, X)
        _, ∂lt, ∂Xt = pbt(Ȳ)
        @test ∂lt.d_raw ≈ ∂l.d_raw
        @test ∂Xt ≈ ∂X
    end

    # ========================================================
    @testset "Backward pass: finite differences" begin
        n, nb = 4, 3
        X  = random_spd_batch(Float64, n, nb)
        Ȳ  = randn(n, n, nb)

        for (clampdown, clampup) in ((1e-4, nothing), (0.05, 5.0)),
            threaded in (false, true)

            l = BiDMap(n; clampdown = clampdown, clampup = clampup, threaded = threaded)
            l.d_raw .= 0.3 .* randn(n)

            _, pb = rule(l, X)
            _, ∂l, ∂X = pb(Ȳ)

            # wrt d_raw
            fd_d = fd_grad(dr -> sum(Ȳ .* bidmap_forward(withdraw(l, dr), X)), l.d_raw)
            @test ∂l.d_raw ≈ fd_d rtol = 1e-5 atol = 1e-8

            # wrt X (general, non-symmetric perturbations)
            fd_X = fd_grad(x -> sum(Ȳ .* bidmap_forward(l, x)), X)
            @test ∂X ≈ fd_X rtol = 1e-5 atol = 1e-8
        end

        # Non-symmetric X as input as well
        l = BiDMap(n); l.d_raw .= 0.3 .* randn(n)
        Xns = randn(n, n, nb)
        _, pb = rule(l, Xns)
        _, ∂l, ∂X = pb(Ȳ)
        fd_d = fd_grad(dr -> sum(Ȳ .* bidmap_forward(withdraw(l, dr), Xns)), l.d_raw)
        @test ∂l.d_raw ≈ fd_d rtol = 1e-5 atol = 1e-8
    end

    # ========================================================
    @testset "Backward pass: ChainRulesTestUtils" begin
        n, nb = 4, 2
        X = random_spd_batch(Float64, n, nb)

        for threaded in (false, true)
            # unclamped
            d = 0.15 .* randn(n)
            test_rrule(bidmap_fwd_raw, d, X;
                       fkwargs = (clampdown = 1e-4, clampup = nothing, threaded = threaded),
                       check_inferred = false)

            # clamps present, one entry pushed beyond each bound (zero-gradient entries)
            d = [-10.0, 0.1, -0.1, 10.0]
            test_rrule(bidmap_fwd_raw, d, X;
                       fkwargs = (clampdown = 0.2, clampup = 2.0, threaded = threaded),
                       check_inferred = false)
        end
    end

    # ========================================================
    @testset "Backward pass: Flux gradients" begin
        n, nb = 5, 3
        X = random_spd_batch(Float64, n, nb)

        for threaded in (false, true)
            l = BiDMap(n; threaded = threaded)
            l.d_raw .= 0.1 .* randn(n)

            loss(m) = sum(abs2, m(X))
            value, grads = Flux.withgradient(loss, l)

            @test value ≈ sum(abs2, l(X))
            @test grads[1] !== nothing
            @test hasproperty(grads[1], :d_raw)
            @test size(grads[1].d_raw) == (n,)
            @test all(isfinite, grads[1].d_raw)

            # Closed form for L = Σ Y²:  ∂L/∂d_raw_k = 2Σ_b Σ_j (Y_kj² + Y_jk²)
            Y = l(X)
            g = [2 * sum(abs2, Y[k, :, :]) + 2 * sum(abs2, Y[:, k, :]) for k in 1:n]
            @test grads[1].d_raw ≈ g

            # Input gradient: X̄ = D (2Y) D
            _, ig = Flux.withgradient(x -> sum(abs2, l(x)), X)
            @test ig[1] !== nothing
            @test size(ig[1]) == size(X)
            @test ig[1] ≈ expected_bidmap(2 .* Y, learnable(l).d)
        end

        # Float32 gradients keep their type and agree with Float64
        X32 = random_spd_batch(Float32, 4, 2)
        l32 = BiDMap(4; type = Float32); l32.d_raw .= 0.1f0 .* randn(Float32, 4)
        _, g32 = Flux.withgradient(m -> sum(abs2, m(X32)), l32)
        @test eltype(g32[1].d_raw) == Float32
        @test all(isfinite, g32[1].d_raw)

        l64 = BiDMap(Float64.(l32.d_raw), 1e-4, nothing, false)
        _, g64 = Flux.withgradient(m -> sum(abs2, m(Float64.(X32))), l64)
        @test g32[1].d_raw ≈ g64[1].d_raw rtol = 1e-3
    end

    # ========================================================
    @testset "Backward pass: clamp handling" begin
        n, nb = 4, 2
        X = random_spd_batch(Float64, n, nb)
        Ȳ = randn(n, n, nb)

        # Lower clamp fully active -> zero parameter gradient
        cdown = 0.1
        l = BiDMap(n; clampdown = cdown)
        l.d_raw .= log(cdown / 10)
        @test all(learnable(l).d .== cdown)
        _, grads = Flux.withgradient(m -> sum(abs2, m(X)), l)
        @test grads[1] !== nothing
        @test all(iszero, grads[1].d_raw)

        # Upper clamp fully active -> zero parameter gradient
        cup = 2.0
        lu = BiDMap(n; clampup = cup)
        lu.d_raw .= log(cup * 10)
        @test all(learnable(lu).d .== cup)
        _, gu = Flux.withgradient(m -> sum(abs2, m(X)), lu)
        @test all(iszero, gu[1].d_raw)

        # Partially clamped: zero gradient exactly where clamped, nonzero elsewhere
        lm = BiDMap(n; clampdown = 0.2, clampup = 2.0)
        lm.d_raw .= [-10.0, 0.1, -0.1, 10.0]    # clamped, free, free, clamped
        for threaded in (false, true)
            lt = BiDMap(copy(lm.d_raw), lm.clampdown, lm.clampup, threaded)
            _, pb = rule(lt, X)
            _, ∂l, ∂X = pb(Ȳ)
            @test ∂l.d_raw[1] == 0
            @test ∂l.d_raw[4] == 0
            @test ∂l.d_raw[2] != 0
            @test ∂l.d_raw[3] != 0

            # and it matches finite differences
            fd_d = fd_grad(dr -> sum(Ȳ .* bidmap_forward(withdraw(lt, dr), X)), lt.d_raw)
            @test ∂l.d_raw ≈ fd_d rtol = 1e-5 atol = 1e-8

            # input gradient uses the clamped D
            @test ∂X ≈ expected_bidmap(Ȳ, learnable(lt).d)
        end
    end

    # ========================================================
    @testset "Mixed precision gradients" begin
        n, nb = 3, 2
        X64 = random_spd_batch(Float64, n, nb)
        X32 = Float32.(X64)
        Ȳ64 = randn(n, n, nb)

        for threaded in (false, true)
            # --- Float32 layer, Float64 data -------------------------------
            l32 = BiDMap(n; type = Float32, threaded = threaded)
            l32.d_raw .= 0.1f0 .* randn(Float32, n)
            l64 = BiDMap(Float64.(l32.d_raw), 1e-4, nothing, threaded)

            _, g32 = Flux.withgradient(m -> sum(abs2, m(X64)), l32)
            _, g64 = Flux.withgradient(m -> sum(abs2, m(X64)), l64)
            @test eltype(g32[1].d_raw) == Float32       # gradient has the type of d_raw
            @test g32[1].d_raw ≈ g64[1].d_raw rtol = 1e-5

            _, pb = rule(l32, X64)
            _, ∂l, ∂X = pb(Ȳ64)
            @test eltype(∂l.d_raw) == Float32
            @test eltype(∂X) == Float64                 # gradient has the type of X
            @test eltype(l32(X64)) == Float64           # output has the promoted type

            # --- Float64 layer, Float32 data -------------------------------
            l64b = BiDMap(n; threaded = threaded)
            l64b.d_raw .= 0.1 .* randn(n)
            Y, pb = rule(l64b, X32)
            @test eltype(Y) == Float64                  # promoted
            _, ∂l, ∂X = pb(Ȳ64)
            @test eltype(∂l.d_raw) == Float64
            @test eltype(∂X) == Float32
            @test ∂l.d_raw ≈ rule(l64b, X64)[2](Ȳ64)[2].d_raw rtol = 1e-5
        end
    end

    # ========================================================
    @testset "Learning: gradient descent recovers a target scaling" begin
        n, nb = 4, 8
        X = random_spd_batch(Float64, n, nb)

        l_target = BiDMap(n); l_target.d_raw .= [0.3, -0.2, 0.1, -0.3]
        T = l_target(X)

        l = BiDMap(n)
        loss(m) = sum(abs2, m(X) .- T) / sum(abs2, T)
        loss0 = loss(l)

        for _ in 1:300
            _, g = Flux.withgradient(loss, l)
            l.d_raw .-= 0.05 .* g[1].d_raw
        end

        @test loss(l) < 0.1 * loss0
        @test all(isfinite, l.d_raw)
        # parameters moved in the right direction
        @test sign.(l.d_raw) == sign.(l_target.d_raw)
    end

    # ========================================================
    # Enable once the layer validates dimensions (see notes): without a check,
    # the @inbounds loops read out of bounds when size(X,1) != length(d_raw).
    #
    # @testset "Dimension mismatch" begin
    #     l = BiDMap(4)
    #     @test_throws DimensionMismatch l(random_spd_batch(Float64, 5, 2))
    #     @test_throws DimensionMismatch l(random_spd_batch(Float64, 3, 2))
    #     @test_throws DimensionMismatch l(randn(4, 3, 2))   # non-square
    # end

end
