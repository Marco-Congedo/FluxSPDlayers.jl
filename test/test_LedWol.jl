# ==============================================================
#   Test unit for LedWol
#   Y = (1-α) X + α T(X),  α = σ(w u(X) + b),  u = n tr(X²)/tr(X)² − 1,
#   T(X) = diag(X)  or  (tr(X)/n) I
#
#   Assumes (as in runtests.jl): Test, LinearAlgebra, Random, Flux, Zygote,
#   FluxSPDlayers are loaded; ChainRulesCore is bound
#   (using ChainRulesCore: ChainRulesCore, ...); `test_rrule` is imported;
#   `ledwol_batch` is imported from FluxSPDlayers; BiDMap is available;
#   `random_spd_batch(T, n, nb)` is defined.
# ==============================================================

# ------------------------------------------------------------
# Helpers (prefixed `lw_` to avoid clashes with other test files)
# ------------------------------------------------------------

# sigmoid, independent of the package under test
lw_sig(x) = 1 / (1 + exp(-x))

# symmetric part of a matrix, and slice-wise symmetrization of a batch
lw_sym(A::AbstractMatrix) = (A + A') / 2
lw_symb(X) = (X .+ permutedims(X, (2, 1, 3))) ./ 2

# Central finite-difference gradient of a scalar function f at array x
function lw_fd_grad(f, x::AbstractArray{<:Real}; h = 1e-6)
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

# Layer from the two raw scalars (stored in one-element vectors)
lw_layer(w, b; diag_target = true, threaded = false, T = Float64) =
    LedWol(T[w], T[b], diag_target, threaded)

# Layer with generic random parameters (input-dependent α)
lw_randlayer(::Type{T} = Float64; diag_target = true, threaded = false) where {T} =
    LedWol(T[0.7 * randn()], T[0.5 * randn()], diag_target, threaded)

# Copy of a layer with some raw parameters replaced
lw_with(l::LedWol; w = l.w, b = l.b) = LedWol(copy(w), copy(b), l.diag_target, l.threaded)

# Anisotropy statistic of one matrix
lw_u(V) = size(V, 1) * tr(V * V) / tr(V)^2 - 1

# Independent reference forward pass
function lw_expected(X::AbstractArray{T,3}, w, b, diag_target::Bool) where {T}
    Y = similar(X)
    for k in axes(X, 3)
        V = X[:, :, k]
        n = size(V, 1)
        t = tr(V)
        α = lw_sig(w * lw_u(V) + b)
        Tg = diag_target ? Diagonal(diag(V)) : (t / n) * I
        Y[:, :, k] = (1 - α) * V + α * Tg
    end
    return Y
end

# Orthogonal congruence U A Uᵀ slice-wise
function lw_conj(U, A::AbstractArray{<:Real,3})
    B = similar(A)
    for k in axes(A, 3)
        B[:, :, k] = U * A[:, :, k] * U'
    end
    return B
end

# Run the custom rrule by hand
lw_rule(l::LedWol, X) =
    ChainRulesCore.rrule(ledwol_batch, X, l.w, l.b, l.diag_target, l.threaded)

# Loss used for finite differences
lw_loss(l::LedWol, X, Ȳ) = sum(Ȳ .* l(X))

# Wrapper exposing only the differentiable arguments, with symmetrized input.
# The layer returns the cotangent projected on the symmetric matrices, so the
# raw finite differences (which perturb the entries of X independently) are only
# comparable after symmetrizing X. `diag_target` and `threaded` are keywords so
# that FiniteDifferences never has to perturb a Bool.
lw_fwd_sym(X, w, b; diag_target, threaded) =
    ledwol_batch(lw_symb(X), w, b, diag_target, threaded)

function ChainRulesCore.rrule(::typeof(lw_fwd_sym), X, w, b; diag_target, threaded)
    Y, pb = ChainRulesCore.rrule(ledwol_batch, lw_symb(X), w, b, diag_target, threaded)  # real rule
    function lw_fwd_sym_pullback(Ȳ)
        _, X̄, w̄, b̄, _, _ = pb(Ȳ)
        return ChainRulesCore.NoTangent(), lw_symb(X̄), w̄, b̄
    end
    return Y, lw_fwd_sym_pullback
end

# ------------------------------------------------------------
# LedWol tests
# ------------------------------------------------------------

@testset "LedWol" begin

    Random.seed!(1234)

    # ========================================================
    @testset "Constructors" begin

        # Defaults
        l = LedWol()
        @test l isa LedWol{Float64}
        @test l isa FluxSPDlayers.DomainAgnosticLayer
        @test l.w isa Vector{Float64}
        @test l.b isa Vector{Float64}
        @test length(l.w) == 1 && length(l.b) == 1
        @test l.w == [0.0]
        @test l.b[1] ≈ log(0.01 / 0.99)
        @test lw_sig(l.b[1]) ≈ 0.01                 # α at u = 0 is init_α
        @test l.diag_target
        @test !l.threaded

        # Float32
        l32 = LedWol(type = Float32)
        @test l32 isa LedWol{Float32}
        @test l32.w isa Vector{Float32}
        @test l32.b isa Vector{Float32}

        # Custom options
        lc = LedWol(diag_target = false, init_α = 0.25, threaded = true)
        @test !lc.diag_target
        @test lc.threaded
        @test lw_sig(lc.b[1]) ≈ 0.25
        @test lc.w == [0.0]

        # init_α is converted to `type`
        l25 = LedWol(type = Float32, init_α = 0.25)
        @test l25.b[1] isa Float32
        @test lw_sig(l25.b[1]) ≈ 0.25f0

        # init_α must be in (0, 1)
        @test_throws ArgumentError LedWol(init_α = 0)
        @test_throws ArgumentError LedWol(init_α = 1)
        @test_throws ArgumentError LedWol(init_α = -0.1)
        @test_throws ArgumentError LedWol(init_α = 1.5)

        # Raw field constructor
        ld = LedWol([0.3], [-0.2], false, true)
        @test ld isa LedWol{Float64}
        @test ld.w == [0.3] && ld.b == [-0.2]

        # Distinct layers do not share parameter storage
        la, lb = LedWol(), LedWol()
        la.w .= 5.0
        @test lb.w[1] == 0.0
    end

    # ========================================================
    @testset "Metadata: dims, parameters, learnable, show" begin
        l = lw_layer(0.3, -0.2)

        @test dims(l) == "agnostic"
        @test parameters(l) == 2

        p = learnable(l)
        @test p isa NamedTuple
        @test keys(p) == (:w, :b)
        @test p.w == [0.3]
        @test p.b == [-0.2]

        s = sprint(show, LedWol())
        @test occursin("LedWol", s)
        @test occursin("diag(X)", s)
        @test occursin("α(u=0)=", s)
        @test occursin("scaled I", sprint(show, LedWol(diag_target = false)))
    end

    # ========================================================
    @testset "Anisotropy statistic u" begin
        n, nb = 5, 6
        X = random_spd_batch(Float64, n, nb)

        # 0 ≤ u < n − 1, scale invariant
        for k in 1:nb
            V = X[:, :, k]
            u = lw_u(V)
            @test 0 ≤ u < n - 1
            @test lw_u(3.7 .* V) ≈ u
        end

        # u = 0 iff X = cI
        @test lw_u(2.5 * Matrix(1.0I, n, n)) ≈ 0 atol = 1e-12
        @test lw_u(Matrix(Diagonal(1:n) .+ 0.0)) > 0
    end

    # ========================================================
    @testset "Forward pass" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        for dt in (true, false), threaded in (false, true)
            l = lw_randlayer(; diag_target = dt, threaded = threaded)
            w, b = l.w[1], l.b[1]
            Y = l(X)

            @test size(Y) == size(X)
            @test eltype(Y) == Float64
            @test all(isfinite, Y)

            # agrees with the independent reference implementation
            @test Y ≈ lw_expected(X, w, b, dt)

            # ledwol_batch and functor agree
            @test ledwol_batch(X, l.w, l.b, dt, threaded) == Y

            for k in 1:nb
                Yk, Xk = Y[:, :, k], X[:, :, k]

                # symmetric, SPD, trace preserved
                @test issymmetric(Yk)
                @test minimum(eigvals(Symmetric(Yk))) > 0
                @test tr(Yk) ≈ tr(Xk)

                # shrinkage raises the smallest and lowers the largest eigenvalue
                λx = eigvals(Symmetric(Xk))
                λy = eigvals(Symmetric(Yk))
                @test λy[1] ≥ λx[1] - 1e-10
                @test λy[end] ≤ λx[end] + 1e-10
            end
        end

        # type stability (serial)
        l = lw_randlayer()
        @test (@inferred l(X)) ≈ l(X)

        # Input is not mutated, output does not alias input
        Xc = copy(X)
        Y = l(X)
        @test X == Xc
        Y .= 0
        @test X == Xc

        # Initial layer: w = 0 ⇒ α = init_α for every input
        for dt in (true, false)
            l0 = LedWol(diag_target = dt, init_α = 0.2)
            Y0 = l0(X)
            @test Y0 ≈ lw_expected(X, 0.0, log(0.2 / 0.8), dt)
            if dt
                # off-diagonal entries are scaled by 1 − α, diagonal untouched
                for k in 1:nb, j in 1:n, i in 1:n
                    i == j ? (@test Y0[i, j, k] ≈ X[i, j, k]) :
                             (@test Y0[i, j, k] ≈ 0.8 * X[i, j, k])
                end
            end
        end

        # α → 0 : Y = X ; α → 1 : Y = target
        for dt in (true, false)
            @test lw_layer(0.0, -40.0; diag_target = dt)(X) ≈ X rtol = 1e-12
            Y1 = lw_layer(0.0, 40.0; diag_target = dt)(X)
            for k in 1:nb
                Xk = X[:, :, k]
                target = dt ? Matrix(Diagonal(diag(Xk))) :
                              (tr(Xk) / n) .* Matrix(1.0I, n, n)
                @test Y1[:, :, k] ≈ target
            end
        end

        # X = cI is a fixed point, whatever (w, b) and target
        Xid = repeat(3.0 .* Matrix(1.0I, n, n), 1, 1, 2)
        for dt in (true, false), (w, b) in ((0.0, 0.0), (2.0, -1.0), (-3.0, 1.5))
            @test lw_layer(w, b; diag_target = dt)(Xid) ≈ Xid
        end

        # SPD for any (w, b), including extreme values
        for dt in (true, false), w in (-5.0, 0.0, 5.0, 30.0), b in (-8.0, 0.0, 8.0)
            Yx = lw_layer(w, b; diag_target = dt)(X)
            for k in 1:nb
                @test minimum(eigvals(Symmetric(Yx[:, :, k]))) > 0
            end
        end

        # Homogeneous of degree one: f(cX) = c f(X)
        for dt in (true, false)
            l = lw_randlayer(; diag_target = dt)
            for c in (1e-3, 0.37, 4.2, 1e3)
                @test l(c .* X) ≈ c .* l(X)
            end
        end

        # Orthogonal equivariance holds for the scaled-identity target only
        U = Matrix(qr(randn(n, n)).Q)
        lI = lw_layer(0.8, 0.2; diag_target = false)
        @test lI(lw_conj(U, X)) ≈ lw_conj(U, lI(X))
        ld = lw_layer(0.8, 0.2; diag_target = true)
        @test norm(ld(lw_conj(U, X)) - lw_conj(U, ld(X))) > 1e-3

        # α reacts to the conditioning of the input when w ≠ 0
        Xwell = repeat(Matrix(1.0I, n, n) .+ 0.01, 1, 1, 1)
        Xbad  = repeat(Matrix(Diagonal([10.0, 1.0, 0.1, 0.01])) .+ 0.001, 1, 1, 1)
        lw = lw_layer(3.0, -3.0; diag_target = false)
        αwell = lw_sig(3.0 * lw_u(Xwell[:, :, 1]) - 3.0)
        αbad  = lw_sig(3.0 * lw_u(Xbad[:, :, 1]) - 3.0)
        @test αbad > αwell
        @test lw(Xbad) ≈ lw_expected(Xbad, 3.0, -3.0, false)

        # threaded and serial agree, also on a larger batch
        Xlarge = random_spd_batch(Float64, 5, 60)
        for dt in (true, false)
            ls = lw_randlayer(; diag_target = dt)
            lt = LedWol(copy(ls.w), copy(ls.b), dt, true)
            @test lt(Xlarge) ≈ ls(Xlarge)
        end

        # batch independence
        l = lw_randlayer()
        Y = l(X)
        for k in 1:nb
            @test l(X[:, :, k:k])[:, :, 1] ≈ Y[:, :, k]
        end

        # domain-agnostic: any matrix order; 1 × 1 matrices are left unchanged (u = 0)
        for m in (1, 3, 7)
            Xm = random_spd_batch(Float64, m, 2)
            @test l(Xm) ≈ lw_expected(Xm, l.w[1], l.b[1], l.diag_target)
        end
        X1 = random_spd_batch(Float64, 1, 3)
        @test l(X1) ≈ X1

        # empty batch
        @test size(l(zeros(3, 3, 0))) == (3, 3, 0)
        @test size(LedWol(threaded = true)(zeros(3, 3, 0))) == (3, 3, 0)

        # views (non-owning arrays) are accepted
        Xbig = random_spd_batch(Float64, 4, 6)
        Xv = @view Xbig[:, :, 2:5]
        for threaded in (false, true)
            lv = LedWol(copy(l.w), copy(l.b), l.diag_target, threaded)
            @test lv(Xv) ≈ lv(Xbig[:, :, 2:5])
        end

        # Float32 forward
        X32 = random_spd_batch(Float32, 4, 2)
        l32 = lw_randlayer(Float32)
        @test eltype(l32(X32)) == Float32
        @test all(isfinite, l32(X32))
        l64 = LedWol(Float64.(l32.w), Float64.(l32.b), l32.diag_target, false)
        @test Float64.(l32(X32)) ≈ l64(Float64.(X32)) rtol = 1e-4
        @test eltype(LedWol(type = Float32)(X32)) == Float32
    end

    # ========================================================
    @testset "Invalid inputs" begin
        # layer and input must share the floating-point type
        @test_throws MethodError LedWol(type = Float32)(random_spd_batch(Float64, 3, 2))
        @test_throws MethodError LedWol()(random_spd_batch(Float32, 3, 2))
    end

    # ========================================================
    @testset "Backward pass: formulas (rrule by hand)" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)
        Ȳ = randn(n, n, nb)                       # deliberately NOT symmetric

        for dt in (true, false), threaded in (false, true)
            l = lw_randlayer(; diag_target = dt, threaded = threaded)

            Y, pb = lw_rule(l, X)
            @test Y ≈ l(X)

            out = pb(Ȳ)
            @test length(out) == 6
            @test out[1] isa ChainRulesCore.NoTangent
            @test out[5] isa ChainRulesCore.NoTangent
            @test out[6] isa ChainRulesCore.NoTangent
            X̄ = out[2]
            @test size(X̄) == size(X)
            @test eltype(X̄) == Float64
            for k in 1:nb
                @test issymmetric(X̄[:, :, k])
            end
            for g in (out[3], out[4])
                @test g isa Vector{Float64}
                @test length(g) == 1
                @test all(isfinite, g)
            end

            # only the symmetric part of Ȳ matters for X̄ and the parameter gradients
            out2 = pb(lw_symb(Ȳ))
            @test out2[2] ≈ X̄
            @test out2[3] ≈ out[3]
            @test out2[4] ≈ out[4]

            # thunked cotangent accepted
            out3 = pb(ChainRulesCore.@thunk(Ȳ))
            @test out3[2] ≈ X̄
            @test out3[4] ≈ out[4]
        end

        # Closed forms at w = 0 (α = σ(b) constant, so ū = 0)
        b0 = 0.3
        α  = lw_sig(b0)
        for dt in (true, false)
            l = lw_layer(0.0, b0; diag_target = dt)
            _, pb = lw_rule(l, X)
            _, X̄, w̄, b̄, _, _ = pb(Ȳ)

            w̄exp = 0.0
            b̄exp = 0.0
            for k in 1:nb
                Xk, Yk = X[:, :, k], Ȳ[:, :, k]
                if dt
                    @test X̄[:, :, k] ≈ lw_sym((1 - α) * Yk + α * Diagonal(diag(Yk)))
                    ᾱ = -(sum(Yk .* Xk) - sum(diag(Yk) .* diag(Xk)))
                else
                    @test X̄[:, :, k] ≈ lw_sym((1 - α) * Yk) + (α / n) * tr(Yk) * I
                    ᾱ = (tr(Xk) / n) * tr(Yk) - sum(Yk .* Xk)
                end
                z̄ = ᾱ * α * (1 - α)
                b̄exp += z̄
                w̄exp += z̄ * lw_u(Xk)
            end
            @test b̄[1] ≈ b̄exp
            @test w̄[1] ≈ w̄exp
        end

        # Threaded and serial pullbacks agree
        for dt in (true, false)
            l  = lw_randlayer(; diag_target = dt)
            lt = LedWol(copy(l.w), copy(l.b), dt, true)
            os = lw_rule(l, X)[2](Ȳ)
            ot = lw_rule(lt, X)[2](Ȳ)
            @test ot[2] ≈ os[2]
            @test ot[3] ≈ os[3]
            @test ot[4] ≈ os[4]
        end

        # Homogeneity: f has degree 1 ⇒ X̄ has degree 0, w̄ and b̄ scale with c
        c = 2.5
        for dt in (true, false)
            l = lw_randlayer(; diag_target = dt)
            o1 = lw_rule(l, X)[2](Ȳ)
            oc = lw_rule(l, c .* X)[2](Ȳ)
            @test oc[2] ≈ o1[2]
            @test oc[3] ≈ c .* o1[3]
            @test oc[4] ≈ c .* o1[4]
        end

        # Orthogonal equivariance of the gradient (scaled-identity target)
        U = Matrix(qr(randn(n, n)).Q)
        l = lw_randlayer(; diag_target = false)
        o  = lw_rule(l, X)[2](Ȳ)
        oU = lw_rule(l, lw_conj(U, X))[2](lw_conj(U, Ȳ))
        @test oU[2] ≈ lw_conj(U, o[2])
        @test oU[3] ≈ o[3]
        @test oU[4] ≈ o[4]

        # views
        Xbig = random_spd_batch(Float64, 4, 6)
        Xv = @view Xbig[:, :, 2:5]
        Ȳv = randn(4, 4, 4)
        l = lw_randlayer()
        oref = lw_rule(l, Xbig[:, :, 2:5])[2](Ȳv)
        for threaded in (false, true)
            lv = LedWol(copy(l.w), copy(l.b), l.diag_target, threaded)
            ov = lw_rule(lv, Xv)[2](Ȳv)
            @test ov[2] ≈ oref[2]
            @test ov[3] ≈ oref[3]
        end

        # empty batch
        _, pb0 = lw_rule(lw_randlayer(), zeros(3, 3, 0))
        o0 = pb0(zeros(3, 3, 0))
        @test size(o0[2]) == (3, 3, 0)
        @test o0[3] == [0.0] && o0[4] == [0.0]
    end

    # ========================================================
    @testset "Backward pass: finite differences" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)
        Ȳ = randn(n, n, nb)

        for dt in (true, false), threaded in (false, true)
            l = lw_randlayer(; diag_target = dt, threaded = threaded)
            _, pb = lw_rule(l, X)
            _, ∂X, ∂w, ∂b, _, _ = pb(Ȳ)

            # parameters
            fd_w = lw_fd_grad(v -> lw_loss(lw_with(l; w = v), X, Ȳ), l.w)
            fd_b = lw_fd_grad(v -> lw_loss(lw_with(l; b = v), X, Ȳ), l.b)
            @test ∂w ≈ fd_w rtol = 1e-5 atol = 1e-7
            @test ∂b ≈ fd_b rtol = 1e-5 atol = 1e-7

            # input: finite differences of the layer applied to the symmetrized input
            fd_X = lw_fd_grad(x -> lw_loss(l, lw_symb(x), Ȳ), X)
            @test ∂X ≈ fd_X rtol = 1e-5 atol = 1e-7

            # input: directional derivative along a random symmetric direction
            Δ = lw_symb(randn(n, n, nb))
            h = 1e-6
            dd = (lw_loss(l, X .+ h .* Δ, Ȳ) - lw_loss(l, X .- h .* Δ, Ȳ)) / 2h
            @test sum(∂X .* Δ) ≈ dd rtol = 1e-5 atol = 1e-7
        end

        # strongly anisotropic inputs (large u) and large slope
        Xbad = cat((Matrix(Diagonal([20.0, 2.0, 0.2, 0.02])) .+ 0.01 for _ in 1:2)...; dims = 3)
        Ȳb = randn(4, 4, 2)
        for dt in (true, false)
            l = lw_layer(1.5, -0.5; diag_target = dt)
            _, pb = lw_rule(l, Xbad)
            _, ∂X, ∂w, ∂b, _, _ = pb(Ȳb)
            @test ∂w ≈ lw_fd_grad(v -> lw_loss(lw_with(l; w = v), Xbad, Ȳb), l.w) rtol = 1e-5 atol = 1e-7
            @test ∂b ≈ lw_fd_grad(v -> lw_loss(lw_with(l; b = v), Xbad, Ȳb), l.b) rtol = 1e-5 atol = 1e-7
            @test ∂X ≈ lw_fd_grad(x -> lw_loss(l, lw_symb(x), Ȳb), Xbad) rtol = 1e-5 atol = 1e-7
        end

        # n = 1 edge case (u ≡ 0)
        X1 = random_spd_batch(Float64, 1, 2)
        Ȳ1 = randn(1, 1, 2)
        for dt in (true, false)
            l = lw_randlayer(; diag_target = dt)
            _, pb = lw_rule(l, X1)
            _, ∂X1, ∂w1, ∂b1, _, _ = pb(Ȳ1)
            @test ∂w1 ≈ lw_fd_grad(v -> lw_loss(lw_with(l; w = v), X1, Ȳ1), l.w) rtol = 1e-5 atol = 1e-7
            @test ∂b1 ≈ lw_fd_grad(v -> lw_loss(lw_with(l; b = v), X1, Ȳ1), l.b) rtol = 1e-5 atol = 1e-7
            @test ∂X1 ≈ lw_fd_grad(x -> lw_loss(l, lw_symb(x), Ȳ1), X1) rtol = 1e-5 atol = 1e-7
        end
    end

    # ========================================================
    @testset "Backward pass: ChainRulesTestUtils" begin
        n, nb = 3, 2
        X = random_spd_batch(Float64, n, nb)

        for dt in (true, false), threaded in (false, true)
            test_rrule(lw_fwd_sym, X, [0.7], [-0.3];
                       fkwargs = (diag_target = dt, threaded = threaded),
                       check_inferred = false, rtol = 1e-6, atol = 1e-6)
        end
    end

    # ========================================================
    @testset "Backward pass: Flux and Zygote gradients" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        for dt in (true, false), threaded in (false, true)
            l = lw_randlayer(; diag_target = dt, threaded = threaded)
            Y = l(X)

            # reference: custom rule with Ȳ = 2Y  (loss = Σ Y²)
            _, pb = lw_rule(l, X)
            _, ∂X, ∂w, ∂b, _, _ = pb(2 .* Y)

            value, grads = Flux.withgradient(m -> sum(abs2, m(X)), l)
            g = grads[1]
            @test value ≈ sum(abs2, Y)
            @test g !== nothing
            @test g.w ≈ ∂w
            @test g.b ≈ ∂b
            @test length(g.w) == 1 && length(g.b) == 1

            # gradient with respect to the input through Zygote
            gX = Zygote.gradient(x -> sum(abs2, l(x)), X)[1]
            @test gX ≈ ∂X
        end

        # Float32 gradients keep their type and agree with Float64
        X32 = random_spd_batch(Float32, 4, 2)
        Ȳ32 = randn(Float32, 4, 4, 2)
        for dt in (true, false)
            l32 = lw_randlayer(Float32; diag_target = dt)
            l64 = LedWol(Float64.(l32.w), Float64.(l32.b), dt, false)

            o32 = lw_rule(l32, X32)[2](Ȳ32)
            @test eltype(o32[2]) == Float32
            @test eltype(o32[3]) == Float32
            @test eltype(o32[4]) == Float32

            o64 = lw_rule(l64, Float64.(X32))[2](Float64.(Ȳ32))
            @test o32[2] ≈ o64[2] rtol = 1e-3 atol = 1e-4
            @test o32[3] ≈ o64[3] rtol = 1e-3 atol = 1e-4
            @test o32[4] ≈ o64[4] rtol = 1e-3 atol = 1e-4
        end
    end

    # ========================================================
    @testset "Learning: gradient descent recovers a target shrinkage" begin
        n, nb = 4, 12
        X = random_spd_batch(Float64, n, nb)

        for dt in (true, false)
            l_target = lw_layer(1.5, -0.5; diag_target = dt)
            Tg = l_target(X)

            l = LedWol(diag_target = dt)               # default initialization
            loss(m) = sum(abs2, m(X) .- Tg) / sum(abs2, Tg)
            loss0 = loss(l)
            @test loss0 > 1e-6                         # the problem is not trivial

            # gradient descent with step-size backtracking: the loss never increases
            cur = loss0
            lr  = 1.0
            for _ in 1:150
                _, gr = Flux.withgradient(loss, l)
                g = gr[1]
                saved = (copy(l.w), copy(l.b))
                accepted = false
                for _ in 1:30
                    l.w .= saved[1] .- lr .* g.w
                    l.b .= saved[2] .- lr .* g.b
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
                    l.w .= saved[1]; l.b .= saved[2]
                    break
                end
            end

            @test cur ≤ loss0
            @test cur < 0.9 * loss0
            @test all(isfinite, l.w) && all(isfinite, l.b)
            Yl = l(X)
            for k in 1:nb                              # still a valid layer: output SPD
                @test minimum(eigvals(Symmetric(Yl[:, :, k]))) > 0
            end
        end
    end

    # ========================================================
    @testset "Integration: LedWol followed by BiDMap" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        for dt in (true, false), threaded in (false, true)
            layers = (lw_randlayer(; diag_target = dt, threaded = threaded),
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

            # LedWol gradients flow through BiDMap and match the stand-alone rule
            _, pb = lw_rule(layers[1], X)
            _, _, ∂w, ∂b, _, _ = pb(2 .* Y)                 # BiDMap is identity, Ȳ = 2Y
            @test grads[1][1].w ≈ ∂w
            @test grads[1][1].b ≈ ∂b
        end
    end

end