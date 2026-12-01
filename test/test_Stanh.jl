# ==============================================================
#   Test unit for Stanh
#   R = (1-α) X + α T(X),  α = σ(w u(X) + b),  u = n tr(X²)/tr(X)² − 1,
#   T(X) = diag(X)  or  (tr(X)/n) I,
#   Y = (1/a) tanh∘(a R),   a = a_min + softplus(raw_a)
#
#   Assumes (as in runtests.jl): Test, LinearAlgebra, Random, Flux, Zygote,
#   FluxSPDlayers are loaded; ChainRulesCore is bound; `test_rrule` is imported;
#   `stanh_batch` is imported from FluxSPDlayers; BiDMap is available;
#   `random_spd_batch(T, n, nb)` is defined.
# ==============================================================

# ------------------------------------------------------------
# Helpers (prefixed `st_` to avoid clashes with other test files)
# ------------------------------------------------------------

# independent sigmoid, softplus (stable) and inverse softplus
st_sig(x) = 1 / (1 + exp(-x))
st_softplus(x) = max(x, zero(x)) + log1p(exp(-abs(x)))
st_isoftplus(y) = y + log(-expm1(-y))

# symmetric part of a batch
st_symb(X) = (X .+ permutedims(X, (2, 1, 3))) ./ 2

# Central finite-difference gradient of a scalar function f at array x
function st_fd_grad(f, x::AbstractArray{<:Real}; h = 1e-6)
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

# Layer from the applied slope a (raw_a is its softplus pre-image)
st_layer(w, b, a; a_min = 1e-3, diag_target = false, threaded = false, T = Float64) =
    Stanh(T[w], T[b], T[st_isoftplus(a - a_min)], T(a_min), diag_target, threaded)

# Layer with generic random parameters (input-dependent α, a ≈ 0.3–1.5)
st_randlayer(::Type{T} = Float64; diag_target = false, threaded = false) where {T} =
    Stanh(T[0.7 * randn()], T[0.5 * randn()], T[0.5 * randn()], T(1e-3), diag_target, threaded)

# Copy of a layer with some raw parameters replaced
st_with(l::Stanh; w = l.w, b = l.b, raw_a = l.raw_a) =
    Stanh(copy(w), copy(b), copy(raw_a), l.a_min, l.diag_target, l.threaded)

# Same layer, other threading mode
st_thr(l::Stanh, threaded::Bool) =
    Stanh(copy(l.w), copy(l.b), copy(l.raw_a), l.a_min, l.diag_target, threaded)

# Applied slope
st_a(l::Stanh) = l.a_min + st_softplus(l.raw_a[1])

# Anisotropy statistic of one matrix
st_u(V) = size(V, 1) * sum(abs2, V) / tr(V)^2 - 1

# SPD batch with moderate entries
st_spd(::Type{T}, n, nb; s = 0.5) where {T} = T(s) .* random_spd_batch(T, n, nb)

# Independent reference: shrunk matrices R
function st_shrunk(X::AbstractArray{T,3}, w, b, diag_target::Bool) where {T}
    R = similar(X)
    for k in axes(X, 3)
        V = X[:, :, k]
        n = size(V, 1)
        α = st_sig(w * st_u(V) + b)
        Tg = diag_target ? Diagonal(diag(V)) : (tr(V) / n) * I
        R[:, :, k] = (1 - α) * V + α * Tg
    end
    return R
end

# Independent reference forward pass
st_expected(X, w, b, a, diag_target) = tanh.(a .* st_shrunk(X, w, b, diag_target)) ./ a

# Independent, mutation-free forward pass, differentiable by Zygote: it provides
# an automatic-differentiation reference for the hand-written pullback.
function st_ref(X, w, b, raw_a, a_min, diag_target::Bool)
    n  = size(X, 1)
    In = Matrix{eltype(X)}(I, n, n)
    a  = a_min + log1p(exp(raw_a))
    t  = sum(X .* In; dims = (1, 2))                 # tr(X_k), 1×1×B
    f  = sum(X .^ 2; dims = (1, 2))                  # ‖X_k‖²
    u  = n .* f ./ t .^ 2 .- 1
    α  = 1 ./ (1 .+ exp.(-(w .* u .+ b)))
    target = diag_target ? X .* In : (t ./ n) .* In
    R  = (1 .- α) .* X .+ α .* target
    return tanh.(a .* R) ./ a
end

# Orthogonal congruence U A Uᵀ slice-wise
function st_conj(U, A::AbstractArray{<:Real,3})
    B = similar(A)
    for k in axes(A, 3)
        B[:, :, k] = U * A[:, :, k] * U'
    end
    return B
end

# Run the custom rrule by hand
st_rule(l::Stanh, X) =
    ChainRulesCore.rrule(stanh_batch, X, l.w, l.b, l.raw_a, l.a_min, l.diag_target, l.threaded)

# Loss used for finite differences
st_loss(l::Stanh, X, Ȳ) = sum(Ȳ .* l(X))

# Wrapper exposing only the differentiable arguments, with symmetrized input.
# `a_min`, `diag_target` and `threaded` are keywords so that FiniteDifferences
# never has to perturb them.
st_fwd_sym(X, w, b, raw_a; a_min, diag_target, threaded) =
    stanh_batch(st_symb(X), w, b, raw_a, a_min, diag_target, threaded)

function ChainRulesCore.rrule(::typeof(st_fwd_sym), X, w, b, raw_a; a_min, diag_target, threaded)
    Y, pb = ChainRulesCore.rrule(stanh_batch, st_symb(X), w, b, raw_a, a_min, diag_target, threaded)
    function st_fwd_sym_pullback(Ȳ)
        out = pb(Ȳ)
        return ChainRulesCore.NoTangent(), st_symb(out[2]), out[3], out[4], out[5]
    end
    return Y, st_fwd_sym_pullback
end

# ------------------------------------------------------------
# Stanh tests
# ------------------------------------------------------------

@testset "Stanh" begin

    Random.seed!(1234)

    # ========================================================
    @testset "Constructors" begin

        # Defaults
        l = Stanh()
        @test l isa Stanh{Float64}
        @test l isa FluxSPDlayers.DomainAgnosticLayer
        @test l.w isa Vector{Float64} && l.b isa Vector{Float64} && l.raw_a isa Vector{Float64}
        @test length(l.w) == 1 && length(l.b) == 1 && length(l.raw_a) == 1
        @test l.w == [0.0]
        @test l.b[1] ≈ log(0.01 / 0.99)
        @test st_sig(l.b[1]) ≈ 0.01                    # α at u = 0 is init_α
        @test st_a(l) ≈ 0.1                            # a starts at init_a
        @test l.a_min == 1e-3
        @test !l.diag_target                           # default target is the scaled identity
        @test !l.threaded

        # Float32
        l32 = Stanh(type = Float32)
        @test l32 isa Stanh{Float32}
        @test l32.w isa Vector{Float32} && l32.b isa Vector{Float32} && l32.raw_a isa Vector{Float32}
        @test l32.a_min isa Float32
        @test st_a(l32) ≈ 0.1f0 rtol = 1e-4

        # Custom options
        lc = Stanh(diag_target = true, init_α = 0.25, init_a = 2.0, a_min = 0.01, threaded = true)
        @test lc.diag_target && lc.threaded
        @test st_sig(lc.b[1]) ≈ 0.25
        @test st_a(lc) ≈ 2.0
        @test lc.a_min == 0.01
        @test lc.w == [0.0]

        # Parameters are converted to `type`
        l25 = Stanh(type = Float32, init_α = 0.25, init_a = 0.5, a_min = 0.01)
        @test l25.b[1] isa Float32 && l25.a_min === 0.01f0
        @test st_sig(l25.b[1]) ≈ 0.25f0
        @test st_a(l25) ≈ 0.5f0 rtol = 1e-4

        # init_α must be in (0, 1)
        @test_throws ArgumentError Stanh(init_α = 0)
        @test_throws ArgumentError Stanh(init_α = 1)
        @test_throws ArgumentError Stanh(init_α = -0.1)
        @test_throws ArgumentError Stanh(init_α = 1.5)

        # a_min must be positive; init_a must be greater than a_min
        @test_throws ArgumentError Stanh(a_min = 0)
        @test_throws ArgumentError Stanh(a_min = -1e-3)
        @test_throws ArgumentError Stanh(init_a = 1e-3)           # = a_min
        @test_throws ArgumentError Stanh(init_a = 5e-4)           # < a_min
        @test_throws ArgumentError Stanh(init_a = 0.05, a_min = 0.1)

        # Raw field constructor
        ld = Stanh([0.3], [-0.2], [0.1], 1e-3, true, true)
        @test ld isa Stanh{Float64}
        @test ld.w == [0.3] && ld.b == [-0.2] && ld.raw_a == [0.1]
        @test ld.diag_target && ld.threaded

        # Distinct layers do not share parameter storage
        la, lb = Stanh(), Stanh()
        la.w .= 5.0; la.b .= 5.0; la.raw_a .= 5.0
        @test lb.w[1] == 0.0
        @test lb.b[1] ≈ log(0.01 / 0.99)
        @test st_a(lb) ≈ 0.1
    end

    # ========================================================
    @testset "Metadata: dims, parameters, learnable, show" begin
        l = Stanh([0.3], [-0.2], [0.4], 1e-3, false, false)

        @test dims(l) == "agnostic"
        @test parameters(l) == 3

        p = learnable(l)
        @test p isa NamedTuple
        @test keys(p) == (:w, :b, :a)
        @test p.w == 0.3
        @test p.b == -0.2
        @test p.a ≈ 1e-3 + st_softplus(0.4)

        # the applied slope is always above a_min
        lm = Stanh([0.0], [0.0], [-50.0], 1e-3, false, false)
        @test learnable(lm).a ≥ 1e-3

        s = sprint(show, Stanh())
        @test occursin("Stanh", s)
        @test occursin("scaled I", s)
        @test occursin("α(u=0)=", s)
        @test occursin("a=", s)
        @test occursin("diag(X)", sprint(show, Stanh(diag_target = true)))
    end

    # ========================================================
    @testset "Forward pass" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        for dt in (false, true), threaded in (false, true)
            l = st_randlayer(; diag_target = dt, threaded = threaded)
            w, b, a = l.w[1], l.b[1], st_a(l)
            Y = l(X)

            @test size(Y) == size(X)
            @test eltype(Y) == Float64
            @test all(isfinite, Y)

            # agrees with the independent reference implementations
            @test Y ≈ st_expected(X, w, b, a, dt)
            @test Y ≈ st_ref(X, w, b, l.raw_a[1], l.a_min, dt)

            # stanh_batch and functor agree
            @test stanh_batch(X, l.w, l.b, l.raw_a, l.a_min, dt, threaded) == Y

            R = st_shrunk(X, w, b, dt)
            for k in 1:nb
                Yk, Rk = Y[:, :, k], R[:, :, k]

                @test issymmetric(Yk)
                @test all(diag(Yk) .> 0)                       # positive diagonal
                @test all(abs.(Yk) .≤ 1 / a)                   # bounded by 1/a
                @test all(abs.(Yk) .≤ abs.(Rk) .+ 1e-14)      # damped
                @test all(sign.(Yk) .== sign.(Rk))             # sign preserved
            end
        end

        # type stability (serial)
        l = st_randlayer()
        @test (@inferred l(X)) ≈ l(X)

        # Input is not mutated, output does not alias input
        Xc = copy(X)
        Y = l(X)
        @test X == Xc
        Y .= 0
        @test X == Xc

        # R recovered from the output (atanh): SPD, trace preserved, target structure
        Xm = st_spd(Float64, n, nb)
        for dt in (false, true)
            lr = st_layer(0.9, -0.4, 0.7; diag_target = dt)
            Rrec = atanh.(0.7 .* lr(Xm)) ./ 0.7
            for k in 1:nb
                Rk, Xk = Rrec[:, :, k], Xm[:, :, k]
                α = st_sig(0.9 * st_u(Xk) - 0.4)
                @test tr(Rk) ≈ tr(Xk)
                @test minimum(eigvals(Symmetric(Rk))) > 0
                if dt
                    @test diag(Rk) ≈ diag(Xk)                         # variances intact
                    @test Rk - Diagonal(diag(Rk)) ≈ (1 - α) .* (Xk - Diagonal(diag(Xk)))
                else
                    @test Rk ≈ (1 - α) .* Xk + α * (tr(Xk) / n) * I
                end
            end
        end

        # Initial layer: w = 0 ⇒ α = init_α for every input; a = init_a
        for dt in (false, true)
            l0 = Stanh(diag_target = dt, init_α = 0.2, init_a = 0.3)
            @test l0(X) ≈ st_expected(X, 0.0, log(0.2 / 0.8), 0.3, dt)
            Rrec = atanh.(0.3 .* l0(Xm)) ./ 0.3
            for k in 1:nb, j in 1:n, i in 1:n
                if dt
                    i == j ? (@test Rrec[i, j, k] ≈ Xm[i, j, k]) :
                             (@test Rrec[i, j, k] ≈ 0.8 * Xm[i, j, k])
                end
            end
        end

        # α → 0 : Y = tanh(aX)/a ;  α → 1 : Y = tanh(aT(X))/a
        a = 0.6
        for dt in (false, true)
            @test st_layer(0.0, -40.0, a; diag_target = dt)(X) ≈ tanh.(a .* X) ./ a
            Y1 = st_layer(0.0, 40.0, a; diag_target = dt)(X)
            for k in 1:nb
                Xk = X[:, :, k]
                target = dt ? Matrix(Diagonal(diag(Xk))) : (tr(Xk) / n) .* Matrix(1.0I, n, n)
                @test Y1[:, :, k] ≈ tanh.(a .* target) ./ a
            end
        end

        # Small slope: the squashing is close to the identity (Y ≈ R)
        lsmall = st_layer(0.5, -1.0, 1e-3 + 1e-8; diag_target = false)
        Rs = st_shrunk(X, 0.5, -1.0, false)
        @test lsmall(X) ≈ Rs rtol = 1e-4

        # Large slope: entries saturate at ±1/a (diagonal of R is positive and of order one)
        asat = 200.0
        lsat = st_layer(0.0, -5.0, asat)
        Ysat = lsat(X)
        for k in 1:nb
            @test diag(Ysat[:, :, k]) ≈ fill(1 / asat, n)
        end

        # X = cI maps to tanh(ac)/a · I, whatever (w, b) and target
        Xid = repeat(3.0 .* Matrix(1.0I, n, n), 1, 1, 2)
        for dt in (false, true), (w, b) in ((0.0, 0.0), (2.0, -1.0), (-3.0, 1.5))
            @test st_layer(w, b, 0.4; diag_target = dt)(Xid) ≈ repeat(tanh(0.4 * 3.0) / 0.4 .* Matrix(1.0I, n, n), 1, 1, 2)
        end

        # Output is in general NOT positive definite: the example of the documentation
        Xdoc = reshape([1.0 9.9; 9.9 100.0], 2, 2, 1)
        ldoc = st_layer(0.0, -40.0, 1.0)                     # α ≈ 0, a = 1
        Ydoc = ldoc(Xdoc)
        @test Ydoc[:, :, 1] ≈ [tanh(1.0) tanh(9.9); tanh(9.9) tanh(100.0)]
        @test Ydoc[:, :, 1] ≈ [0.76 1.0; 1.0 1.0] atol = 1e-2
        @test det(Ydoc[:, :, 1]) < 0

        # α reacts to the conditioning of the input when w ≠ 0
        Xwell = repeat(Matrix(1.0I, n, n) .+ 0.01, 1, 1, 1)
        Xbad  = repeat(Matrix(Diagonal([10.0, 1.0, 0.1, 0.01])) .+ 0.001, 1, 1, 1)
        αwell = st_sig(3.0 * st_u(Xwell[:, :, 1]) - 3.0)
        αbad  = st_sig(3.0 * st_u(Xbad[:, :, 1]) - 3.0)
        @test αbad > αwell
        lw = st_layer(3.0, -3.0, 0.5; diag_target = false)
        @test lw(Xbad) ≈ st_expected(Xbad, 3.0, -3.0, 0.5, false)

        # Not invariant to orthogonal congruence (element-wise gate), for both targets
        U = Matrix(qr(randn(n, n)).Q)
        for dt in (false, true)
            lo = st_layer(0.8, 0.2, 0.7; diag_target = dt)
            @test norm(lo(st_conj(U, X)) - st_conj(U, lo(X))) > 1e-3
        end

        # Permutation equivariance (element-wise gate, permutation-invariant u and target)
        perm = randperm(n)
        for dt in (false, true)
            lp = st_randlayer(; diag_target = dt)
            @test lp(X[perm, perm, :]) ≈ lp(X)[perm, perm, :]
        end

        # Batch independence
        l = st_randlayer()
        Y = l(X)
        for k in 1:nb
            @test l(X[:, :, k:k])[:, :, 1] ≈ Y[:, :, k]
        end

        # Threaded and serial agree, also on a larger batch
        Xlarge = random_spd_batch(Float64, 5, 60)
        for dt in (false, true)
            ls = st_randlayer(; diag_target = dt)
            @test st_thr(ls, true)(Xlarge) ≈ ls(Xlarge)
        end

        # SPD input of any order; n = 1: u = 0, R = x, Y = tanh(ax)/a
        for m in (1, 3, 7)
            Xm_ = random_spd_batch(Float64, m, 2)
            @test l(Xm_) ≈ st_expected(Xm_, l.w[1], l.b[1], st_a(l), l.diag_target)
        end
        X1 = random_spd_batch(Float64, 1, 3)
        @test l(X1) ≈ tanh.(st_a(l) .* X1) ./ st_a(l)

        # Empty batch
        @test size(l(zeros(3, 3, 0))) == (3, 3, 0)
        @test size(Stanh(threaded = true)(zeros(3, 3, 0))) == (3, 3, 0)

        # Views (non-owning arrays) are accepted
        Xbig = random_spd_batch(Float64, 4, 6)
        Xv = @view Xbig[:, :, 2:5]
        for threaded in (false, true)
            lv = st_thr(l, threaded)
            @test lv(Xv) ≈ lv(Xbig[:, :, 2:5])
        end

        # Float32 forward
        X32 = random_spd_batch(Float32, 4, 2)
        l32 = st_randlayer(Float32)
        @test eltype(l32(X32)) == Float32
        @test all(isfinite, l32(X32))
        l64 = Stanh(Float64.(l32.w), Float64.(l32.b), Float64.(l32.raw_a), Float64(l32.a_min),
                    l32.diag_target, false)
        @test Float64.(l32(X32)) ≈ l64(Float64.(X32)) rtol = 1e-4
        @test eltype(Stanh(type = Float32)(X32)) == Float32

        # Extreme parameters: output stays finite, symmetric, bounded, with positive diagonal
        for dt in (false, true), w in (-5.0, 0.0, 5.0, 30.0), b in (-8.0, 0.0, 8.0), a in (1e-2, 5.0)
            Yx = st_layer(w, b, a; diag_target = dt)(X)
            @test all(isfinite, Yx)
            @test all(abs.(Yx) .≤ 1 / a)
            for k in 1:nb
                @test issymmetric(Yx[:, :, k])
                @test all(diag(Yx[:, :, k]) .> 0)
            end
        end
    end

    # ========================================================
    @testset "Invalid inputs" begin
        # layer and input must share the floating-point type
        @test_throws MethodError Stanh(type = Float32)(random_spd_batch(Float64, 3, 2))
        @test_throws MethodError Stanh()(random_spd_batch(Float32, 3, 2))
    end

    # ========================================================
    @testset "Backward pass: formulas (rrule by hand)" begin
        n, nb = 4, 3
        X = st_spd(Float64, n, nb)
        Ȳ = randn(n, n, nb)                       # deliberately NOT symmetric

        for dt in (false, true), threaded in (false, true)
            l = st_randlayer(; diag_target = dt, threaded = threaded)

            Y, pb = st_rule(l, X)
            @test Y ≈ l(X)

            out = pb(Ȳ)
            @test length(out) == 8
            @test out[1] isa ChainRulesCore.NoTangent
            @test out[6] isa ChainRulesCore.NoTangent
            @test out[7] isa ChainRulesCore.NoTangent
            @test out[8] isa ChainRulesCore.NoTangent
            X̄ = out[2]
            @test size(X̄) == size(X)
            @test eltype(X̄) == Float64
            for k in 1:nb
                @test issymmetric(X̄[:, :, k])
            end
            for g in (out[3], out[4], out[5])
                @test g isa Vector{Float64}
                @test length(g) == 1
                @test all(isfinite, g)
            end

            # agrees with an independent automatic-differentiation reference
            gX, gw, gb, gr = Zygote.gradient(
                (x, w, b, r) -> sum(Ȳ .* st_ref(x, w, b, r, l.a_min, dt)),
                X, l.w[1], l.b[1], l.raw_a[1])
            @test X̄ ≈ st_symb(gX)
            @test out[3][1] ≈ gw
            @test out[4][1] ≈ gb
            @test out[5][1] ≈ gr

            # only the symmetric part of Ȳ matters
            out2 = pb(st_symb(Ȳ))
            @test out2[2] ≈ X̄
            @test out2[3] ≈ out[3]
            @test out2[4] ≈ out[4]
            @test out2[5] ≈ out[5]

            # thunked cotangent accepted
            out3 = pb(ChainRulesCore.@thunk(Ȳ))
            @test out3[2] ≈ X̄
            @test out3[5] ≈ out[5]
        end

        # Closed forms for α → 0 (b ≪ 0): Y = tanh(aX)/a, no dependence on (w, b)
        a = 0.7
        for dt in (false, true)
            l = st_layer(1.0, -40.0, a; diag_target = dt)
            _, pb = st_rule(l, X)
            _, X̄, w̄, b̄, r̄, _, _, _ = pb(Ȳ)
            Q = tanh.(a .* X)
            @test X̄ ≈ st_symb(Ȳ .* (1 .- Q .^ 2))
            @test w̄[1] ≈ 0 atol = 1e-12
            @test b̄[1] ≈ 0 atol = 1e-12
            ā = sum(Ȳ .* (X .* (1 .- Q .^ 2) ./ a .- Q ./ a^2))
            @test r̄[1] ≈ ā * st_sig(l.raw_a[1])
        end

        # Closed forms for α → 1 (b ≫ 0)
        lD = st_layer(1.0, 40.0, a; diag_target = true)               # R = diag(X)
        _, X̄D, _, _, _, _, _, _ = st_rule(lD, X)[2](Ȳ)
        for k in 1:nb
            s = 1 .- tanh.(a .* diag(X[:, :, k])) .^ 2
            @test X̄D[:, :, k] ≈ Diagonal(diag(Ȳ[:, :, k]) .* s) atol = 1e-12
        end
        lI = st_layer(1.0, 40.0, a; diag_target = false)              # R = (tr X/n) I
        _, X̄I, _, _, _, _, _, _ = st_rule(lI, X)[2](Ȳ)
        for k in 1:nb
            c = tr(X[:, :, k]) / n
            s = 1 - tanh(a * c)^2
            @test X̄I[:, :, k] ≈ (s * tr(Ȳ[:, :, k]) / n) * I atol = 1e-12
        end

        # Shared parameters: w̄, b̄, raw_ā sum over the batch; X̄ is computed matrix by matrix
        l = st_randlayer()
        o = st_rule(l, X)[2](Ȳ)
        s3 = zeros(3)
        for k in 1:nb
            ok = st_rule(l, X[:, :, k:k])[2](Ȳ[:, :, k:k])
            @test ok[2][:, :, 1] ≈ o[2][:, :, k]
            s3 .+= [ok[3][1], ok[4][1], ok[5][1]]
        end
        @test [o[3][1], o[4][1], o[5][1]] ≈ s3

        # Identical matrices: w̄ = u b̄ (since w̄ᵢ = z̄ᵢ uᵢ and b̄ᵢ = z̄ᵢ)
        Xr = repeat(X[:, :, 1:1], 1, 1, 3)
        orp = st_rule(l, Xr)[2](Ȳ)
        @test orp[3][1] ≈ st_u(X[:, :, 1]) * orp[4][1]

        # Threaded and serial pullbacks agree, also on a larger batch
        Xlarge = random_spd_batch(Float64, 5, 60)
        Ȳlarge = randn(5, 5, 60)
        for dt in (false, true)
            ls = st_randlayer(; diag_target = dt)
            os = st_rule(ls, Xlarge)[2](Ȳlarge)
            ot = st_rule(st_thr(ls, true), Xlarge)[2](Ȳlarge)
            @test ot[2] ≈ os[2]
            @test ot[3] ≈ os[3]
            @test ot[4] ≈ os[4]
            @test ot[5] ≈ os[5]
        end

        # Permutation equivariance of the gradient
        perm = randperm(n)
        for dt in (false, true)
            lp = st_randlayer(; diag_target = dt)
            o  = st_rule(lp, X)[2](Ȳ)
            oP = st_rule(lp, X[perm, perm, :])[2](Ȳ[perm, perm, :])
            @test oP[2] ≈ o[2][perm, perm, :]
            @test oP[3] ≈ o[3]
            @test oP[4] ≈ o[4]
            @test oP[5] ≈ o[5]
        end

        # views
        Xbig = st_spd(Float64, 4, 6)
        Xv = @view Xbig[:, :, 2:5]
        Ȳv = randn(4, 4, 4)
        l = st_randlayer()
        oref = st_rule(l, Xbig[:, :, 2:5])[2](Ȳv)
        for threaded in (false, true)
            ov = st_rule(st_thr(l, threaded), Xv)[2](Ȳv)
            @test ov[2] ≈ oref[2]
            @test ov[3] ≈ oref[3]
            @test ov[5] ≈ oref[5]
        end

        # empty batch
        for threaded in (false, true)
            _, pb0 = st_rule(st_thr(st_randlayer(), threaded), zeros(3, 3, 0))
            o0 = pb0(zeros(3, 3, 0))
            @test size(o0[2]) == (3, 3, 0)
            @test o0[3] == [0.0] && o0[4] == [0.0] && o0[5] == [0.0]
        end
    end

    # ========================================================
    @testset "Backward pass: finite differences" begin
        n, nb = 4, 3
        Ȳ = randn(n, n, nb)

        # moderate inputs and inputs that push the gate towards saturation
        for s in (0.2, 1.0), dt in (true, false), threaded in (false, true)
            X = st_spd(Float64, n, nb; s = s)
            l = st_randlayer(; diag_target = dt, threaded = threaded)
            _, pb = st_rule(l, X)
            _, ∂X, ∂w, ∂b, ∂r, _, _, _ = pb(Ȳ)

            # parameters
            fd_w = st_fd_grad(v -> st_loss(st_with(l; w = v), X, Ȳ), l.w)
            fd_b = st_fd_grad(v -> st_loss(st_with(l; b = v), X, Ȳ), l.b)
            fd_r = st_fd_grad(v -> st_loss(st_with(l; raw_a = v), X, Ȳ), l.raw_a)
            @test ∂w ≈ fd_w rtol = 1e-5 atol = 1e-7
            @test ∂b ≈ fd_b rtol = 1e-5 atol = 1e-7
            @test ∂r ≈ fd_r rtol = 1e-5 atol = 1e-7

            # input: finite differences of the layer applied to the symmetrized input
            fd_X = st_fd_grad(x -> st_loss(l, st_symb(x), Ȳ), X)
            @test ∂X ≈ fd_X rtol = 1e-5 atol = 1e-7

            # input: directional derivative along a random symmetric direction
            Δ = st_symb(randn(n, n, nb))
            h = 1e-6
            dd = (st_loss(l, X .+ h .* Δ, Ȳ) - st_loss(l, X .- h .* Δ, Ȳ)) / 2h
            @test sum(∂X .* Δ) ≈ dd rtol = 1e-5 atol = 1e-7
        end

        # strongly anisotropic inputs (large u), large slope w and large a
        Xbad = cat((Matrix(Diagonal([20.0, 2.0, 0.2, 0.02])) .+ 0.01 for _ in 1:2)...; dims = 3)
        Ȳb = randn(4, 4, 2)
        for dt in (true, false), (w, b, a) in ((1.5, -0.5, 0.3), (-2.0, 0.5, 1.2))
            l = st_layer(w, b, a; diag_target = dt)
            _, pb = st_rule(l, Xbad)
            _, ∂X, ∂w, ∂b, ∂r, _, _, _ = pb(Ȳb)
            @test ∂w ≈ st_fd_grad(v -> st_loss(st_with(l; w = v), Xbad, Ȳb), l.w) rtol = 1e-5 atol = 1e-7
            @test ∂b ≈ st_fd_grad(v -> st_loss(st_with(l; b = v), Xbad, Ȳb), l.b) rtol = 1e-5 atol = 1e-7
            @test ∂r ≈ st_fd_grad(v -> st_loss(st_with(l; raw_a = v), Xbad, Ȳb), l.raw_a) rtol = 1e-5 atol = 1e-7
            @test ∂X ≈ st_fd_grad(x -> st_loss(l, st_symb(x), Ȳb), Xbad) rtol = 1e-5 atol = 1e-7
        end

        # raw_a in the flat and linear regimes of softplus
        X = st_spd(Float64, n, nb)
        for raw in (-6.0, -1.0, 0.0, 3.0, 8.0)
            l = Stanh([0.4], [-0.3], [raw], 1e-3, false, false)
            _, pb = st_rule(l, X)
            _, _, _, _, ∂r, _, _, _ = pb(Ȳ)
            @test ∂r ≈ st_fd_grad(v -> st_loss(st_with(l; raw_a = v), X, Ȳ), l.raw_a) rtol = 1e-5 atol = 1e-8
        end

        # n = 1 edge case (u ≡ 0, so w has no effect: ∂w = 0)
        X1 = random_spd_batch(Float64, 1, 2)
        Ȳ1 = randn(1, 1, 2)
        for dt in (true, false)
            l = st_randlayer(; diag_target = dt)
            _, pb = st_rule(l, X1)
            _, ∂X1, ∂w1, ∂b1, ∂r1, _, _, _ = pb(Ȳ1)
            @test ∂w1[1] ≈ 0 atol = 1e-12
            @test ∂w1 ≈ st_fd_grad(v -> st_loss(st_with(l; w = v), X1, Ȳ1), l.w) rtol = 1e-5 atol = 1e-7
            @test ∂b1 ≈ st_fd_grad(v -> st_loss(st_with(l; b = v), X1, Ȳ1), l.b) rtol = 1e-5 atol = 1e-7
            @test ∂r1 ≈ st_fd_grad(v -> st_loss(st_with(l; raw_a = v), X1, Ȳ1), l.raw_a) rtol = 1e-5 atol = 1e-7
            @test ∂X1 ≈ st_fd_grad(x -> st_loss(l, st_symb(x), Ȳ1), X1) rtol = 1e-5 atol = 1e-7
        end
    end

    # ========================================================
    @testset "Backward pass: ChainRulesTestUtils" begin
        n, nb = 3, 2
        X = st_spd(Float64, n, nb)

        for dt in (true, false), threaded in (false, true)
            test_rrule(st_fwd_sym, X, [0.7], [-0.3], [0.2];
                       fkwargs = (a_min = 1e-3, diag_target = dt, threaded = threaded),
                       check_inferred = false, rtol = 1e-6, atol = 1e-6)
        end
    end

    # ========================================================
    @testset "Backward pass: Flux and Zygote gradients" begin
        n, nb = 4, 3
        X = st_spd(Float64, n, nb)

        for dt in (true, false), threaded in (false, true)
            l = st_randlayer(; diag_target = dt, threaded = threaded)
            Y = l(X)

            # reference: custom rule with Ȳ = 2Y  (loss = Σ Y²)
            _, pb = st_rule(l, X)
            _, ∂X, ∂w, ∂b, ∂r, _, _, _ = pb(2 .* Y)

            value, grads = Flux.withgradient(m -> sum(abs2, m(X)), l)
            g = grads[1]
            @test value ≈ sum(abs2, Y)
            @test g !== nothing
            @test g.w ≈ ∂w
            @test g.b ≈ ∂b
            @test g.raw_a ≈ ∂r
            @test length(g.w) == 1 && length(g.b) == 1 && length(g.raw_a) == 1

            # gradient with respect to the input through Zygote
            gX = Zygote.gradient(x -> sum(abs2, l(x)), X)[1]
            @test gX ≈ ∂X
        end

        # Float32 gradients keep their type and agree with Float64
        X32 = st_spd(Float32, 4, 2)
        Ȳ32 = randn(Float32, 4, 4, 2)
        for dt in (true, false)
            l32 = st_randlayer(Float32; diag_target = dt)
            l64 = Stanh(Float64.(l32.w), Float64.(l32.b), Float64.(l32.raw_a),
                        Float64(l32.a_min), dt, false)

            o32 = st_rule(l32, X32)[2](Ȳ32)
            @test eltype(o32[2]) == Float32
            for i in 3:5
                @test o32[i] isa Vector{Float32}
            end

            o64 = st_rule(l64, Float64.(X32))[2](Float64.(Ȳ32))
            @test o32[2] ≈ o64[2] rtol = 1e-3 atol = 1e-4
            for i in 3:5
                @test o32[i] ≈ o64[i] rtol = 1e-3 atol = 1e-4
            end
        end
    end

    # ========================================================
    @testset "Learning: gradient descent recovers a target gate" begin
        n, nb = 4, 12
        X = random_spd_batch(Float64, n, nb)

        for dt in (true, false)
            l_target = st_layer(1.5, -0.5, 0.6; diag_target = dt)
            Tg = l_target(X)

            l = Stanh(diag_target = dt)                 # default initialization
            loss(m) = sum(abs2, m(X) .- Tg) / sum(abs2, Tg)
            loss0 = loss(l)
            @test loss0 > 1e-6                          # the problem is not trivial

            # gradient descent with step-size backtracking: the loss never increases
            cur = loss0
            lr  = 1.0
            for _ in 1:150
                _, gr = Flux.withgradient(loss, l)
                g = gr[1]
                saved = (copy(l.w), copy(l.b), copy(l.raw_a))
                accepted = false
                for _ in 1:30
                    l.w     .= saved[1] .- lr .* g.w
                    l.b     .= saved[2] .- lr .* g.b
                    l.raw_a .= saved[3] .- lr .* g.raw_a
                    newl = loss(l)
                    if isfinite(newl) && newl <= cur
                        cur = newl
                        lr *= 1.5
                        accepted = true
                        break
                    end
                    lr /= 2
                end
                if !accepted                           # restore and stop
                    l.w .= saved[1]; l.b .= saved[2]; l.raw_a .= saved[3]
                    break
                end
            end

            @test cur ≤ loss0
            @test cur < 0.9 * loss0
            @test all(isfinite, l.w) && all(isfinite, l.b) && all(isfinite, l.raw_a)
            @test learnable(l).a ≥ l.a_min
            Yl = l(X)
            for k in 1:nb                              # still a valid layer: symmetric, positive diagonal
                @test issymmetric(Yl[:, :, k])
                @test all(diag(Yl[:, :, k]) .> 0)
            end
        end
    end

    # ========================================================
    @testset "Integration: Stanh followed by BiDMap" begin
        n, nb = 4, 3
        X = st_spd(Float64, n, nb)

        for dt in (true, false), threaded in (false, true)
            layers = (st_randlayer(; diag_target = dt, threaded = threaded),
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

            # Stanh gradients flow through BiDMap and match the stand-alone rule
            _, pb = st_rule(layers[1], X)
            _, _, ∂w, ∂b, ∂r, _, _, _ = pb(2 .* Y)         # BiDMap is identity, Ȳ = 2Y
            @test grads[1][1].w ≈ ∂w
            @test grads[1][1].b ≈ ∂b
            @test grads[1][1].raw_a ≈ ∂r
        end
    end

end