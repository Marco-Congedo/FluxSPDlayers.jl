# ==============================================================
#   Test unit for CoshAct
#   Y = cosh ∘ X  (element-wise / Hadamard), no learnable parameters
#
#   Assumes (as in runtests.jl): Test, LinearAlgebra, Random, Flux, Zygote,
#   FluxSPDlayers are loaded; ChainRulesCore is bound
#   (using ChainRulesCore: ChainRulesCore, ...); `test_rrule` is imported;
#   `coshact_batch` is imported from FluxSPDlayers; BiDMap is available;
#   `random_spd_batch(T, n, nb)` is defined.
# ==============================================================

# ------------------------------------------------------------
# Helpers (prefixed `ch_` to avoid clashes with other test files)
# ------------------------------------------------------------

# SPD batch with moderate entries (cosh grows exponentially)
ch_spd(::Type{T}, n, nb; scale = 0.15) where {T} =
    T(scale) .* random_spd_batch(T, n, nb)

# Central finite-difference gradient of a scalar function f at array x
function ch_fd_grad(f, x::AbstractArray{<:Real}; h = 1e-6)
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
ch_rule(X, threaded) = ChainRulesCore.rrule(coshact_batch, X, threaded)

# Wrapper exposing only the differentiable argument; `threaded` is a keyword
# so that FiniteDifferences never has to perturb a Bool.
ch_cosh_fwd(X; threaded) = coshact_batch(X, threaded)

function ChainRulesCore.rrule(::typeof(ch_cosh_fwd), X; threaded)
    Y, pb = ChainRulesCore.rrule(coshact_batch, X, threaded)   # the real rule under test
    function ch_cosh_fwd_pullback(Ȳ)
        _, X̄, _ = pb(Ȳ)
        return ChainRulesCore.NoTangent(), X̄
    end
    return Y, ch_cosh_fwd_pullback
end

# ------------------------------------------------------------
# CoshAct tests
# ------------------------------------------------------------

@testset "CoshAct" begin

    Random.seed!(1234)

    # ========================================================
    @testset "Constructors" begin
        l = CoshAct()
        @test l isa CoshAct
        @test l isa FluxSPDlayers.DomainInvariantLayer
        @test !l.threaded
        @test fieldnames(CoshAct) == (:threaded,)

        @test CoshAct(threaded = true).threaded

        # `type` is accepted for consistency but has no effect
        @test CoshAct(type = Float32) == CoshAct(type = Float64)
        @test CoshAct(type = Float32, threaded = true).threaded

        # field constructor
        @test CoshAct(true).threaded
        @test !CoshAct(false).threaded
    end

    # ========================================================
    @testset "Metadata: dims, parameters, learnable, show" begin
        l = CoshAct()
        @test dims(l) == "agnostic"
        @test parameters(l) == 0
        @test learnable(l) === nothing

        s = sprint(show, l)
        @test occursin("CoshAct", s)
    end

    # ========================================================
    @testset "Forward pass" begin
        n, nb = 4, 3
        X = ch_spd(Float64, n, nb)

        for threaded in (false, true)
            l = CoshAct(threaded = threaded)
            Y = l(X)

            @test size(Y) == size(X)
            @test eltype(Y) == Float64
            @test Y ≈ cosh.(X)
            @test all(isfinite, Y)
            @test all(≥(1), Y)                         # cosh ≥ 1 element-wise

            # coshact_batch and functor agree
            @test coshact_batch(X, threaded) == Y

            # output symmetric and SPD (Schur product theorem)
            for k in 1:nb
                Yk = Y[:, :, k]
                @test issymmetric(Yk)
                @test minimum(eigvals(Symmetric(Yk))) > 0
                # Y − J is also PSD: Σ_{k≥1} X^{∘2k}/(2k)!
                @test minimum(eigvals(Symmetric(Yk .- 1))) > -1e-10
            end
        end

        # type stability (serial)
        @test (@inferred coshact_batch(X, false)) ≈ cosh.(X)

        # Input is not mutated, output does not alias input
        l = CoshAct()
        Xc = copy(X)
        Y = l(X)
        @test X == Xc
        Y .= 0
        @test X == Xc

        # Special inputs
        @test CoshAct()(zeros(3, 3, 2)) == ones(3, 3, 2)              # cosh(0) = 1 → J
        Xid = repeat(Matrix(1.0I, 3, 3), 1, 1, 2)
        Yid = CoshAct()(Xid)
        @test Yid ≈ repeat((cosh(1.0) - 1) .* Matrix(1.0I, 3, 3) .+ 1, 1, 1, 2)
        @test minimum(eigvals(Symmetric(Yid[:, :, 1]))) > 0

        # even function: Y(−X) = Y(X)
        Xs = randn(n, n, nb)
        @test l(-Xs) ≈ l(Xs)

        # power-series representation Y = J + X^{∘2}/2! + X^{∘4}/4! + …
        Xsm = ch_spd(Float64, n, nb; scale = 0.05)
        series = sum(Xsm .^ (2k) ./ factorial(2k) for k in 0:6)
        @test l(Xsm) ≈ series

        # element-wise: acts on any array entries, no symmetrization or reordering
        Xns = 0.5 .* randn(n, n, nb)
        @test l(Xns) ≈ cosh.(Xns)

        # threaded and serial agree exactly, also on a larger batch
        Xlarge = ch_spd(Float64, 5, 60)
        @test CoshAct(threaded = true)(Xlarge) == CoshAct()(Xlarge)

        # batch independence
        Y = l(X)
        for k in 1:nb
            @test l(X[:, :, k:k])[:, :, 1] ≈ Y[:, :, k]
        end

        # domain-agnostic: any matrix order, including 1 × 1
        for m in (1, 3, 7)
            Xm = ch_spd(Float64, m, 2)
            @test l(Xm) ≈ cosh.(Xm)
        end

        # empty batch
        @test size(CoshAct()(zeros(3, 3, 0))) == (3, 3, 0)
        @test size(CoshAct(threaded = true)(zeros(3, 3, 0))) == (3, 3, 0)

        # views (non-owning arrays) are accepted
        Xbig = ch_spd(Float64, 4, 6)
        Xv = @view Xbig[:, :, 2:5]
        for threaded in (false, true)
            @test CoshAct(threaded = threaded)(Xv) ≈ cosh.(Xbig[:, :, 2:5])
        end

        # Float32 keeps its type; `type` argument does not matter
        X32 = ch_spd(Float32, 4, 2)
        for lay in (CoshAct(), CoshAct(type = Float64), CoshAct(threaded = true))
            Y32 = lay(X32)
            @test eltype(Y32) == Float32
            @test Y32 ≈ cosh.(X32)
        end
        @test eltype(CoshAct(type = Float32)(X)) == Float64          # follows the input
        @test Float64.(CoshAct()(X32)) ≈ CoshAct()(Float64.(X32)) rtol = 1e-5
    end

    # ========================================================
    @testset "Forward pass: overflow (documented)" begin
        # cosh overflows for |x| ≳ 710 (Float64) and ≳ 89 (Float32)
        for threaded in (false, true)
            l = CoshAct(threaded = threaded)

            Xok = fill(700.0, 2, 2, 1)
            @test all(isfinite, l(Xok))
            @test all(isinf, l(fill(720.0, 2, 2, 1)))
            @test all(isinf, l(fill(-720.0, 2, 2, 1)))               # even function

            @test all(isfinite, l(fill(80f0, 2, 2, 1)))
            @test all(isinf, l(fill(100f0, 2, 2, 1)))
        end
    end

    # ========================================================
    @testset "Backward pass: formula (rrule by hand)" begin
        n, nb = 4, 3
        X = ch_spd(Float64, n, nb)
        Ȳ = randn(n, n, nb)                       # deliberately NOT symmetric

        for threaded in (false, true)
            Y, pb = ch_rule(X, threaded)
            @test Y ≈ CoshAct(threaded = threaded)(X)

            out = pb(Ȳ)
            @test length(out) == 3
            @test out[1] isa ChainRulesCore.NoTangent
            @test out[3] isa ChainRulesCore.NoTangent
            @test size(out[2]) == size(X)
            @test eltype(out[2]) == Float64
            @test out[2] ≈ Ȳ .* sinh.(X)           # X̄ = Ȳ ⊙ sinh ∘ X

            # thunked cotangent accepted
            @test pb(ChainRulesCore.@thunk(Ȳ))[2] ≈ out[2]
        end

        # threaded and serial pullbacks agree exactly
        _, pbs = ch_rule(X, false)
        _, pbt = ch_rule(X, true)
        @test pbt(Ȳ)[2] == pbs(Ȳ)[2]

        # sinh is odd: the gradient is odd in X
        @test ch_rule(-X, false)[2](Ȳ)[2] ≈ -(Ȳ .* sinh.(X))

        # views
        Xbig = ch_spd(Float64, 4, 6)
        Xv = @view Xbig[:, :, 2:5]
        Ȳv = randn(4, 4, 4)
        for threaded in (false, true)
            _, pbv = ch_rule(Xv, threaded)
            @test pbv(Ȳv)[2] ≈ Ȳv .* sinh.(Xbig[:, :, 2:5])
        end

        # empty batch
        _, pb0 = ch_rule(zeros(3, 3, 0), false)
        @test size(pb0(zeros(3, 3, 0))[2]) == (3, 3, 0)
    end

    # ========================================================
    @testset "Backward pass: finite differences" begin
        n, nb = 4, 3
        Ȳ = randn(n, n, nb)

        for threaded in (false, true)
            l = CoshAct(threaded = threaded)

            # SPD input
            X = ch_spd(Float64, n, nb)
            _, pb = ch_rule(X, threaded)
            fd = ch_fd_grad(x -> sum(Ȳ .* l(x)), X)
            @test pb(Ȳ)[2] ≈ fd rtol = 1e-6 atol = 1e-8

            # general (non-symmetric) input: the layer is element-wise, so the
            # gradient is element-wise too (no symmetrization)
            Xns = 0.5 .* randn(n, n, nb)
            _, pbn = ch_rule(Xns, threaded)
            fdn = ch_fd_grad(x -> sum(Ȳ .* l(x)), Xns)
            @test pbn(Ȳ)[2] ≈ fdn rtol = 1e-6 atol = 1e-8
        end
    end

    # ========================================================
    @testset "Backward pass: ChainRulesTestUtils" begin
        n, nb = 3, 2
        X = ch_spd(Float64, n, nb)

        for threaded in (false, true)
            test_rrule(ch_cosh_fwd, X;
                       fkwargs = (threaded = threaded,),
                       check_inferred = false, rtol = 1e-6, atol = 1e-6)
        end
    end

    # ========================================================
    @testset "Backward pass: Flux and Zygote gradients" begin
        n, nb = 4, 3
        X = ch_spd(Float64, n, nb)

        for threaded in (false, true)
            l = CoshAct(threaded = threaded)

            # L = Σ Y², Ȳ = 2Y  ⇒  X̄ = 2 cosh(X) sinh(X) = sinh(2X)
            expected = sinh.(2 .* X)

            value, grads = Flux.withgradient(x -> sum(abs2, l(x)), X)
            @test value ≈ sum(abs2, cosh.(X))
            @test grads[1] !== nothing
            @test size(grads[1]) == size(X)
            @test grads[1] ≈ expected

            gz = Zygote.gradient(x -> sum(abs2, l(x)), X)[1]
            @test gz ≈ expected

            # the layer has nothing to learn: no gradient with respect to it
            v, gl = Flux.withgradient(m -> sum(abs2, m(X)), l)
            @test v ≈ sum(abs2, cosh.(X))
            @test gl[1] === nothing ||
                  (gl[1] isa NamedTuple && all(isnothing, values(gl[1])))
        end

        # Float32 gradient keeps its type
        X32 = ch_spd(Float32, 4, 2)
        Ȳ32 = randn(Float32, 4, 4, 2)
        for threaded in (false, true)
            _, pb = ch_rule(X32, threaded)
            X̄32 = pb(Ȳ32)[2]
            @test eltype(X̄32) == Float32
            @test X̄32 ≈ Ȳ32 .* sinh.(X32)
        end
    end

    # ========================================================
    @testset "Integration: CoshAct followed by BiDMap" begin
        n, nb = 4, 3
        X = ch_spd(Float64, n, nb)

        for threaded in (false, true)
            layers = (CoshAct(threaded = threaded), BiDMap(n; threaded = threaded))
            f(m) = sum(abs2, m[2](m[1](X)))

            value, grads = Flux.withgradient(f, layers)
            Y = layers[2](layers[1](X))                     # BiDMap is identity at init
            @test value ≈ sum(abs2, Y)
            @test Y ≈ cosh.(X)

            # BiDMap gradient for L = Σ Y² (closed form, see BiDMap tests)
            gd = grads[1][2].d_raw
            g  = [2 * sum(abs2, Y[k, :, :]) + 2 * sum(abs2, Y[:, k, :]) for k in 1:n]
            @test gd ≈ g

            # the layer in front of BiDMap has no parameters
            @test grads[1][1] === nothing ||
                  (grads[1][1] isa NamedTuple && all(isnothing, values(grads[1][1])))
        end
    end

end