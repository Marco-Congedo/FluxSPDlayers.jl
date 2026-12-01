# ==============================================================
#   Test unit for EqEig
#   Y = (tr(X)/‖X‖²) X, no learnable parameters
#
#   Assumes (as in runtests.jl): Test, LinearAlgebra, Random, Flux, Zygote,
#   FluxSPDlayers are loaded; ChainRulesCore is bound
#   (using ChainRulesCore: ChainRulesCore, ...); `test_rrule` is imported;
#   `eqeig_batch` is imported from FluxSPDlayers; BiDMap is available;
#   `random_spd_batch(T, n, nb)` is defined.
# ==============================================================

# ------------------------------------------------------------
# Helpers (prefixed `eq_` to avoid clashes with other test files)
# ------------------------------------------------------------

eq_spd(::Type{T}, n, nb) where {T} = random_spd_batch(T, n, nb)

# Central finite-difference gradient of a scalar function f at array x
function eq_fd_grad(f, x::AbstractArray{<:Real}; h = 1e-6)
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
eq_rule(X, threaded) = ChainRulesCore.rrule(eqeig_batch, X, threaded)

# Reference forward, per matrix, written independently of the layer
function eq_expected(X::AbstractArray{T,3}) where {T}
    Y = similar(X)
    for k in axes(X, 3)
        V = X[:, :, k]
        Y[:, :, k] = (tr(V) / sum(abs2, V)) .* V
    end
    return Y
end

# Orthogonal congruence U A Uᵀ slice-wise
function eq_conj(U, A::AbstractArray{<:Real,3})
    B = similar(A)
    for k in axes(A, 3)
        B[:, :, k] = U * A[:, :, k] * U'
    end
    return B
end

# Wrapper exposing only the differentiable argument; `threaded` is a keyword
# so that FiniteDifferences never has to perturb a Bool.
eq_fwd(X; threaded) = eqeig_batch(X, threaded)

function ChainRulesCore.rrule(::typeof(eq_fwd), X; threaded)
    Y, pb = ChainRulesCore.rrule(eqeig_batch, X, threaded)     # the real rule under test
    function eq_fwd_pullback(Ȳ)
        _, X̄, _ = pb(Ȳ)
        return ChainRulesCore.NoTangent(), X̄
    end
    return Y, eq_fwd_pullback
end

# ------------------------------------------------------------
# EqEig tests
# ------------------------------------------------------------

@testset "EqEig" begin

    Random.seed!(1234)

    # ========================================================
    @testset "Constructors" begin
        l = EqEig()
        @test l isa EqEig
        @test l isa FluxSPDlayers.DomainInvariantLayer
        @test !l.threaded
        @test fieldnames(EqEig) == (:threaded,)

        @test EqEig(threaded = true).threaded

        # `type` is accepted for consistency but has no effect
        @test EqEig(type = Float32) == EqEig(type = Float64)
        @test EqEig(type = Float32, threaded = true).threaded

        # field constructor
        @test EqEig(true).threaded
        @test !EqEig(false).threaded
    end

    # ========================================================
    @testset "Metadata: dims, parameters, learnable, show" begin
        l = EqEig()
        @test dims(l) == "agnostic"
        @test parameters(l) == 0
        @test learnable(l) === nothing
        @test occursin("EqEig", sprint(show, l))
    end

    # ========================================================
    @testset "Forward pass" begin
        n, nb = 4, 3
        X = eq_spd(Float64, n, nb)

        for threaded in (false, true)
            l = EqEig(threaded = threaded)
            Y = l(X)

            @test size(Y) == size(X)
            @test eltype(Y) == Float64
            @test all(isfinite, Y)
            @test Y ≈ eq_expected(X)

            # eqeig_batch and functor agree
            @test eqeig_batch(X, threaded) == Y

            # output symmetric and SPD
            for k in 1:nb
                Yk = Y[:, :, k]
                @test issymmetric(Yk)
                @test minimum(eigvals(Symmetric(Yk))) > 0
            end
        end

        # type stability (serial)
        @test (@inferred eqeig_batch(X, false)) ≈ eq_expected(X)

        # Input is not mutated, output does not alias input
        l = EqEig()
        Xc = copy(X)
        Y = l(X)
        @test X == Xc
        Y .= 0
        @test X == Xc

        Y = l(X)

        # Y = e X with e = tr(X)/‖X‖²; eigenvalues λ Σλ / Σλ²
        for k in 1:nb
            V = X[:, :, k]
            λ = eigvals(Symmetric(V))
            @test eigvals(Symmetric(Y[:, :, k])) ≈ λ .* sum(λ) ./ sum(abs2, λ)
            @test Y[:, :, k] ≈ (tr(V) / sum(abs2, V)) .* V
        end

        # Equalization: e minimizes ‖cX − I‖_F over the scalar c
        for k in 1:nb
            V = X[:, :, k]
            Yk = Y[:, :, k]
            @test sum(Yk .* (Yk .- Matrix(1.0I, n, n))) ≈ 0 atol = 1e-9   # first-order optimality
            for c in (0.5, 0.9, 1.0, 1.1, 2.0)
                @test norm(Yk - I) ≤ norm(c .* Yk - I) + 1e-12
            end
            @test norm(Yk - I) ≤ norm(V - I) + 1e-12
        end

        # Scale invariance: f(cX) = f(X)
        for c in (1e-6, 0.37, 3.7, 1e6)
            @test l(c .* X) ≈ Y
        end

        # Idempotence
        @test l(Y) ≈ Y

        # Orthogonal equivariance: f(U X Uᵀ) = U f(X) Uᵀ
        U = Matrix(qr(randn(n, n)).Q)
        @test l(eq_conj(U, X)) ≈ eq_conj(U, Y)

        # Special inputs: X = I → I ; X = cI → I (scale invariance) ; 1×1 → 1
        Xid = repeat(Matrix(1.0I, 3, 3), 1, 1, 2)
        @test l(Xid) ≈ Xid
        @test l(5.0 .* Xid) ≈ Xid
        X1 = random_spd_batch(Float64, 1, 4)
        @test all(≈(1), l(X1))

        # General (non-symmetric) input: the formula is applied entry-wise as written
        Xns = randn(n, n, nb) .+ 2 .* Matrix(1.0I, n, n)
        @test l(Xns) ≈ eq_expected(Xns)

        # threaded and serial agree exactly, also on a larger batch
        Xlarge = eq_spd(Float64, 5, 60)
        @test EqEig(threaded = true)(Xlarge) == EqEig()(Xlarge)

        # batch independence
        for k in 1:nb
            @test l(X[:, :, k:k])[:, :, 1] ≈ Y[:, :, k]
        end

        # domain-invariant & agnostic: any matrix order
        for m in (1, 3, 7)
            Xm = eq_spd(Float64, m, 2)
            @test l(Xm) ≈ eq_expected(Xm)
        end

        # empty batch
        @test size(EqEig()(zeros(3, 3, 0))) == (3, 3, 0)
        @test size(EqEig(threaded = true)(zeros(3, 3, 0))) == (3, 3, 0)

        # views (non-owning arrays) are accepted
        Xbig = eq_spd(Float64, 4, 6)
        Xv = @view Xbig[:, :, 2:5]
        for threaded in (false, true)
            @test EqEig(threaded = threaded)(Xv) ≈ eq_expected(Xbig[:, :, 2:5])
        end

        # Float32 keeps its type; `type` argument does not matter
        X32 = eq_spd(Float32, 4, 2)
        for lay in (EqEig(), EqEig(type = Float64), EqEig(threaded = true))
            Y32 = lay(X32)
            @test eltype(Y32) == Float32
            @test Y32 ≈ eq_expected(X32)
        end
        @test eltype(EqEig(type = Float32)(X)) == Float64            # follows the input
        @test Float64.(EqEig()(X32)) ≈ EqEig()(Float64.(X32)) rtol = 1e-5
    end

    # ========================================================
    @testset "Backward pass: formula (rrule by hand)" begin
        n, nb = 4, 3
        X = eq_spd(Float64, n, nb)
        Ȳ = randn(n, n, nb)                        # deliberately NOT symmetric

        for threaded in (false, true)
            Y, pb = eq_rule(X, threaded)
            @test Y ≈ EqEig(threaded = threaded)(X)

            out = pb(Ȳ)
            @test length(out) == 3
            @test out[1] isa ChainRulesCore.NoTangent
            @test out[3] isa ChainRulesCore.NoTangent
            X̄ = out[2]
            @test size(X̄) == size(X)
            @test eltype(X̄) == Float64

            # X̄ = e Ȳ + t I − 2 e t X, with t = ⟨Ȳ, X⟩ / q
            for k in 1:nb
                V = X[:, :, k]
                q = sum(abs2, V)
                e = tr(V) / q
                t = sum(Ȳ[:, :, k] .* V) / q
                @test X̄[:, :, k] ≈ e .* Ȳ[:, :, k] + t * I - 2e * t .* V

                # scale invariance ⇒ the gradient is orthogonal to X
                @test isapprox(sum(X̄[:, :, k] .* V), 0;
                               atol = 1e-9 * (norm(X̄[:, :, k]) * norm(V) + 1))
            end

            # thunked cotangent accepted
            @test pb(ChainRulesCore.@thunk(Ȳ))[2] ≈ X̄
        end

        # threaded and serial pullbacks agree exactly
        _, pbs = eq_rule(X, false)
        _, pbt = eq_rule(X, true)
        @test pbt(Ȳ)[2] == pbs(Ȳ)[2]

        # degree −1 homogeneity: X̄(cX) = X̄(X)/c
        c = 2.5
        @test eq_rule(c .* X, false)[2](Ȳ)[2] ≈ pbs(Ȳ)[2] ./ c

        # orthogonal equivariance of the gradient
        U = Matrix(qr(randn(n, n)).Q)
        X̄ = pbs(Ȳ)[2]
        @test eq_rule(eq_conj(U, X), false)[2](eq_conj(U, Ȳ))[2] ≈ eq_conj(U, X̄)

        # views
        Xbig = eq_spd(Float64, 4, 6)
        Xv = @view Xbig[:, :, 2:5]
        Ȳv = randn(4, 4, 4)
        _, pbref = eq_rule(Xbig[:, :, 2:5], false)
        for threaded in (false, true)
            _, pbv = eq_rule(Xv, threaded)
            @test pbv(Ȳv)[2] ≈ pbref(Ȳv)[2]
        end

        # empty batch
        _, pb0 = eq_rule(zeros(3, 3, 0), false)
        @test size(pb0(zeros(3, 3, 0))[2]) == (3, 3, 0)
    end

    # ========================================================
    @testset "Backward pass: finite differences" begin
        n, nb = 4, 3
        Ȳ = randn(n, n, nb)

        for threaded in (false, true)
            l = EqEig(threaded = threaded)

            # SPD input
            X = eq_spd(Float64, n, nb)
            _, pb = eq_rule(X, threaded)
            fd = eq_fd_grad(x -> sum(Ȳ .* l(x)), X)
            @test pb(Ȳ)[2] ≈ fd rtol = 1e-5 atol = 1e-7

            # general (non-symmetric) input: the layer uses all entries as written,
            # so the gradient needs no symmetrization
            Xns = randn(n, n, nb) .+ 2 .* Matrix(1.0I, n, n)
            _, pbn = eq_rule(Xns, threaded)
            fdn = eq_fd_grad(x -> sum(Ȳ .* l(x)), Xns)
            @test pbn(Ȳ)[2] ≈ fdn rtol = 1e-5 atol = 1e-7
        end

        # n = 1 edge case
        X1 = random_spd_batch(Float64, 1, 2)
        Ȳ1 = randn(1, 1, 2)
        _, pb1 = eq_rule(X1, false)
        fd1 = eq_fd_grad(x -> sum(Ȳ1 .* EqEig()(x)), X1)
        @test pb1(Ȳ1)[2] ≈ fd1 rtol = 1e-5 atol = 1e-7
    end

    # ========================================================
    @testset "Backward pass: ChainRulesTestUtils" begin
        n, nb = 3, 2
        X = eq_spd(Float64, n, nb)

        for threaded in (false, true)
            test_rrule(eq_fwd, X;
                       fkwargs = (threaded = threaded,),
                       check_inferred = false, rtol = 1e-6, atol = 1e-6)
        end
    end

    # ========================================================
    @testset "Backward pass: Flux and Zygote gradients" begin
        n, nb = 4, 3
        X = eq_spd(Float64, n, nb)

        # L = Σ‖Y‖² = Σ tr(X)²/‖X‖²  ⇒  X̄_k = 2 e_k I − 2 e_k² X_k
        es  = [tr(X[:, :, k]) / sum(abs2, X[:, :, k]) for k in 1:nb]
        Xexp = similar(X)
        for k in 1:nb
            Xexp[:, :, k] = 2 * es[k] * Matrix(1.0I, n, n) - 2 * es[k]^2 * X[:, :, k]
        end
        Lval = sum(tr(X[:, :, k])^2 / sum(abs2, X[:, :, k]) for k in 1:nb)

        for threaded in (false, true)
            l = EqEig(threaded = threaded)

            value, grads = Flux.withgradient(x -> sum(abs2, l(x)), X)
            @test value ≈ Lval
            @test grads[1] !== nothing
            @test size(grads[1]) == size(X)
            @test grads[1] ≈ Xexp

            gz = Zygote.gradient(x -> sum(abs2, l(x)), X)[1]
            @test gz ≈ Xexp

            # the layer has nothing to learn: no gradient with respect to it
            v, gl = Flux.withgradient(m -> sum(abs2, m(X)), l)
            @test v ≈ Lval
            @test gl[1] === nothing ||
                  (gl[1] isa NamedTuple && all(isnothing, values(gl[1])))
        end

        # Float32 gradient keeps its type and agrees with Float64
        X32 = eq_spd(Float32, 4, 2)
        Ȳ32 = randn(Float32, 4, 4, 2)
        for threaded in (false, true)
            _, pb32 = eq_rule(X32, threaded)
            X̄32 = pb32(Ȳ32)[2]
            @test eltype(X̄32) == Float32
            _, pb64 = eq_rule(Float64.(X32), threaded)
            @test X̄32 ≈ pb64(Float64.(Ȳ32))[2] rtol = 1e-3 atol = 1e-4
        end
    end

    # ========================================================
    @testset "Integration: EqEig followed by BiDMap" begin
        n, nb = 4, 3
        X = eq_spd(Float64, n, nb)

        for threaded in (false, true)
            layers = (EqEig(threaded = threaded), BiDMap(n; threaded = threaded))
            f(m) = sum(abs2, m[2](m[1](X)))

            value, grads = Flux.withgradient(f, layers)
            Y = layers[2](layers[1](X))                     # BiDMap is identity at init
            @test Y ≈ eq_expected(X)
            @test value ≈ sum(abs2, Y)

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