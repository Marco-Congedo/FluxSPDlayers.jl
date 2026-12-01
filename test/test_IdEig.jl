# ==============================================================
#   Test unit for IdEig
#   Y = X (identity layer: returns its input itself, no parameters)
#
#   Assumes (as in runtests.jl): Test, LinearAlgebra, Random, Flux, Zygote,
#   FluxSPDlayers are loaded; BiDMap is available;
#   `random_spd_batch(T, n, nb)` is defined.
#   IdEig has no custom rrule: the identity is differentiated natively.
# ==============================================================

@testset "IdEig" begin

    Random.seed!(1234)

    # ========================================================
    @testset "Constructors" begin
        l = IdEig()
        @test l isa IdEig
        @test l isa FluxSPDlayers.DomainInvariantLayer
        @test !l.threaded
        @test fieldnames(IdEig) == (:threaded,)

        @test IdEig(threaded = true).threaded

        # `type` and `threaded` are accepted for consistency but have no effect
        @test IdEig(type = Float32) == IdEig(type = Float64)
        @test IdEig(type = Float32, threaded = true).threaded

        # field constructor
        @test IdEig(true).threaded
        @test !IdEig(false).threaded
    end

    # ========================================================
    @testset "Metadata: dims, parameters, learnable, show" begin
        l = IdEig()
        @test dims(l) == "agnostic"
        @test parameters(l) == 0
        @test learnable(l) === nothing
        @test occursin("IdEig", sprint(show, l))
    end

    # ========================================================
    @testset "Forward pass" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        for threaded in (false, true)
            l = IdEig(threaded = threaded)
            Y = l(X)

            @test Y === X                       # the input itself, not a copy
            @test Y == X
            @test size(Y) == size(X)
            @test eltype(Y) == Float64
            for k in 1:nb
                @test issymmetric(Y[:, :, k])
                @test minimum(eigvals(Symmetric(Y[:, :, k]))) > 0
            end

            # idempotent, and insensitive to `threaded`
            @test l(l(X)) === X
        end
        @test IdEig(threaded = true)(X) === IdEig()(X)

        # type stability
        @test (@inferred IdEig()(X)) === X

        # Documented aliasing: modifying the output in place modifies the input
        Xc = copy(X)
        Y = IdEig()(X)
        Y[1, 1, 1] += 1.0
        @test X[1, 1, 1] == Xc[1, 1, 1] + 1.0
        @test X === Y

        # Any floating-point type; `type` argument does not matter
        X32 = random_spd_batch(Float32, 4, 2)
        for lay in (IdEig(), IdEig(type = Float64), IdEig(type = Float32))
            Y32 = lay(X32)
            @test Y32 === X32
            @test eltype(Y32) == Float32
        end

        # Any order, 1 × 1 matrices, a single matrix, an empty batch
        for m in (1, 3, 7)
            Xm = random_spd_batch(Float64, m, 2)
            @test IdEig()(Xm) === Xm
        end
        X1 = random_spd_batch(Float64, 4, 1)
        @test IdEig()(X1) === X1
        X0 = zeros(3, 3, 0)
        @test IdEig()(X0) === X0

        # Non-symmetric input is passed through untouched
        Xns = randn(n, n, nb)
        @test IdEig()(Xns) === Xns

        # Views are returned as they are
        Xbig = random_spd_batch(Float64, 4, 6)
        Xv = @view Xbig[:, :, 2:5]
        @test IdEig()(Xv) === Xv
        @test IdEig()(Xv) == Xbig[:, :, 2:5]
    end

    # ========================================================
    @testset "Backward pass" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)
        Ȳ = randn(n, n, nb)                     # deliberately NOT symmetric

        for threaded in (false, true)
            l = IdEig(threaded = threaded)

            # X̄ = Ȳ, through the pullback
            Y, back = Zygote.pullback(x -> l(x), X)
            @test Y === X
            X̄ = back(Ȳ)[1]
            @test X̄ ≈ Ȳ
            @test size(X̄) == size(X)

            # gradient of a linear functional of the output is the cotangent itself
            @test Zygote.gradient(x -> sum(Ȳ .* l(x)), X)[1] ≈ Ȳ
            @test Flux.withgradient(x -> sum(Ȳ .* l(x)), X)[2][1] ≈ Ȳ

            # L = Σ Y²  ⇒  X̄ = 2X
            value, grads = Flux.withgradient(x -> sum(abs2, l(x)), X)
            @test value ≈ sum(abs2, X)
            @test grads[1] ≈ 2 .* X
            @test Zygote.gradient(x -> sum(abs2, l(x)), X)[1] ≈ 2 .* X

            # the layer has nothing to learn: no gradient with respect to it
            v, gl = Flux.withgradient(m -> sum(abs2, m(X)), l)
            @test v ≈ sum(abs2, X)
            @test gl[1] === nothing ||
                  (gl[1] isa NamedTuple && all(isnothing, values(gl[1])))
        end

        # Float32 gradient keeps its type
        X32 = random_spd_batch(Float32, 4, 2)
        Ȳ32 = randn(Float32, 4, 4, 2)
        g32 = Zygote.gradient(x -> sum(Ȳ32 .* IdEig()(x)), X32)[1]
        @test eltype(g32) == Float32
        @test g32 ≈ Ȳ32
    end

    # ========================================================
    @testset "Integration: IdEig followed by BiDMap" begin
        n, nb = 4, 3
        X = random_spd_batch(Float64, n, nb)

        for threaded in (false, true)
            layers = (IdEig(threaded = threaded), BiDMap(n; threaded = threaded))
            f(m) = sum(abs2, m[2](m[1](X)))

            value, grads = Flux.withgradient(f, layers)
            Y = layers[2](layers[1](X))                     # both layers act as identity at init
            @test Y ≈ X
            @test value ≈ sum(abs2, X)

            # BiDMap gradient for L = Σ Y² (closed form, see BiDMap tests)
            gd = grads[1][2].d_raw
            g  = [2 * sum(abs2, X[k, :, :]) + 2 * sum(abs2, X[:, k, :]) for k in 1:n]
            @test gd ≈ g

            # the identity layer in front has no parameters
            @test grads[1][1] === nothing ||
                  (grads[1][1] isa NamedTuple && all(isnothing, values(grads[1][1])))

            # gradient reaching the input through both layers
            gX = Zygote.gradient(x -> sum(abs2, layers[2](layers[1](x))), X)[1]
            @test gX ≈ 2 .* X                                # BiDMap is identity at init
        end
    end

end