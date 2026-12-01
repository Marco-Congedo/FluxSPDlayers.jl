using Test
using LinearAlgebra
using Random
using FluxSPDlayers

# Deterministic batches of symmetric positive-definite matrices.
function _da_stanh_spd_batch(::Type{T}, n::Int, batch_size::Int; seed::Int = 2468) where {T<:AbstractFloat}
    rng = MersenneTwister(seed)
    X = Array{T}(undef, n, n, batch_size)
    Iₙ = Matrix{T}(I, n, n)

    for k in 1:batch_size
        A = randn(rng, T, n, n)
        X[:, :, k] = A * transpose(A) + Iₙ
    end

    return X
end

@testset "DA_Stanh" begin

    @testset "Constructor with common initialization" begin
        nd = 3
        init_α = 0.17
        init_a = 0.65
        a_min = 0.025
        diag_target = true

        l = DA_Stanh(
            nd;
            init_α,
            init_a,
            a_min,
            diag_target,
        )

        @test l isa DA_Stanh{Float64}
        @test l.ndomains == nd
        @test length(l.domains) == nd
        @test all(d -> d isa Stanh{Float64}, l.domains)

        # Scalar initializations and common options are passed to every domain.
        @test all(d -> d.diag_target == diag_target, l.domains)
        @test all(d -> d.a_min == Float64(a_min), l.domains)
        @test all(d -> d.threaded == false, l.domains)

        reference = Stanh(;
            type = Float64,
            diag_target,
            init_α,
            init_a,
            a_min,
            threaded = false,
        )
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Constructor with domain-specific initialization" begin
        nd = 3
        init_α = [0.08, 0.23, 0.61]
        init_a = [0.18, 0.42, 0.90]
        a_min = 0.015
        diag_target = false

        l = DA_Stanh(
            nd;
            init_α,
            init_a,
            a_min,
            diag_target,
        )

        @test l isa DA_Stanh{Float64}
        @test l.ndomains == nd
        @test length(l.domains) == nd
        @test all(d -> d isa Stanh{Float64}, l.domains)
        @test all(d -> d.diag_target == diag_target, l.domains)
        @test all(d -> d.a_min == Float64(a_min), l.domains)

        # Compare every component with a standalone Stanh initialized in
        # exactly the same way.
        for d in 1:nd
            reference = Stanh(;
                type = Float64,
                diag_target,
                init_α = init_α[d],
                init_a = init_a[d],
                a_min,
                threaded = false,
            )
            @test learnable(l.domains[d]) == learnable(reference)
        end

        # Domain-specific initializations must actually be reflected in
        # the learnable parameters.
        @test [inv(1 + exp(-learnable(d).b)) for d in l.domains] ≈ init_α
        @test [learnable(d).a for d in l.domains] ≈ init_a
    end

    @testset "Mixed scalar and domain-specific initialization" begin
        l_alpha_vector = DA_Stanh(
            2;
            init_α = [0.12, 0.31],
            init_a = 0.55,
        )
        @test [inv(1 + exp(-learnable(d).b)) for d in l_alpha_vector.domains] ≈ [0.12, 0.31]
        @test [learnable(d).a for d in l_alpha_vector.domains] ≈ [0.55, 0.55]

        l_a_vector = DA_Stanh(
            2;
            init_α = 0.24,
            init_a = [0.35, 0.8],
        )
        @test [inv(1 + exp(-learnable(d).b)) for d in l_a_vector.domains] ≈ [0.24, 0.24]
        @test [learnable(d).a for d in l_a_vector.domains] ≈ [0.35, 0.8]
    end

    @testset "Keyword arguments and element type" begin
        init_α = [0.14, 0.37]
        init_a = [0.32, 0.75]
        a_min = 0.02
        diag_target = true

        l = DA_Stanh(
            2;
            type = Float32,
            diag_target,
            init_α,
            init_a,
            a_min,
            threaded = true,
        )

        @test l isa DA_Stanh{Float32}
        @test all(d -> d isa Stanh{Float32}, l.domains)
        @test all(d -> eltype(d.w) == Float32, l.domains)
        @test all(d -> eltype(d.b) == Float32, l.domains)
        @test all(d -> eltype(d.raw_a) == Float32, l.domains)
        @test all(d -> d.a_min === Float32(a_min), l.domains)
        @test all(d -> d.diag_target == diag_target, l.domains)
        @test all(d -> d.threaded == true, l.domains)

        for d in 1:2
            reference = Stanh(;
                type = Float32,
                diag_target,
                init_α = Float32(init_α[d]),
                init_a = Float32(init_a[d]),
                a_min = Float32(a_min),
                threaded = true,
            )
            @test learnable(l.domains[d]) == learnable(reference)
        end
    end

    @testset "Default keyword arguments" begin
        l = DA_Stanh(2)
        reference = Stanh(;
            type = Float64,
            diag_target = false,
            init_α = 0.01,
            init_a = 0.1,
            a_min = 1e-3,
            threaded = false,
        )

        @test all(d -> d.diag_target == false, l.domains)
        @test all(d -> d.a_min == 1e-3, l.domains)
        @test all(d -> d.threaded == false, l.domains)
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Independent domain components and parameter storage" begin
        l = DA_Stanh(3)

        @test l.domains[1] !== l.domains[2]
        @test l.domains[2] !== l.domains[3]
        @test l.domains[1] !== l.domains[3]

        # Each Stanh owns distinct mutable parameter vectors.
        for (i, j) in ((1, 2), (2, 3), (1, 3))
            @test l.domains[i].w !== l.domains[j].w
            @test l.domains[i].b !== l.domains[j].b
            @test l.domains[i].raw_a !== l.domains[j].raw_a
        end

        # Mutating one domain's parameters must not affect another domain.
        w₂ = l.domains[2].w[1]
        b₂ = l.domains[2].b[1]
        raw_a₂ = l.domains[2].raw_a[1]

        l.domains[1].w[1] = 0.7
        l.domains[1].b[1] = -0.4
        l.domains[1].raw_a[1] = 0.3

        @test l.domains[2].w[1] == w₂
        @test l.domains[2].b[1] == b₂
        @test l.domains[2].raw_a[1] == raw_a₂
    end

    @testset "Learnable values" begin
        init_α = [0.11, 0.29]
        init_a = [0.25, 0.8]
        l = DA_Stanh(2; init_α, init_a, a_min = 0.01)

        @test learnable(l) == map(learnable, l.domains)
        @test length(learnable(l)) == 2

        for d in 1:2
            p = learnable(l.domains[d])
            @test keys(p) == (:w, :b, :a)
            @test p.w == 0.0
            @test inv(1 + exp(-p.b)) ≈ init_α[d] rtol = 2e-12
            @test p.a ≈ init_a[d] rtol = 2e-12
            @test p.a > l.domains[d].a_min
            @test parameters(l.domains[d]) == 3
        end
    end

    @testset "Forward pass delegates to the selected domain" begin
        X = _da_stanh_spd_batch(Float64, 4, 3)
        X_before = copy(X)

        for diag_target in (false, true)
            l = DA_Stanh(
                2;
                diag_target,
                init_α = [0.12, 0.48],
                init_a = [0.3, 0.85],
                a_min = 0.01,
            )

            # Make the shrinkage gate input-dependent in each domain.
            l.domains[1].w[1] = 0.65
            l.domains[1].b[1] = -0.3
            l.domains[2].w[1] = 1.1
            l.domains[2].b[1] = -0.1

            outputs = Vector{Array{Float64,3}}(undef, l.ndomains)

            for d in 1:l.ndomains
                Y = l(copy(X), d)
                Y_expected = l.domains[d](copy(X))
                outputs[d] = Y

                @test size(Y) == size(X)
                @test eltype(Y) == Float64
                @test all(isfinite, Y)
                @test Y ≈ Y_expected rtol = 2e-12 atol = 2e-12

                for k in axes(Y, 3)
                    Yk = @view Y[:, :, k]
                    @test Yk ≈ transpose(Yk) atol = 2e-12
                    @test all(diag(Yk) .> 0)

                    a = learnable(l.domains[d]).a
                    @test all(abs.(Yk) .<= inv(a) + 10eps(Float64))
                end
            end

            # The deliberately different domain parameters should lead to
            # different outputs for this non-isotropic batch.
            @test !isapprox(outputs[1], outputs[2]; rtol = 1e-10, atol = 1e-12)

            @test_throws ArgumentError l(copy(X), 0)
            @test_throws ArgumentError l(copy(X), l.ndomains + 1)
        end

        # The container and component calls must not mutate their input.
        @test X == X_before
    end

    @testset "Forward pass with Float32" begin
        X = _da_stanh_spd_batch(Float32, 3, 2)
        l = DA_Stanh(
            2;
            type = Float32,
            init_α = [0.15, 0.4],
            init_a = [0.25, 0.6],
            a_min = 0.01,
            diag_target = true,
        )

        for d in 1:2
            Y = l(copy(X), d)
            @test size(Y) == size(X)
            @test eltype(Y) == Float32
            @test all(isfinite, Y)
            @test Y ≈ l.domains[d](copy(X)) rtol = 2f-6 atol = 2f-6
        end
    end

    @testset "Threaded and non-threaded execution agree" begin
        X = _da_stanh_spd_batch(Float64, 4, 5)

        l_serial = DA_Stanh(
            2;
            init_α = [0.13, 0.31],
            init_a = [0.3, 0.7],
            a_min = 0.01,
            diag_target = false,
            threaded = false,
        )
        l_threaded = DA_Stanh(
            2;
            init_α = [0.13, 0.31],
            init_a = [0.3, 0.7],
            a_min = 0.01,
            diag_target = false,
            threaded = true,
        )

        # Use identical, nontrivial learnable parameters in both containers.
        for d in 1:2
            l_serial.domains[d].w[1] = 0.8 + 0.2 * d
            l_serial.domains[d].b[1] = -0.25 + 0.1 * d
            l_serial.domains[d].raw_a[1] = 0.15 + 0.05 * d

            l_threaded.domains[d].w[1] = l_serial.domains[d].w[1]
            l_threaded.domains[d].b[1] = l_serial.domains[d].b[1]
            l_threaded.domains[d].raw_a[1] = l_serial.domains[d].raw_a[1]
        end

        for d in 1:2
            @test l_threaded(copy(X), d) ≈ l_serial(copy(X), d) rtol = 2e-12 atol = 2e-12
        end
    end

    @testset "Invalid constructors and initialization values" begin
        @test_throws ArgumentError DA_Stanh(0)
        @test_throws ArgumentError DA_Stanh(-1)

        # Initialization vectors must have exactly one value per domain.
        @test_throws ArgumentError DA_Stanh(2; init_α = [0.1])
        @test_throws ArgumentError DA_Stanh(2; init_α = [0.1, 0.2, 0.3])
        @test_throws ArgumentError DA_Stanh(2; init_a = [0.2])
        @test_throws ArgumentError DA_Stanh(2; init_a = [0.2, 0.3, 0.4])

        # The shrinkage intensity must lie strictly between zero and one.
        @test_throws ArgumentError DA_Stanh(2; init_α = 0.0)
        @test_throws ArgumentError DA_Stanh(2; init_α = -0.1)
        @test_throws ArgumentError DA_Stanh(2; init_α = 1.0)
        @test_throws ArgumentError DA_Stanh(2; init_α = 1.1)
        @test_throws ArgumentError DA_Stanh(2; init_α = [0.1, 1.0])
        @test_throws ArgumentError DA_Stanh(2; init_α = [0.1, 0.0])

        # Every initial tanh slope must exceed the common positive lower bound.
        @test_throws ArgumentError DA_Stanh(2; init_a = 1e-3, a_min = 1e-3)
        @test_throws ArgumentError DA_Stanh(2; init_a = 0.0, a_min = 1e-3)
        @test_throws ArgumentError DA_Stanh(2; init_a = [0.2, 0.01], a_min = 0.02)
        @test_throws ArgumentError DA_Stanh(2; init_a = [0.2, 0.0], a_min = 0.02)

        # a_min must be strictly positive.
        @test_throws ArgumentError DA_Stanh(2; a_min = 0.0)
        @test_throws ArgumentError DA_Stanh(2; a_min = -1e-3)
    end
end
