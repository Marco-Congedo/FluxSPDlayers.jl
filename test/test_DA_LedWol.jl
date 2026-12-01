using Test
using LinearAlgebra
using Random
using FluxSPDlayers

@testset "DA_LedWol" begin

    @testset "Constructor with common initialization" begin
        nd = 3
        init_α = 0.15
        l = DA_LedWol(nd; init_α)

        @test l isa DA_LedWol{Float64}
        @test l.ndomains == nd
        @test length(l.domains) == nd
        @test all(d -> d isa LedWol{Float64}, l.domains)

        # A scalar initialization is applied identically to every domain.
        reference = LedWol(
            type = Float64,
            diag_target = true,
            init_α = init_α,
            threaded = false,
        )
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Constructor with domain-specific initialization" begin
        nd = 3
        init_α = [0.10, 0.20, 0.30]
        diag_target = false

        l = DA_LedWol(nd; init_α, diag_target)

        @test l isa DA_LedWol{Float64}
        @test l.ndomains == nd
        @test length(l.domains) == nd
        @test all(d -> d isa LedWol{Float64}, l.domains)
        @test all(d -> d.diag_target == diag_target, l.domains)

        # Check each domain against a standalone LedWol with the same
        # initialization, without depending on LedWol's internal fields.
        for d in 1:nd
            reference = LedWol(
                type = Float64,
                diag_target = diag_target,
                init_α = init_α[d],
                threaded = false,
            )
            @test learnable(l.domains[d]) == learnable(reference)
        end
    end

    @testset "Keyword arguments and element type" begin
        init_α = [0.25, 0.40]
        diag_target = false

        l = DA_LedWol(
            2;
            type = Float32,
            diag_target,
            init_α,
            threaded = true,
        )

        @test all(d -> d isa LedWol{Float32}, l.domains)
        @test all(d -> d.diag_target == diag_target, l.domains)
        @test all(d -> d.threaded == true, l.domains)

        for d in 1:2
            reference = LedWol(
                type = Float32,
                diag_target = diag_target,
                init_α = Float32(init_α[d]),
                threaded = true,
            )
            @test learnable(l.domains[d]) == learnable(reference)
        end
    end

    @testset "Default keyword arguments" begin
        l = DA_LedWol(2)
        reference = LedWol(
            type = Float64,
            diag_target = true,
            init_α = 0.01,
            threaded = false,
        )

        @test all(d -> d.diag_target == true, l.domains)
        @test all(d -> d.threaded == false, l.domains)
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Independent domain components" begin
        l = DA_LedWol(3)

        @test l.domains[1] !== l.domains[2]
        @test l.domains[2] !== l.domains[3]
        @test l.domains[1] !== l.domains[3]

        # Where learnable parameters are stored in arrays, those arrays
        # must not be shared between domains. Scalar parameters need no
        # separate identity check because each domain owns a distinct layer.
        for (i, j) in ((1, 2), (2, 3), (1, 3))
            p_i = learnable(l.domains[i])
            p_j = learnable(l.domains[j])

            if p_i isa NamedTuple && p_j isa NamedTuple
                for name in keys(p_i)
                    if haskey(p_j, name) &&
                       p_i[name] isa AbstractArray &&
                       p_j[name] isa AbstractArray
                        @test p_i[name] !== p_j[name]
                    end
                end
            end
        end
    end

    @testset "Learnable values" begin
        l = DA_LedWol(2; init_α = [0.12, 0.28])

        @test learnable(l) == map(learnable, l.domains)
        @test length(learnable(l)) == 2
    end

    @testset "Forward pass delegates to the selected domain" begin
        l = DA_LedWol(
            2;
            init_α = [0.10, 0.25],
            diag_target = true,
        )

        n = 4
        batch_size = 3
        X = Array{Float64}(undef, n, n, batch_size)

        # Construct a batch of symmetric positive-definite matrices.
        for b in 1:batch_size
            A = randn(n, n)
            X[:, :, b] = A * A' + Matrix{Float64}(I, n, n)
        end

        for d in 1:l.ndomains
            Y = l(copy(X), d)
            Y_expected = l.domains[d](copy(X))

            @test size(Y) == size(X)
            @test eltype(Y) == Float64
            @test all(isfinite, Y)
            @test Y ≈ Y_expected
        end

        @test_throws ArgumentError l(copy(X), 0)
        @test_throws ArgumentError l(copy(X), l.ndomains + 1)
    end

    @testset "Invalid constructors and initialization values" begin
        @test_throws ArgumentError DA_LedWol(0)
        @test_throws ArgumentError DA_LedWol(-1)

        # The initialization vector must contain one value per domain.
        @test_throws ArgumentError DA_LedWol(2; init_α = [0.1])
        @test_throws ArgumentError DA_LedWol(2; init_α = [0.1, 0.2, 0.3])

        # The shrinkage intensity must lie strictly between zero and one.
        @test_throws ArgumentError DA_LedWol(2; init_α = 0.0)
        @test_throws ArgumentError DA_LedWol(2; init_α = -0.1)
        @test_throws ArgumentError DA_LedWol(2; init_α = 1.0)
        @test_throws ArgumentError DA_LedWol(2; init_α = 1.1)
        @test_throws ArgumentError DA_LedWol(2; init_α = [0.1, 1.0])
        @test_throws ArgumentError DA_LedWol(2; init_α = [0.1, 0.0])
    end
end
