using Test
using LinearAlgebra
using Random
using FluxSPDlayers

@testset "DA_NorScal" begin

    @testset "Constructor with common configuration" begin
        nd = 3
        curvature = 4.5
        c_min = 1e-3

        l = DA_NorScal(nd; curvature, c_min)

        @test l isa DA_NorScal{Float64}
        @test l.ndomains == nd
        @test length(l.domains) == nd
        @test all(d -> d isa NorScal{Float64}, l.domains)

        # The common configuration is passed to every domain.
        @test all(d -> d.curvature == Float64(curvature), l.domains)
        @test all(d -> d.c_min == Float64(c_min), l.domains)
        @test all(d -> d.threaded == false, l.domains)

        # Every domain starts at c = 1, as does a standalone NorScal.
        reference = NorScal(
            type = Float64,
            curvature = curvature,
            c_min = c_min,
            threaded = false,
        )
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Keyword arguments and element type" begin
        curvature = 3.25
        c_min = 2e-3

        l = DA_NorScal(
            2;
            type = Float32,
            curvature,
            c_min,
            threaded = true,
        )

        @test l isa DA_NorScal{Float32}
        @test all(d -> d isa NorScal{Float32}, l.domains)
        @test all(d -> d.curvature == Float32(curvature), l.domains)
        @test all(d -> d.c_min == Float32(c_min), l.domains)
        @test all(d -> d.threaded == true, l.domains)

        reference = NorScal(
            type = Float32,
            curvature = Float32(curvature),
            c_min = Float32(c_min),
            threaded = true,
        )
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Default keyword arguments" begin
        l = DA_NorScal(2)
        reference = NorScal(
            type = Float64,
            curvature = 6,
            c_min = 1e-4,
            threaded = false,
        )

        @test all(d -> d.curvature == 6.0, l.domains)
        @test all(d -> d.c_min == 1e-4, l.domains)
        @test all(d -> d.threaded == false, l.domains)
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Independent domain components" begin
        l = DA_NorScal(3)

        @test l.domains[1] !== l.domains[2]
        @test l.domains[2] !== l.domains[3]
        @test l.domains[1] !== l.domains[3]

        # If learnable parameters are stored in mutable arrays, their
        # storage must be independent between domain components.
        for (i, j) in ((1, 2), (2, 3), (1, 3))
            p_i = learnable(l.domains[i])
            p_j = learnable(l.domains[j])

            if p_i isa AbstractArray && p_j isa AbstractArray
                @test p_i !== p_j
            elseif p_i isa NamedTuple && p_j isa NamedTuple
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
        l = DA_NorScal(2)

        @test learnable(l) == map(learnable, l.domains)
        @test length(learnable(l)) == 2

        reference = NorScal(
            type = Float64,
            curvature = 6,
            c_min = 1e-4,
            threaded = false,
        )
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Forward pass delegates to the selected domain" begin
        l = DA_NorScal(2; curvature = 5, c_min = 1e-3)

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

            for b in 1:batch_size
                @test isposdef(Symmetric(Y[:, :, b]))
            end
        end

        @test_throws ArgumentError l(copy(X), 0)
        @test_throws ArgumentError l(copy(X), l.ndomains + 1)

        # Every domain starts with c = 1, so the initial map is the identity.
        Y_identity = l(copy(X), 1)
        @test Y_identity ≈ X
    end

    @testset "Invalid constructors and configuration values" begin
        @test_throws ArgumentError DA_NorScal(0)
        @test_throws ArgumentError DA_NorScal(-1)

        # Curvature must be strictly positive.
        @test_throws ArgumentError DA_NorScal(2; curvature = 0)
        @test_throws ArgumentError DA_NorScal(2; curvature = -1)

        # c_min must lie strictly between zero and one.
        @test_throws ArgumentError DA_NorScal(2; c_min = 0)
        @test_throws ArgumentError DA_NorScal(2; c_min = -1e-3)
        @test_throws ArgumentError DA_NorScal(2; c_min = 1)
        @test_throws ArgumentError DA_NorScal(2; c_min = 1.1)
    end
end
