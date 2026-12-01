using Test
using LinearAlgebra
using Random
using FluxSPDlayers

@testset "DA_NorPow" begin

    @testset "Constructor with common initialization" begin
        nd = 3
        init_p = 1.25
        l = DA_NorPow(nd; init_p)

        @test l isa DA_NorPow{Float64}
        @test l.ndomains == nd
        @test length(l.domains) == nd
        @test all(d -> d isa NorPow{Float64}, l.domains)

        # A scalar initialization is applied identically to every domain.
        reference = NorPow(
            type = Float64,
            init_p = init_p,
            threaded = false,
        )
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Constructor with domain-specific initialization" begin
        nd = 3
        init_p = [0.75, 1.00, 1.25]

        l = DA_NorPow(nd; init_p)

        @test l isa DA_NorPow{Float64}
        @test l.ndomains == nd
        @test length(l.domains) == nd
        @test all(d -> d isa NorPow{Float64}, l.domains)

        # Check each domain against a standalone NorPow with the same
        # initialization, without depending on NorPow's internal fields.
        for d in 1:nd
            reference = NorPow(
                type = Float64,
                init_p = init_p[d],
                threaded = false,
            )
            @test learnable(l.domains[d]) == learnable(reference)
        end
    end

    @testset "Keyword arguments and element type" begin
        init_p = [0.80, 1.20]

        l = DA_NorPow(
            2;
            type = Float32,
            init_p,
            threaded = true,
        )

        @test l isa DA_NorPow{Float32}
        @test all(d -> d isa NorPow{Float32}, l.domains)
        @test all(d -> d.threaded == true, l.domains)

        for d in 1:2
            reference = NorPow(
                type = Float32,
                init_p = Float32(init_p[d]),
                threaded = true,
            )
            @test learnable(l.domains[d]) == learnable(reference)
        end
    end

    @testset "Default keyword arguments" begin
        l = DA_NorPow(2)
        reference = NorPow(
            type = Float64,
            init_p = 1,
            threaded = false,
        )

        @test all(d -> d.threaded == false, l.domains)
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Independent domain components" begin
        l = DA_NorPow(3; init_p = [0.8, 1.0, 1.2])

        @test l.domains[1] !== l.domains[2]
        @test l.domains[2] !== l.domains[3]
        @test l.domains[1] !== l.domains[3]

        # Learnable array storage, when exposed as arrays, must not be shared.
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
        l = DA_NorPow(2; init_p = [0.8, 1.2])

        @test learnable(l) == map(learnable, l.domains)
        @test length(learnable(l)) == 2
    end

    @testset "Forward pass delegates to the selected domain" begin
        l = DA_NorPow(2; init_p = [0.75, 1.25])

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

        # With the default exponent p = 1, the layer is the identity map.
        l_identity = DA_NorPow(2)
        Y_identity = l_identity(copy(X), 1)
        @test Y_identity ≈ X
    end

    @testset "Invalid constructors and initialization vectors" begin
        @test_throws ArgumentError DA_NorPow(0)
        @test_throws ArgumentError DA_NorPow(-1)

        # The initialization vector must contain one exponent per domain.
        @test_throws ArgumentError DA_NorPow(2; init_p = [0.8])
        @test_throws ArgumentError DA_NorPow(2; init_p = [0.8, 1.0, 1.2])
    end
end
