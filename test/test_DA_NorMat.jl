using Test
using LinearAlgebra
using FluxSPDlayers

@testset "DA_NorMat" begin

    @testset "Constructor with common dimension" begin
        nd = 3
        n = 4
        l = DA_NorMat(nd, n)

        @test l isa DA_NorMat{Float64}
        @test l.ndomains == nd
        @test length(l.domains) == nd
        @test all(d -> d isa NorMat{Float64}, l.domains)

        # The default initialization is applied independently to every domain.
        reference = NorMat(
            n;
            type = Float64,
            init = :eye,
            threaded = false,
        )
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Constructor with domain-specific dimensions" begin
        nd = 3
        ns = [2, 4, 5]
        l = DA_NorMat(nd, ns)

        @test l isa DA_NorMat{Float64}
        @test l.ndomains == nd
        @test length(l.domains) == nd
        @test all(d -> d isa NorMat{Float64}, l.domains)

        for d in 1:nd
            reference = NorMat(
                ns[d];
                type = Float64,
                init = :eye,
                threaded = false,
            )
            @test learnable(l.domains[d]) == learnable(reference)
        end
    end

    @testset "Common Symmetric matrix initialization" begin
        nd = 2
        n = 3
        A = randn(n, n)
        init = Symmetric(A * A' + Matrix{Float64}(I, n, n))

        l = DA_NorMat(nd, n; init)
        reference = NorMat(
            n;
            type = Float64,
            init,
            threaded = false,
        )

        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Domain-specific mixed initialization" begin
        ns = [2, 3, 4]
        A = randn(3, 3)
        B = randn(4, 4)
        inits = Any[
            :eye,
            Symmetric(A * A' + Matrix{Float64}(I, 3, 3)),
            Hermitian(B * B' + Matrix{Float64}(I, 4, 4)),
        ]

        l = DA_NorMat(length(ns), ns; init = inits)

        @test all(d -> d isa NorMat{Float64}, l.domains)
        for d in eachindex(ns)
            reference = NorMat(
                ns[d];
                type = Float64,
                init = inits[d],
                threaded = false,
            )
            @test learnable(l.domains[d]) == learnable(reference)
        end
    end

    @testset "Keyword arguments and element type" begin
        ns = [3, 4]
        A = randn(4, 4)
        init_matrix = Symmetric(A * A' + Matrix{Float64}(I, 4, 4))
        inits = Any[:eye, init_matrix]

        l = DA_NorMat(
            2, ns;
            type = Float32,
            init = inits,
            threaded = true,
        )

        @test all(d -> d isa NorMat{Float32}, l.domains)
        @test all(d -> d.threaded == true, l.domains)

        for d in 1:2
            reference_init = d == 1 ? :eye :
                Symmetric(Matrix{Float32}(init_matrix))
            reference = NorMat(
                ns[d];
                type = Float32,
                init = reference_init,
                threaded = true,
            )
            @test learnable(l.domains[d]) == learnable(reference)
        end
    end

    @testset "Default keyword arguments" begin
        l = DA_NorMat(2, 4)
        reference = NorMat(
            4;
            type = Float64,
            init = :eye,
            threaded = false,
        )

        @test all(d -> d.threaded == false, l.domains)
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Independent domain components" begin
        l = DA_NorMat(3, 4)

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
        l = DA_NorMat(2, [3, 5])

        @test learnable(l) == map(learnable, l.domains)
        @test length(learnable(l)) == 2
    end

    @testset "Forward pass delegates to the selected domain" begin
        ns = [3, 5]
        l = DA_NorMat(length(ns), ns)
        batch_size = 4

        for d in eachindex(ns)
            n = ns[d]
            X = Array{Float64}(undef, n, n, batch_size)

            # Use symmetric positive-definite matrices as inputs.
            for b in 1:batch_size
                A = randn(n, n)
                X[:, :, b] = A * A' + Matrix{Float64}(I, n, n)
            end

            Y = l(copy(X), d)
            Y_expected = l.domains[d](copy(X))

            @test size(Y) == size(X)
            @test eltype(Y) == Float64
            @test all(isfinite, Y)
            @test Y ≈ Y_expected

            # The default :eye initialization makes this an identity map.
            @test Y ≈ X
            for b in 1:batch_size
                @test isposdef(Symmetric(Y[:, :, b]))
            end
        end

        n = ns[1]
        X = repeat(
            reshape(Matrix{Float64}(I, n, n), n, n, 1),
            1, 1, batch_size,
        )
        @test_throws ArgumentError l(copy(X), 0)
        @test_throws ArgumentError l(copy(X), length(ns) + 1)
    end

    @testset "Invalid constructors and initializations" begin
        @test_throws ArgumentError DA_NorMat(0, 4)
        @test_throws ArgumentError DA_NorMat(-1, 4)
        @test_throws ArgumentError DA_NorMat(0, Int[])
        @test_throws ArgumentError DA_NorMat(-1, Int[])

        # The dimension vector must contain one positive order per domain.
        @test_throws ArgumentError DA_NorMat(3, [2, 4])
        @test_throws ArgumentError DA_NorMat(2, [2, 4, 5])
        @test_throws ArgumentError DA_NorMat(2, [0, 4])
        @test_throws ArgumentError DA_NorMat(2, [2, -1])

        # An initialization vector must have one entry per domain.
        @test_throws ArgumentError DA_NorMat(2, 3; init = [:eye])
        @test_throws ArgumentError DA_NorMat(2, 3; init = [:eye, :eye, :eye])

        # Matrices must be explicitly flagged as Symmetric or Hermitian.
        plain_matrix = Matrix{Float64}(I, 3, 3)
        @test_throws ArgumentError DA_NorMat(2, 3; init = plain_matrix)

        # A flagged matrix must have the size required by its domain.
        wrong_size = Symmetric(Matrix{Float64}(I, 2, 2))
        @test_throws ArgumentError DA_NorMat(2, 3; init = wrong_size)

        # Each entry of a domain-specific initialization vector must be
        # either :eye or a Symmetric/Hermitian matrix.
        @test_throws ArgumentError DA_NorMat(2, 3; init = Any[:eye, 1.0])

        # A matrix in a domain-specific initialization vector must match
        # the corresponding domain's order.
        @test_throws ArgumentError DA_NorMat(
            2,
            [2, 3];
            init = Any[:eye, Symmetric(Matrix{Float64}(I, 2, 2))],
        )
    end
end
