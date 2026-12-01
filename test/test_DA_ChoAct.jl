using Test
using LinearAlgebra
using FluxSPDlayers

@testset "DA_ChoAct" begin

    @testset "Constructor with common initialization" begin
        nd = 3
        l = DA_ChoAct(
            nd;
            init_a = 1.20,
            init_b = 1.30,
            init_μ = -0.15,
            init_e = 0.02,
            e_min = 0.01,
        )

        @test l isa DA_ChoAct{Float64}
        @test l.ndomains == nd
        @test length(l.domains) == nd
        @test all(d -> d isa ChoAct{Float64}, l.domains)

        # A scalar initialization is applied identically to every domain.
        reference = ChoAct(
            type = Float64,
            init_a = 1.20,
            init_b = 1.30,
            init_μ = -0.15,
            init_e = 0.02,
            e_min = 0.01,
            threaded = false,
        )
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Constructor with domain-specific initialization" begin
        nd = 3
        init_a = [1.10, 1.20, 1.30]
        init_b = [1.15, 1.25, 1.35]
        init_μ = [-0.20, 0.00, 0.25]
        init_e = [0.02, 0.03, 0.04]
        e_min = 0.01

        l = DA_ChoAct(
            nd;
            init_a,
            init_b,
            init_μ,
            init_e,
            e_min,
        )

        @test l isa DA_ChoAct{Float64}
        @test l.ndomains == nd
        @test length(l.domains) == nd
        @test all(d -> d isa ChoAct{Float64}, l.domains)

        # Check each domain against a standalone ChoAct with the same
        # initialization. This avoids depending on ChoAct's internal fields.
        for d in 1:nd
            reference = ChoAct(
                init_a = init_a[d],
                init_b = init_b[d],
                init_μ = init_μ[d],
                init_e = init_e[d],
                e_min = e_min,
            )
            @test learnable(l.domains[d]) == learnable(reference)
        end
    end

    @testset "Keyword arguments and element type" begin
        init_a = [1.2, 1.4]
        init_b = [1.3, 1.5]
        init_μ = [-0.1, 0.2]
        init_e = [0.02, 0.03]
        e_min = 1e-3

        l = DA_ChoAct(
            2;
            type = Float32,
            init_a,
            init_b,
            init_μ,
            init_e,
            e_min,
            threaded = true,
        )

        @test all(d -> d isa ChoAct{Float32}, l.domains)
        @test all(d -> d.threaded == true, l.domains)

        for d in 1:2
            reference = ChoAct(
                type = Float32,
                init_a = Float32(init_a[d]),
                init_b = Float32(init_b[d]),
                init_μ = Float32(init_μ[d]),
                init_e = Float32(init_e[d]),
                e_min = Float32(e_min),
                threaded = true,
            )
            @test learnable(l.domains[d]) == learnable(reference)
        end
    end

    @testset "Default keyword arguments" begin
        l = DA_ChoAct(2)
        reference = ChoAct(
            type = Float64,
            init_a = 1.05,
            init_b = 1.05,
            init_μ = 0.0,
            init_e = sqrt(eps(Float64)),
            e_min = eps(Float64),
            threaded = false,
        )

        @test all(d -> d.threaded == false, l.domains)
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Independent domain components" begin
        l = DA_ChoAct(3)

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
        l = DA_ChoAct(
            2;
            init_a = [1.1, 1.3],
            init_b = [1.2, 1.4],
            init_μ = [-0.1, 0.1],
            init_e = [0.02, 0.03],
            e_min = 0.01,
        )

        @test learnable(l) == map(learnable, l.domains)
        @test length(learnable(l)) == 2
    end

    @testset "Forward pass delegates to the selected domain" begin
        l = DA_ChoAct(
            2;
            init_a = [1.1, 1.4],
            init_b = [1.2, 1.5],
            init_μ = [-0.1, 0.2],
            init_e = [0.02, 0.03],
            e_min = 0.01,
        )

        n = 3
        batch_size = 4
        X = repeat(
            reshape(Matrix{Float64}(I, n, n), n, n, 1),
            1, 1, batch_size,
        )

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
        @test_throws ArgumentError DA_ChoAct(0)
        @test_throws ArgumentError DA_ChoAct(-1)

        # Every initialization vector must contain one value per domain.
        @test_throws ArgumentError DA_ChoAct(2; init_a = [1.1])
        @test_throws ArgumentError DA_ChoAct(2; init_b = [1.1, 1.2, 1.3])
        @test_throws ArgumentError DA_ChoAct(2; init_μ = [0.0])
        @test_throws ArgumentError DA_ChoAct(2; init_e = [0.01, 0.02, 0.03])

        # a and b must be strictly greater than one.
        @test_throws ArgumentError DA_ChoAct(2; init_a = 1.0)
        @test_throws ArgumentError DA_ChoAct(2; init_a = [1.1, 1.0])
        @test_throws ArgumentError DA_ChoAct(2; init_b = 0.9)
        @test_throws ArgumentError DA_ChoAct(2; init_b = [1.1, 0.8])

        # e_min must be non-negative, and every init_e must be strictly
        # greater than e_min.
        @test_throws ArgumentError DA_ChoAct(2; e_min = -1e-6)
        @test_throws ArgumentError DA_ChoAct(2; init_e = eps(Float64))
        @test_throws ArgumentError DA_ChoAct(2; init_e = 0.01, e_min = 0.01)
        @test_throws ArgumentError DA_ChoAct(
            2;
            init_e = [0.02, 0.01],
            e_min = 0.01,
        )
    end
end
