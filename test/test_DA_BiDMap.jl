using Test
using FluxSPDlayers

@testset "DA_BiDMap" begin

    @testset "Constructor with common dimension" begin
        nd = 3
        n = 4
        l = DA_BiDMap(nd, n)

        @test l isa DA_BiDMap{Float64}
        @test l.ndomains == nd
        @test length(l.domains) == nd
        @test all(d -> d isa BiDMap{Float64}, l.domains)

        @test all(dims(d) == (n, n) for d in l.domains)
        @test all(parameters(d) == parameters(l.domains[1])
                  for d in l.domains)
        @test parameters(l) == sum(parameters(d) for d in l.domains)
    end

    @testset "Constructor with domain-specific dimensions" begin
        nd = 3
        ns = [2, 4, 5]
        l = DA_BiDMap(nd, ns)

        @test l isa DA_BiDMap{Float64}
        @test l.ndomains == nd
        @test length(l.domains) == nd
        @test all(d -> d isa BiDMap{Float64}, l.domains)
        @test [dims(d) for d in l.domains] == [(2, 2), (4, 4), (5, 5)]
        @test parameters(l) == sum(parameters(d) for d in l.domains)
    end

    @testset "Keyword arguments and element type" begin
        l = DA_BiDMap(
            2, [3, 5];
            type = Float32,
            clampdown = 1f-3,
            clampup = 10f0,
            threaded = true,
        )

        @test all(d -> d isa BiDMap{Float32}, l.domains)
        # BiDMap stores its learnable diagonal parameters in `d_raw`.
        @test all(d -> eltype(d.d_raw) == Float32, l.domains)
        @test all(d -> d.threaded, l.domains)
        @test all(d -> d.clampdown == Float32(1e-3), l.domains)
        @test all(d -> d.clampup == Float32(10), l.domains)
    end

    @testset "Default keyword arguments" begin
        l = DA_BiDMap(2, 4)

        @test all(d -> d.clampdown == Float64(1e-4), l.domains)
        @test all(d -> d.clampup === nothing, l.domains)
        @test all(d -> d.threaded == false, l.domains)
    end

    @testset "Independent domain components" begin
        l = DA_BiDMap(3, 4)

        @test l.domains[1] !== l.domains[2]
        @test l.domains[2] !== l.domains[3]
        @test l.domains[1] !== l.domains[3]

        # Each component must own a separate learnable parameter array.
        @test l.domains[1].d_raw !== l.domains[2].d_raw
        @test l.domains[2].d_raw !== l.domains[3].d_raw
        @test l.domains[1].d_raw !== l.domains[3].d_raw
    end

    @testset "Learnable values" begin
        l = DA_BiDMap(2, [3, 5])

        @test learnable(l) == map(learnable, l.domains)
        @test length(learnable(l)) == 2
    end

    @testset "Forward pass delegates to the selected domain" begin
        ns = [3, 5]
        l = DA_BiDMap(length(ns), ns)
        batch_size = 4

        for d in eachindex(ns)
            X = randn(Float64, ns[d], ns[d], batch_size)
            Y = l(X, d)
            Y_expected = l.domains[d](X)

            @test size(Y) == size(X)
            @test Y ≈ Y_expected
        end

        X = randn(Float64, ns[1], ns[1], batch_size)
        @test_throws ArgumentError l(X, 0)
        @test_throws ArgumentError l(X, length(ns) + 1)
    end

    @testset "Invalid constructors" begin
        @test_throws ArgumentError DA_BiDMap(0, 4)
        @test_throws ArgumentError DA_BiDMap(-1, 4)

        @test_throws ArgumentError DA_BiDMap(3, [4, 5])
        @test_throws ArgumentError DA_BiDMap(2, [3, 4, 5])
        @test_throws ArgumentError DA_BiDMap(0, Int[])
        @test_throws ArgumentError DA_BiDMap(-1, Int[])
    end
end
