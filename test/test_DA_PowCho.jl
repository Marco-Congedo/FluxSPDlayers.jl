using Test
using LinearAlgebra
using Random
using FluxSPDlayers

# Deterministic batches of symmetric positive-definite matrices.
function _da_powcho_spd_batch(
    ::Type{T}, n::Int, batch_size::Int; seed::Int = 8642,
) where {T<:AbstractFloat}
    rng = MersenneTwister(seed)
    X = Array{T}(undef, n, n, batch_size)
    Iₙ = Matrix{T}(I, n, n)

    for k in 1:batch_size
        A = randn(rng, T, n, n)
        X[:, :, k] = A * transpose(A) + Iₙ
    end

    return X
end

# Return array-valued learnables without depending on the concrete
# container type used by PowCho.learnable.
function _da_powcho_learnable_arrays(x)
    arrays = AbstractArray[]
    if x isa AbstractArray
        push!(arrays, x)
    elseif x isa NamedTuple
        for value in values(x)
            value isa AbstractArray && push!(arrays, value)
        end
    end
    return arrays
end

@testset "DA_PowCho" begin

    @testset "Constructor with common dimension" begin
        nd = 3
        n = 4
        l = DA_PowCho(nd, n)

        @test l isa DA_PowCho{Float64}
        @test l.ndomains == nd
        @test length(l.domains) == nd
        @test all(d -> d isa PowCho{Float64}, l.domains)
        @test all(d -> d.n == n, l.domains)
        @test all(d -> d.robust == true, l.domains)
        @test all(d -> d.threaded == false, l.domains)

        reference = PowCho(
            n;
            type = Float64,
            robust = true,
            ϵ = sqrt(eps(Float64)),
            init_λ = 0.0,
            threaded = false,
        )
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Constructor with domain-specific dimensions" begin
        nd = 3
        ns = [2, 4, 5]
        l = DA_PowCho(nd, ns)

        @test l isa DA_PowCho{Float64}
        @test l.ndomains == nd
        @test length(l.domains) == nd
        @test all(d -> d isa PowCho{Float64}, l.domains)
        @test [d.n for d in l.domains] == ns

        for d in 1:nd
            reference = PowCho(
                ns[d];
                type = Float64,
                robust = true,
                ϵ = sqrt(eps(Float64)),
                init_λ = 0.0,
                threaded = false,
            )
            @test learnable(l.domains[d]) == learnable(reference)
        end
    end

    @testset "Integer and integer-vector dimensions" begin
        l_scalar = DA_PowCho(2, Int32(3))
        l_vector = DA_PowCho(2, Int32[2, 4])

        @test [d.n for d in l_scalar.domains] == [3, 3]
        @test [d.n for d in l_vector.domains] == [2, 4]
        @test all(d -> d isa PowCho{Float64}, l_scalar.domains)
        @test all(d -> d isa PowCho{Float64}, l_vector.domains)
    end

    @testset "Domain-specific initial exponents" begin
        nd = 3
        ns = [3, 4, 5]
        init_λ = [-0.25, 0.0, 0.35]

        l = DA_PowCho(nd, ns; init_λ)

        @test [d.n for d in l.domains] == ns
        for d in 1:nd
            reference = PowCho(
                ns[d];
                type = Float64,
                robust = true,
                ϵ = sqrt(eps(Float64)),
                init_λ = init_λ[d],
                threaded = false,
            )
            @test learnable(l.domains[d]) == learnable(reference)
        end
    end

    @testset "Keyword arguments and element type" begin
        ns = [3, 4]
        init_λ = Float64[0.15, 0.3]
        ϵ = 2e-4

        l = DA_PowCho(
            2, ns;
            type = Float32,
            robust = false,
            ϵ,
            init_λ,
            threaded = true,
        )

        @test l isa DA_PowCho{Float32}
        @test l.ndomains == 2
        @test all(d -> d isa PowCho{Float32}, l.domains)
        @test [d.n for d in l.domains] == ns
        @test all(d -> d.robust == false, l.domains)
        @test all(d -> d.threaded == true, l.domains)

        for d in 1:2
            reference = PowCho(
                ns[d];
                type = Float32,
                robust = false,
                ϵ = Float32(ϵ),
                init_λ = Float32(init_λ[d]),
                threaded = true,
            )
            @test learnable(l.domains[d]) == learnable(reference)
        end
    end

    @testset "Common initialization with nonzero exponent" begin
        nd = 3
        ns = [2, 3, 5]
        init_λ = 0.2

        l = DA_PowCho(nd, ns; init_λ)

        for d in 1:nd
            reference = PowCho(
                ns[d];
                type = Float64,
                robust = true,
                ϵ = sqrt(eps(Float64)),
                init_λ,
                threaded = false,
            )
            @test learnable(l.domains[d]) == learnable(reference)
        end
    end

    @testset "Default keyword arguments" begin
        l = DA_PowCho(2, 4)
        reference = PowCho(4)

        @test all(d -> d.robust == true, l.domains)
        @test all(d -> d.threaded == false, l.domains)
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Independent domain components and parameter storage" begin
        l = DA_PowCho(3, [3, 3, 3]; init_λ = [-0.2, 0.0, 0.25])

        @test l.domains[1] !== l.domains[2]
        @test l.domains[2] !== l.domains[3]
        @test l.domains[1] !== l.domains[3]

        # Each domain must own its own learnable array storage, when the
        # component's learnable interface exposes array-valued parameters.
        for (i, j) in ((1, 2), (2, 3), (1, 3))
            arrays_i = _da_powcho_learnable_arrays(learnable(l.domains[i]))
            arrays_j = _da_powcho_learnable_arrays(learnable(l.domains[j]))

            @test length(arrays_i) == length(arrays_j)
            for (a_i, a_j) in zip(arrays_i, arrays_j)
                @test a_i !== a_j
            end
        end
    end

    @testset "Learnable values and parameter counts" begin
        nd = 3
        ns = [2, 4, 5]
        l = DA_PowCho(nd, ns; init_λ = [-0.1, 0.0, 0.2])

        @test learnable(l) == map(learnable, l.domains)
        @test length(learnable(l)) == nd

        for d in 1:nd
            @test parameters(l.domains[d]) == ns[d]
        end

        @test parameters(l) == sum(parameters(domain) for domain in l.domains)
    end

    @testset "Forward pass delegates to the selected domain" begin
        ns = [3, 4, 5]
        l = DA_PowCho(length(ns), ns; robust = true, init_λ = [0.0, 0.1, 0.2])
        batch_size = 3

        for d in eachindex(ns)
            n = ns[d]
            X = _da_powcho_spd_batch(Float64, n, batch_size; seed = 9000 + d)
            X_before = copy(X)

            Y = l(X, d)
            Y_expected = l.domains[d](copy(X))

            @test size(Y) == size(X)
            @test eltype(Y) == Float64
            @test all(isfinite, Y)
            @test Y ≈ Y_expected rtol = 2e-11 atol = 2e-11

            # PowCho maps each SPD input to a lower-triangular factor-space
            # representation.
            for b in axes(Y, 3)
                Yb = @view Y[:, :, b]
                @test all(iszero, triu(Yb, 1))
                @test all(isfinite, diag(Yb))
            end

            @test X == X_before
        end

        X = _da_powcho_spd_batch(Float64, ns[1], 1)
        @test_throws ArgumentError l(copy(X), 0)
        @test_throws ArgumentError l(copy(X), length(ns) + 1)
    end

    @testset "Forward pass with Float32" begin
        ns = [3, 4]
        l = DA_PowCho(
            2, ns;
            type = Float32,
            robust = true,
            ϵ = 1f-4,
            init_λ = Float32[0.0, 0.15],
        )

        for d in 1:2
            X = _da_powcho_spd_batch(Float32, ns[d], 2; seed = 9100 + d)
            Y = l(copy(X), d)

            @test size(Y) == size(X)
            @test eltype(Y) == Float32
            @test all(isfinite, Y)
            for b in axes(Y, 3)
                @test all(iszero, triu(Y[:, :, b], 1))
            end
        end
    end

    @testset "Threaded and non-threaded execution agree" begin
        n = 4
        X = _da_powcho_spd_batch(Float64, n, 4; seed = 9200)

        l_serial = DA_PowCho(2, n; threaded = false, init_λ = [0.0, 0.2])
        l_threaded = DA_PowCho(2, n; threaded = true, init_λ = [0.0, 0.2])

        @test all(d -> d.threaded == false, l_serial.domains)
        @test all(d -> d.threaded == true, l_threaded.domains)

        old_blas_threads = BLAS.get_num_threads()
        try
            BLAS.set_num_threads(1)
            for d in 1:2
                Y_serial = l_serial(copy(X), d)
                Y_threaded = l_threaded(copy(X), d)
                @test Y_threaded ≈ Y_serial rtol = 2e-10 atol = 2e-10
            end
        finally
            BLAS.set_num_threads(old_blas_threads)
        end
    end

    @testset "Invalid constructors and initialization values" begin
        @test_throws ArgumentError DA_PowCho(0, 4)
        @test_throws ArgumentError DA_PowCho(-1, 4)
        @test_throws ArgumentError DA_PowCho(0, Int[])
        @test_throws ArgumentError DA_PowCho(-1, Int[])

        # The dimension vector must contain one positive order per domain.
        @test_throws ArgumentError DA_PowCho(3, [2, 4])
        @test_throws ArgumentError DA_PowCho(2, [2, 4, 5])
        @test_throws ArgumentError DA_PowCho(2, [0, 4])
        @test_throws ArgumentError DA_PowCho(2, [2, -1])

        # Every domain must receive exactly one initial exponent value.
        @test_throws ArgumentError DA_PowCho(2, 3; init_λ = [0.0])
        @test_throws ArgumentError DA_PowCho(2, 3; init_λ = [0.0, 0.1, 0.2])

        # The diagonal loading must be positive (also when robust=false,
        # according to the constructor's explicit validation).
        @test_throws ArgumentError DA_PowCho(2, 3; ϵ = 0.0)
        @test_throws ArgumentError DA_PowCho(2, 3; ϵ = -1e-4)
        @test_throws ArgumentError DA_PowCho(2, 3; robust = false, ϵ = 0.0)
    end

    @testset "Display" begin
        l_common = DA_PowCho(2, 3)
        l_specific = DA_PowCho(2, [3, 4]; robust = false)

        shown_common = sprint(show, l_common)
        shown_specific = sprint(show, l_specific)

        @test occursin("DA_PowCho", shown_common)
        @test occursin("n=3", shown_common)
        @test occursin("robust=true", shown_common)
        @test occursin("n=[3, 4]", shown_specific)
        @test occursin("robust=false", shown_specific)
    end
end
