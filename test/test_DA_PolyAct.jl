using Test
using LinearAlgebra
using Random
using FluxSPDlayers

# Expected effective polynomial coefficients a_k, before division by k!.
# The returned vector is ordered from k = 0 (if zeroterm) or k = 1,
# through K. This mirrors the documented PolyAct initialization rule.
function _da_polyact_expected_coefficients(
    ::Type{T}, K::Int, zeroterm::Bool, oddonly::Bool, c_min::Real,
) where {T<:AbstractFloat}
    ϵ = T(c_min)
    k0 = zeroterm ? 0 : 1
    coefficients = Vector{T}(undef, K + 1 - k0)

    for k in k0:K
        t = if k == 0
            T(0.01) / T(K)
        elseif k == 1
            one(T) / T(K)
        elseif oddonly && iseven(k)
            ϵ
        else
            one(T) / T(K)^2
        end
        coefficients[k - k0 + 1] = ϵ + (one(T) - ϵ) * t
    end

    return coefficients
end

# Deterministic batches of symmetric positive-definite matrices.
function _da_polyact_spd_batch(
    ::Type{T}, n::Int, batch_size::Int; seed::Int = 3579,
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

@testset "DA_PolyAct" begin

    @testset "Constructor with common configuration" begin
        nd = 3
        K = 4
        zeroterm = true
        oddonly = false
        curvature = 3.5
        c_min = 1e-3

        l = DA_PolyAct(
            nd, K;
            zeroterm,
            oddonly,
            curvature,
            c_min,
        )

        @test l isa DA_PolyAct{Float64}
        @test l.ndomains == nd
        @test length(l.domains) == nd
        @test all(d -> d isa PolyAct{Float64}, l.domains)

        # The common configuration is forwarded unchanged to every domain.
        @test all(d -> d.K == K, l.domains)
        @test all(d -> d.zeroterm == zeroterm, l.domains)
        @test all(d -> d.oddonly == oddonly, l.domains)
        @test all(d -> d.curvature == Float64(curvature), l.domains)
        @test all(d -> d.c_min == Float64(c_min), l.domains)
        @test all(d -> d.threaded == false, l.domains)

        reference = PolyAct(
            K;
            type = Float64,
            zeroterm,
            oddonly,
            curvature,
            c_min,
            threaded = false,
        )
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Default keyword arguments" begin
        nd = 2
        K = 3
        l = DA_PolyAct(nd, K)
        reference = PolyAct(K)

        @test l.ndomains == nd
        @test length(l.domains) == nd
        @test all(d -> d.K == K, l.domains)
        @test all(d -> d.zeroterm == false, l.domains)
        @test all(d -> d.oddonly == true, l.domains)
        @test all(d -> d.curvature == 6.0, l.domains)
        @test all(d -> d.c_min == sqrt(eps(Float64)), l.domains)
        @test all(d -> d.threaded == false, l.domains)
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Keyword arguments and element type" begin
        K = 5
        curvature = 2.75
        c_min = 2e-3

        l = DA_PolyAct(
            2, K;
            type = Float32,
            zeroterm = true,
            oddonly = false,
            curvature,
            c_min,
            threaded = true,
        )

        @test l isa DA_PolyAct{Float32}
        @test l.ndomains == 2
        @test all(d -> d isa PolyAct{Float32}, l.domains)
        @test all(d -> eltype(d.α) == Float32, l.domains)
        @test all(d -> d.K == K, l.domains)
        @test all(d -> d.zeroterm, l.domains)
        @test all(d -> !d.oddonly, l.domains)
        @test all(d -> d.curvature === Float32(curvature), l.domains)
        @test all(d -> d.c_min === Float32(c_min), l.domains)
        @test all(d -> d.threaded, l.domains)

        expected = _da_polyact_expected_coefficients(
            Float32, K, true, false, Float32(c_min),
        )
        for d in l.domains
            @test eltype(learnable(d).α) == Float32
            @test learnable(d).α ≈ expected
            @test parameters(d) == K + 1
        end

        reference = PolyAct(
            K;
            type = Float32,
            zeroterm = true,
            oddonly = false,
            curvature = Float32(curvature),
            c_min = Float32(c_min),
            threaded = true,
        )
        @test all(d -> learnable(d) == learnable(reference), l.domains)
    end

    @testset "Independent domain components and parameter storage" begin
        l = DA_PolyAct(3, 4; zeroterm = true)

        @test l.domains[1] !== l.domains[2]
        @test l.domains[2] !== l.domains[3]
        @test l.domains[1] !== l.domains[3]

        # Each component owns its own mutable raw coefficient vector.
        for (i, j) in ((1, 2), (2, 3), (1, 3))
            @test l.domains[i].α !== l.domains[j].α
        end

        α₂_before = copy(l.domains[2].α)
        α₃_before = copy(l.domains[3].α)
        l.domains[1].α[1] += 0.25

        @test l.domains[2].α == α₂_before
        @test l.domains[3].α == α₃_before
    end

    @testset "Learnable values and parameter counts" begin
        nd = 3
        K = 4

        for zeroterm in (false, true)
            l = DA_PolyAct(nd, K; zeroterm, oddonly = false, c_min = 1e-3)

            @test learnable(l) == map(learnable, l.domains)
            @test length(learnable(l)) == nd
            @test parameters(l) == sum(parameters(d) for d in l.domains)

            expected = _da_polyact_expected_coefficients(
                Float64, K, zeroterm, false, 1e-3,
            )
            for d in 1:nd
                values = learnable(l.domains[d])
                @test values isa NamedTuple
                @test keys(values) == (:α,)
                @test length(values.α) == K + (zeroterm ? 1 : 0)
                @test parameters(l.domains[d]) == K + (zeroterm ? 1 : 0)
                @test all(isfinite, values.α)
                @test all(values.α .> l.domains[d].c_min)
                @test values.α ≈ expected
                @test dims(l.domains[d]) == "agnostic"
            end
        end
    end

    @testset "Forward pass delegates to the selected domain" begin
        K = 4
        X = _da_polyact_spd_batch(Float64, 4, 3)
        X_before = copy(X)

        for zeroterm in (false, true)
            l = DA_PolyAct(
                3, K;
                zeroterm,
                oddonly = false,
                curvature = 4.0,
                c_min = 1e-3,
            )

            # Give each domain a distinct polynomial while retaining positive
            # coefficients (the effective coefficients are softplus-mapped).
            l.domains[2].α[1] += 0.35
            l.domains[3].α[end] += 0.55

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
                    @test Yk ≈ transpose(Yk) atol = 2e-11
                    @test isposdef(Symmetric(Yk))
                end
            end

            # The modified domain parameters must affect its output.
            @test !isapprox(outputs[1], outputs[2]; rtol = 1e-10, atol = 1e-12)
            @test !isapprox(outputs[1], outputs[3]; rtol = 1e-10, atol = 1e-12)
            @test !isapprox(outputs[2], outputs[3]; rtol = 1e-10, atol = 1e-12)

            @test_throws ArgumentError l(copy(X), 0)
            @test_throws ArgumentError l(copy(X), l.ndomains + 1)
        end

        # The container forward pass must not modify its input.
        @test X == X_before
    end

    @testset "Forward pass with Float32" begin
        K = 3
        X = _da_polyact_spd_batch(Float32, 3, 2)
        l = DA_PolyAct(
            2, K;
            type = Float32,
            zeroterm = true,
            oddonly = false,
            c_min = 1f-3,
        )

        for d in 1:l.ndomains
            Y = l(copy(X), d)
            @test size(Y) == size(X)
            @test eltype(Y) == Float32
            @test all(isfinite, Y)
            @test Y ≈ l.domains[d](copy(X)) rtol = 2f-6 atol = 2f-6
            @test all(k -> isposdef(Symmetric(Y[:, :, k])), axes(Y, 3))
        end
    end

    @testset "Threaded and non-threaded execution agree" begin
        K = 4
        X = _da_polyact_spd_batch(Float64, 4, 8)

        l_serial = DA_PolyAct(
            2, K;
            zeroterm = true,
            oddonly = false,
            threaded = false,
        )
        l_threaded = DA_PolyAct(
            2, K;
            zeroterm = true,
            oddonly = false,
            threaded = true,
        )

        @test all(d -> !d.threaded, l_serial.domains)
        @test all(d -> d.threaded, l_threaded.domains)

        # Use identical, non-default raw parameters in both containers.
        for d in 1:2
            l_serial.domains[d].α .+= 0.05 .* d
            l_threaded.domains[d].α .= l_serial.domains[d].α
        end

        for d in 1:2
            @test l_threaded(copy(X), d) ≈ l_serial(copy(X), d) rtol = 2e-12 atol = 2e-12
        end
    end

    @testset "Input element type must match the component type" begin
        l32 = DA_PolyAct(2, 3; type = Float32)
        X64 = _da_polyact_spd_batch(Float64, 3, 2)

        @test_throws MethodError l32(X64, 1)
    end

    @testset "Invalid constructors and configuration values" begin
        @test_throws ArgumentError DA_PolyAct(0, 3)
        @test_throws ArgumentError DA_PolyAct(-1, 3)

        # Polynomial order must be at least one.
        @test_throws ArgumentError DA_PolyAct(2, 0)
        @test_throws ArgumentError DA_PolyAct(2, -1)

        # Curvature must be strictly positive.
        @test_throws ArgumentError DA_PolyAct(2, 3; curvature = 0)
        @test_throws ArgumentError DA_PolyAct(2, 3; curvature = -1)

        # c_min must lie strictly between zero and one.
        @test_throws ArgumentError DA_PolyAct(2, 3; c_min = 0)
        @test_throws ArgumentError DA_PolyAct(2, 3; c_min = -1e-3)
        @test_throws ArgumentError DA_PolyAct(2, 3; c_min = 1)
        @test_throws ArgumentError DA_PolyAct(2, 3; c_min = 1.1)
    end
end
