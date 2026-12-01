# ==============================================================
#   Tests for BiMap.jl: the layer, the generalized left-localized
#   Cayley trivialization of Kume & Yamada (IEEE Access 2024),
#   and the ALCP strategy (alcp!, update_alcp!, recset_stiefel!,
#   recenter_stiefel!, retract_stiefel!).
#
#   Run with:  include("test_BiMap.jl")   or as part of runtests.jl
#
#   Packages used and why:
#   - Test                  the framework
#   - ChainRulesTestUtils   finite-difference check of the rrules (Phi_inv, bimap_batch)
#   - Flux (+ Zygote)       alcp!, update_alcp! and recset_stiefel! live in the Flux
#                           extension, hence need Flux and its state trees (Flux.setup);
#                           Zygote is the AD backend of Flux.gradient
# ==============================================================

# ------------------------------------------------------------------
#  Helpers
# ------------------------------------------------------------------

# batch of nb SPD matrices of order N
function spd_batch(F, N, nb)
    X = Array{F}(undef, N, N, nb)
    for k in 1:nb
        M = randn(F, N, N)
        X[:, :, k] = (M * M' + (M * M')') / 2 + F(N) * I
    end
    return X
end

rand_orth(F, N) = Matrix(qr(randn(F, N, N)).Q)          # random orthogonal N×N matrix
rand_stiefel(F, N, p) = rand_orth(F, N)[:, 1:p]          # random point of St(p,N)

# central finite-difference gradient of f() with respect to the array x, perturbed in place
function fd_grad(f, x; h = 1e-6)
    g = similar(x)
    for i in eachindex(x)
        xi = x[i]
        x[i] = xi + h; fp = f()
        x[i] = xi - h; fm = f()
        x[i] = xi
        g[i] = (fp - fm) / 2h
    end
    return g
end

# tolerance on the orthonormality of U
otol(F) = 200 * eps(F)

# bimap_batch is differentiable only for a symmetric X (its output is symmetrized and its pullback
# returns the symmetric cotangent of X). To check it with test_rrule, symmetrize X in a wrapper.
_symm(X) = (X .+ permutedims(X, (2, 1, 3))) ./ 2
bimap_sym(X, U) = bimap_batch(_symm(X), U, false)
function rrule(::typeof(bimap_sym), X, U)
    Y, pb = rrule(bimap_batch, _symm(X), U, false)
    bimap_sym_pullback(ΔY) = ((_, X̄, Ū, _) = pb(ΔY); (NoTangent(), _symm(X̄), Ū))
    return Y, bimap_sym_pullback
end

# A domain-aware model like the ones of the examples
struct DomainNet{S,H}
    spd_layers::S
    head::H
end
Flux.@layer DomainNet
(m::DomainNet)(x, d::Integer) =
    m.head(reshape(m.spd_layers[2](m.spd_layers[1](x, d)), :, size(x, 3)))

make_net(; kwargs...) = Chain(BiMap(8 => 4; kwargs...), BiMap(4 => 3; kwargs...))
make_dnet(; kwargs...) = DomainNet(Chain(DA_BiMap(3, 8 => 4; kwargs...), BiMap(4 => 3; kwargs...)),
                                   Flux.f64(Dense(9 => 2)))

loss_net(m, X) = sum(abs2, m(X)) / length(X)
loss_dnet(m, X, d) = sum(abs2, m(X, d)) / length(X)

# send the layers `ls` far from their center, so that ‖V‖_block > T
function drift!(ls...; scale = 5.0)
    for l in ls
        l.B .= scale .* randn(size(l.B))
        l.A .+= 0.3 .* randn(size(l.A))
    end
end

# fresh optimiser state of Adam(η) for the same model, to compare with a reset state
fresh(net, η = 1e-3) = Flux.setup(Adam(η), net)

Random.seed!(2024)

@testset "BiMap" begin

# ==================================================================
@testset "ALCPState, η and constructor" begin

    s = BiMap(6, 2).alcp
    @test (s.T, s.τ, s.θ, s.ℓ, s.usage) == (1.5, 1, 1, 0, 0)
    s = BiMap(6, 2; T = 2, τ = 3, θ = 4).alcp
    @test (s.T, s.τ, s.θ, s.ℓ, s.usage) == (2.0, 3, 4, 0, 0)
    @test BiMap(6, 2).alcp !== BiMap(6, 2).alcp                    # one state per layer

    # η(ℓ) = ⌊ℓ/τ⌋^θ, Eq. (17)
    @test η(0, 1, 1) == 0
    @test η(5, 2, 2) == 4
    @test η(7, 3, 1) == 2
    @test η(2, 3, 5) == 0
    @test η(10^6, 1, 10) ≈ 1e60                                    # no integer overflow

    @testset "trivialization, $F, ($N,$p)" for F in (Float64, Float32), (N, p) in ((8, 3), (5, 5), (6, 1))
        l = BiMap(N, p; type = F)
        @test l isa BiMap{F}
        @test dims(l) == (N, p) && (l.N, l.p) == (N, p) && parameters(l) == N * p
        @test l.optim === :trivialization && _istriv(l) && isstiefel(l)
        @test size(l.A) == (p, p) && size(l.B) == (N - p, p) && size(l.S₁₁) == (p, p)
        @test size(l.U) == (0, 0) && size(l.U_old) == (0, 0)
        @test eltype(l.A) == eltype(l.B) == eltype(l.S₁₁) == F
        @test all(iszero, l.A)                                     # A = 0 at the initial center
        @test l.S₁₁' * l.S₁₁ ≈ I
        @test size(learnable(l)) == (N, p)
        @test orthogonality_error(l) < otol(F)
    end

    @testset "direct parametrization" begin
        l = BiMap(8, 3; optim = :direct)
        @test !_istriv(l) && isstiefel(l)
        @test size(l.U) == (8, 3) && l.U_old == l.U && l.U !== l.U_old
        @test size(l.A) == size(l.B) == size(l.S₁₁) == (0, 0)
        @test learnable(l) === l.U
        @test orthogonality_error(l) < otol(Float64)
    end

    @testset "init" begin
        @test dims(BiMap(8 => 3)) == (8, 3)
        for optim in (:trivialization, :direct)
            @test learnable(BiMap(7, 3; init = :eye, optim)) ≈ Matrix(I, 7, 3)
            U₀ = rand_stiefel(Float64, 7, 3)
            @test learnable(BiMap(7, 3; init = U₀, optim)) ≈ U₀
        end
        # a matrix of another size: its size is used, with a warning
        U₀ = rand_stiefel(Float64, 6, 2)
        l = @test_logs (:warn, r"do not match") BiMap(8, 3; init = U₀)
        @test dims(l) == (6, 2)
        # the initial matrix may have U_up = 0 (the chart is centered at the polar factor, not at I)
        U₀ = Matrix(I, 6, 6)[:, 3:5]
        @test learnable(BiMap(6, 3; init = U₀)) ≈ U₀
    end

    @testset "errors" begin
        @test_throws ArgumentError BiMap(3, 5)                       # p > N
        @test_throws ArgumentError BiMap(4, 0)
        @test_throws ArgumentError BiMap(4, 2; init = :foo)
        @test_throws ArgumentError BiMap(4, 2; init = randn(4, 2))   # not orthonormal
        @test_throws ArgumentError BiMap(4, 2; T = 0)
        @test_throws ArgumentError BiMap(4, 2; τ = 0)
        @test_throws ArgumentError BiMap(4, 2; θ = 0)
    end

    @testset "show" begin
        @test occursin("ALCP", sprint(show, BiMap(5, 2)))
        @test occursin("direct", sprint(show, BiMap(5, 2; optim = :direct)))
    end
end

# ==================================================================
@testset "Cayley parametrization: Phi, Phi_inv" begin

    @testset "orthonormality and round trip, $F, ($N,$p)" for F in (Float64, Float32), (N, p) in ((8, 3), (5, 5), (6, 1))
        S₁₁ = rand_orth(F, p)
        A = randn(F, p, p); B = randn(F, N - p, p)                  # A is not even skew
        U = Phi_inv(A, B, S₁₁)
        @test size(U) == (N, p)
        @test norm(U' * U - I) < 20 * otol(F)
        # Phi ∘ Phi_inv = id (up to the choice of the center point)
        U₀ = rand_stiefel(F, N, p)
        A₀, B₀, S₀ = Phi(U₀)
        @test norm(Phi_inv(A₀, B₀, S₀) - U₀) < otol(F)
        @test size(A₀) == (p, p) && size(B₀) == (N - p, p) && S₀' * S₀ ≈ I
    end

    @testset "Phi: A = 0, K in [1,2], block norm ≤ 1 (Alg. 2, Remark 2.3), ($N,$p)" for (N, p) in ((9, 4), (5, 5), (6, 1))
        for _ in 1:5
            U = rand_stiefel(Float64, N, p)
            A, B, S₁₁ = Phi(U)
            @test all(iszero, A)
            K = I + S₁₁' * U[1:p, :]
            @test K ≈ K'
            @test all(1 - 1e-10 .<= eigvals(Symmetric(K)) .<= 2 + 1e-10)
            nB = isempty(B) ? 0.0 : opnorm(B)
            @test opnorm(A) + nB <= 1 + 1e-10
        end
    end

    @testset "Eq. (4) and Eq. (2) with explicit N×N matrices" begin
        N, p = 7, 3
        Q = rand_orth(Float64, p)
        A = let X = randn(p, p); (X - X') / 2 end
        B = randn(N - p, p)
        V = [A -B'; B zeros(N - p, N - p)]                          # Eq. (1)
        S = [Q zeros(p, N - p); zeros(N - p, p) Matrix(I, N - p, N - p)]
        U = S * ((I - V) / (I + V)) * Matrix(I, N, p)               # Eq. (4)
        @test Phi_inv(A, B, Q) ≈ U
        S_le, S_ri = S[:, 1:p], S[:, p+1:end]
        K = I + S_le' * U
        @test 2 * (((K') \ ((U' * S_le - S_le' * U) / 2)) / K) ≈ A  atol = 1e-10   # A_S(U), Eq. (2)
        @test -S_ri' * U / K ≈ B                                    atol = 1e-10   # B_S(U), Eq. (2)
    end

    @testset "only Skew(A) acts" begin
        N, p = 7, 3
        S₁₁ = rand_orth(Float64, p); B = randn(N - p, p)
        A = randn(p, p)
        Sym = let X = randn(p, p); (X + X') / 2 end
        @test Phi_inv(A, B, S₁₁) ≈ Phi_inv((A - A') / 2, B, S₁₁)
        @test Phi_inv(A + Sym, B, S₁₁) ≈ Phi_inv(A, B, S₁₁)
    end

    @testset "Phi errors" begin
        @test_throws ArgumentError Phi(randn(2, 4))                  # p > N
        @test_throws ArgumentError Phi(randn(5, 2))                  # not orthonormal
    end

    @testset "far from the center the coordinates are large; Phi brings them back (Remark 2.3)" begin
        N, p = 8, 3
        S₁₁ = rand_orth(Float64, p)
        B = 50 .* randn(N - p, p)
        U = Phi_inv(zeros(p, p), B, S₁₁)
        @test norm(U' * U - I) < 1e-10                               # still on the manifold
        A′, B′, _ = Phi(U)
        @test opnorm(B) > 10 && opnorm(A′) + opnorm(B′) <= 1 + 1e-10
    end

    @testset "random walk in (A,B) never leaves the manifold" begin
        l = BiMap(10, 4)
        for _ in 1:200
            l.A .+= 0.5 .* randn(4, 4); l.B .+= 0.5 .* randn(6, 4)
            @test orthogonality_error(l) < 1e-8
        end
    end
end

# ==================================================================
@testset "forward map Y = UᵀXU" begin

    @testset "$F, ($N,$p)" for F in (Float64, Float32), (N, p) in ((8, 3), (5, 5), (6, 1))
        l = BiMap(N, p; type = F)
        drift!(l; scale = 0.5)
        U = learnable(l)
        X = spd_batch(F, N, 4)
        Y = l(X)
        @test size(Y) == (p, p, 4) && eltype(Y) == F
        for k in 1:4
            @test Y[:, :, k] ≈ U' * X[:, :, k] * U  rtol = 1e-4
            @test issymmetric(Y[:, :, k])                           # exactly, by the mirroring
            @test isposdef(Y[:, :, k])
        end
    end

    @testset "threaded = true gives the same result" begin
        X = spd_batch(Float64, 8, 13)
        l1 = BiMap(8, 3; threaded = false)
        l2 = BiMap(8, 3; threaded = true, init = learnable(l1))
        @test l1(X) ≈ l2(X)
    end

    @testset "p = N: isometry of the SPD manifold (spectrum preserved)" begin
        l = BiMap(6, 6); drift!(l; scale = 0.5)
        X = spd_batch(Float64, 6, 3)
        Y = l(X)
        for k in 1:3
            @test eigvals(Symmetric(Y[:, :, k])) ≈ eigvals(Symmetric(X[:, :, k]))
            @test logdet(Y[:, :, k]) ≈ logdet(X[:, :, k])
        end
    end

    @testset "direct parametrization applies l.U" begin
        l = BiMap(8, 3; optim = :direct)
        l.U .= rand_stiefel(Float64, 8, 3)
        X = spd_batch(Float64, 8, 2)
        @test l(X)[:, :, 2] ≈ l.U' * X[:, :, 2] * l.U
    end

    @testset "errors" begin
        l = BiMap(8, 3)
        @test_throws DimensionMismatch l(spd_batch(Float64, 7, 2))
        @test_throws MethodError l(spd_batch(Float32, 8, 2))        # type must match the layer
    end
end

# ==================================================================
@testset "chain rules" begin

    @testset "Phi_inv, ($N,$p)" for (N, p) in ((7, 3), (4, 4), (6, 1))
        A = randn(p, p); B = randn(N - p, p); S₁₁ = rand_orth(Float64, p)
        test_rrule(Phi_inv, A, B, S₁₁ ⊢ NoTangent(); check_inferred = false)
    end

    @testset "the cotangent of A is skew-symmetric" begin
        A = randn(3, 3); B = randn(4, 3); S₁₁ = rand_orth(Float64, 3)
        _, pb = rrule(Phi_inv, A, B, S₁₁)
        _, Ā, B̄, S̄ = pb(randn(7, 3))
        @test Ā == -Ā'
        @test S̄ isa NoTangent
    end

    @testset "bimap_batch, ($N,$p)" for (N, p) in ((6, 3), (4, 4))
        X = spd_batch(Float64, N, 3); U = rand_stiefel(Float64, N, p)
        test_rrule(bimap_sym, X, U; check_inferred = false)
    end

    @testset "bimap_batch, threaded pullback = serial pullback" begin
        X = spd_batch(Float64, 8, 11); U = rand_stiefel(Float64, 8, 3)
        ΔY = randn(3, 3, 11)
        _, pb1 = rrule(bimap_batch, X, U, false)
        _, pb2 = rrule(bimap_batch, X, U, true)
        @test pb1(ΔY)[2] ≈ pb2(ΔY)[2]
        @test pb1(ΔY)[3] ≈ pb2(ΔY)[3]
    end

    @testset "end to end with Flux.gradient (Zygote)" begin
        N, p, nb = 7, 3, 4
        X = spd_batch(Float64, N, nb); W = randn(p, p, nb)

        l = BiMap(N, p); drift!(l; scale = 0.5)
        f(l) = sum(W .* l(X))
        g = Flux.gradient(f, l)[1]
        @test g.A ≈ fd_grad(() -> f(l), l.A)  atol = 1e-6
        @test g.B ≈ fd_grad(() -> f(l), l.B)  atol = 1e-6
        @test g.A == -g.A'                                          # only Skew(A) acts
        @test isnothing(g.S₁₁)                                      # the center point is not trained

        gt = Flux.gradient(f, BiMap(N, p; threaded = true, init = learnable(l)))[1]
        @test gt.A ≈ Flux.gradient(f, BiMap(N, p; init = learnable(l)))[1].A

        ld = BiMap(N, p; optim = :direct)
        fd = Flux.gradient(l -> sum(W .* l(X)), ld)[1]
        @test fd.U ≈ fd_grad(() -> sum(W .* ld(X)), ld.U)  atol = 1e-6
    end

    @testset "trainable parameters are U, A, B only" begin
        l = BiMap(7, 3)
        st = Flux.setup(Adam(1e-2), l)
        @test st.A isa Flux.Optimisers.Leaf && st.B isa Flux.Optimisers.Leaf
        @test st.S₁₁ == () && st.U_old == ()                         # no state: not trainable
        S₁₁ = copy(l.S₁₁)
        Flux.update!(st, l, Flux.gradient(l -> sum(abs2, l(spd_batch(Float64, 7, 3))), l)[1])
        @test l.S₁₁ == S₁₁
        @test orthogonality_error(l) < otol(Float64)
    end
end

# ==================================================================
@testset "retract_stiefel!" begin

    @testset "$method, $F" for method in (:qr, :polar), F in (Float64, Float32)
        l = BiMap(9, 4; type = F, optim = :direct)
        U₀ = copy(l.U)
        l.U .+= F(0.05) .* randn(F, 9, 4)                            # leave the manifold
        @test orthogonality_error(l) > 1e-3
        @test retract_stiefel!(l; method) === nothing
        @test orthogonality_error(l) < otol(F)
        @test norm(l.U - U₀) < 0.5                                   # stays close
        Uc = copy(l.U)
        retract_stiefel!(l; method)                                  # idempotent on the manifold
        @test l.U ≈ Uc
    end

    @testset "properties of the two retractions" begin
        W = rand_stiefel(Float64, 9, 4) .+ 0.1 .* randn(9, 4)
        lq = BiMap(9, 4; optim = :direct); lq.U .= W; retract_stiefel!(lq; method = :qr)
        lp = BiMap(9, 4; optim = :direct); lp.U .= W; retract_stiefel!(lp; method = :polar)
        @test all(diag(lq.U' * W) .> 0)                              # QR keeps the signs of the columns
        @test norm(lp.U - W) <= norm(lq.U - W) + 1e-12               # polar = closest orthonormal matrix
        @test _bimap_qr(W)' * _bimap_qr(W) ≈ I
        @test _bimap_qr(W) ≈ lq.U
        P = svd(W); @test lp.U ≈ P.U * P.Vt
    end

    @testset "errors" begin
        @test_throws ArgumentError retract_stiefel!(BiMap(5, 2))                           # trivialization
        @test_throws ArgumentError retract_stiefel!(BiMap(5, 2; optim = :direct); method = :foo)
    end

    @testset "DA_BiMap retracts all the domains" begin
        da = DA_BiMap(3, 8 => 3; optim = :direct)
        for l in da.domains; l.U .+= 0.05 .* randn(8, 3); end
        @test all(orthogonality_error(l) > 1e-3 for l in da.domains)
        @test retract_stiefel!(da; method = :polar) === nothing
        @test all(orthogonality_error(l) < otol(Float64) for l in da.domains)
        @test_throws ArgumentError retract_stiefel!(DA_BiMap(2, 8 => 3))                    # trivialization
    end
end

# ==================================================================
@testset "recenter_stiefel!" begin

    @testset "single layer, $F, ($N,$p)" for F in (Float64, Float32), (N, p) in ((8, 3), (5, 5), (6, 1))
        l = BiMap(N, p; type = F)
        drift!(l; scale = 3.0)
        X = spd_batch(F, N, 3)
        U, Y, blk = learnable(l), l(X), block_norm(l)
        @test blk > 1
        l.alcp.usage = 5
        @test recenter_stiefel!(l) === nothing
        @test learnable(l) ≈ U  atol = 1e-4                         # U is unchanged ...
        @test l(X) ≈ Y  rtol = 1e-4                                  # ... and so is the output
        @test all(iszero, l.A)                                       # A = 0
        @test block_norm(l) <= 1 + 100 * eps(F)                      # Remark 2.3
        @test l.S₁₁' * l.S₁₁ ≈ I
        @test (l.alcp.ℓ, l.alcp.usage) == (1, 0)                     # ℓ += 1, usage reset
        recenter_stiefel!(l)
        @test l.alcp.ℓ == 2
        @test orthogonality_error(l) < otol(F)
    end

    @testset "p = N: the chart is centered at U" begin
        l = BiMap(5, 5); drift!(l; scale = 2.0)
        U = learnable(l)
        recenter_stiefel!(l)
        @test isempty(l.B) && all(iszero, l.A)
        @test l.S₁₁ ≈ U                                              # polar factor of an orthogonal matrix
    end

    @testset "p < N: B ≠ 0 after recentering, but ‖V‖_block ≤ 1" begin
        l = BiMap(8, 3); drift!(l; scale = 3.0)
        recenter_stiefel!(l)
        @test !all(iszero, l.B) && block_norm(l) <= 1 + 1e-10
    end

    @testset "direct parametrization" begin
        @test_throws ArgumentError recenter_stiefel!(BiMap(5, 2; optim = :direct))
    end

    @testset "containers and fallback" begin
        l1, l2 = BiMap(8, 4), BiMap(4, 3)
        drift!(l1, l2; scale = 3.0)
        U1, U2 = learnable(l1), learnable(l2)

        recenter_stiefel!((l1, abs, l2))                             # tuple: non-Stiefel elements are skipped
        @test (l1.alcp.ℓ, l2.alcp.ℓ) == (1, 1)
        recenter_stiefel!((a = l1, b = l2))                          # named tuple
        @test (l1.alcp.ℓ, l2.alcp.ℓ) == (2, 2)
        recenter_stiefel!(Chain(l1, l2))                             # Flux.Chain
        @test (l1.alcp.ℓ, l2.alcp.ℓ) == (3, 3)
        @test learnable(l1) ≈ U1 && learnable(l2) ≈ U2

        da = DA_BiMap(3, 8 => 3); drift!(da.domains...; scale = 3.0)
        Us = [learnable(l) for l in da.domains]
        @test recenter_stiefel!(da) === nothing                      # DA_BiMap: every domain
        @test all(l.alcp.ℓ == 1 && all(iszero, l.A) for l in da.domains)
        @test all(learnable(l) ≈ U for (l, U) in zip(da.domains, Us))

        @test recenter_stiefel!(abs) === nothing                     # any other object: no-op
        @test recenter_stiefel!(nothing) === nothing
    end
end

# ==================================================================
@testset "alcp_check! and block_norm" begin

    @testset "block_norm = ‖A‖₂ + ‖B‖₂ (Eq. 6)" begin
        l = BiMap(8, 3)
        A = let X = randn(3, 3); (X - X') / 2 end
        l.A .= A; l.B .= randn(5, 3)
        @test block_norm(l) ≈ opnorm(A) + opnorm(l.B)
        l.A .= randn(3, 3)                                           # only the skew part counts
        @test block_norm(l) ≈ opnorm((l.A - l.A') / 2) + opnorm(l.B)
        lN = BiMap(4, 4); lN.A .= A[1:3, 1:3] |> x -> [x zeros(3, 1); zeros(1, 4)]
        @test block_norm(lN) ≈ opnorm((lN.A - lN.A') / 2)            # p = N: B is empty
        @test_throws ArgumentError block_norm(BiMap(5, 2; optim = :direct))
    end

    @testset "threshold T, Eq. (17)" begin
        l = BiMap(8, 3; T = 1.5)
        @test block_norm(l) <= 1
        @test alcp_check!(l) == false && l.alcp.usage == 1           # below T: false; usage counted
        drift!(l)
        @test block_norm(l) > 1.5
        @test alcp_check!(l) == true && l.alcp.usage == 2            # η(0) = 0: no dwell time at the first center
        l.alcp.T = block_norm(l)                                     # strict inequality
        @test alcp_check!(l) == false
    end

    @testset "dwell time η(ℓ)" begin
        l = BiMap(8, 3; T = 1.5, τ = 1, θ = 2); drift!(l)
        l.alcp.ℓ = 3                                                 # η = 9
        res = [alcp_check!(l) for _ in 1:12]
        @test findfirst(res) == 9 && !any(res[1:8]) && all(res[9:12])
        l = BiMap(8, 3; T = 1.5, τ = 2, θ = 1); drift!(l)
        l.alcp.ℓ = 1                                                 # η = ⌊1/2⌋ = 0
        @test alcp_check!(l) == true
        l.alcp.ℓ = 4                                                 # η = 2
        l.alcp.usage = 0
        @test [alcp_check!(l) for _ in 1:3] == [false, true, true]
    end

    @testset "direct parametrization: nothing happens" begin
        l = BiMap(8, 3; optim = :direct)
        @test alcp_check!(l) == false && l.alcp.usage == 0
    end
end

# ==================================================================
@testset "recset_stiefel! (recenter + restart of the optimiser)" begin
    X = spd_batch(Float64, 8, 5)

    @testset "one layer and a Chain" begin
        net = make_net()
        opt = Flux.setup(Adam(1e-2), net)
        for _ in 1:3
            Flux.update!(opt, net, Flux.gradient(m -> loss_net(m, X), net)[1])
        end
        @test !iszero(opt.layers[1].B.state[1]) && !iszero(opt.layers[2].A.state[2])   # moments are populated
        drift!(net.layers...; scale = 2.0)
        U, Y = [learnable(l) for l in net.layers], net(X)

        @test recset_stiefel!(net, opt) === nothing
        @test all(learnable(l) ≈ u for (l, u) in zip(net.layers, U))   # U unchanged
        @test net(X) ≈ Y
        @test all(l.alcp.ℓ == 1 && l.alcp.usage == 0 && all(iszero, l.A) for l in net.layers)
        f = fresh(net, 1e-2)                                         # the state is as new, for A and B
        for k in 1:2
            @test opt.layers[k].A.state == f.layers[k].A.state
            @test opt.layers[k].B.state == f.layers[k].B.state
        end

        # the rule and its learning rate are kept
        Flux.adjust!(opt, 5e-4)
        recset_stiefel!(net, opt)
        @test opt.layers[1].A.rule.eta == 5e-4 && opt.layers[2].B.rule.eta == 5e-4
        # and the training goes on
        Flux.update!(opt, net, Flux.gradient(m -> loss_net(m, X), net)[1])
        @test all(orthogonality_error(l) < otol(Float64) for l in net.layers)
    end

    @testset "subtrees, tuples, vectors" begin
        net = make_net(); opt = Flux.setup(Adam(1e-3), net)
        recset_stiefel!(net.layers, opt.layers)                      # matching subtrees
        @test all(l.alcp.ℓ == 1 for l in net.layers)
        recset_stiefel!(net[1], opt.layers[1])                       # a single layer
        @test (net[1].alcp.ℓ, net[2].alcp.ℓ) == (2, 1)
        recset_stiefel!([net[1], net[2]], [opt.layers[1], opt.layers[2]])
        @test (net[1].alcp.ℓ, net[2].alcp.ℓ) == (3, 2)
        recset_stiefel!((net = net,), (net = opt,))                  # named tuple
        @test (net[1].alcp.ℓ, net[2].alcp.ℓ) == (4, 3)
    end

    @testset "layers that are not trivialized are left alone" begin
        net = Chain(BiMap(8 => 4; optim = :direct), BiMap(4 => 3))
        opt = Flux.setup(Adam(1e-3), net)
        for _ in 1:2
            Flux.update!(opt, net, Flux.gradient(m -> loss_net(m, X), net)[1])
        end
        stU = deepcopy(opt.layers[1].U.state)
        recset_stiefel!(net, opt)
        @test net[1].alcp.ℓ == 0 && net[2].alcp.ℓ == 1
        @test opt.layers[1].U.state == stU
    end

    @testset "DA_BiMap and a domain-aware model" begin
        dnet = make_dnet(); opt = Flux.setup(Adam(1e-3), dnet)
        da = dnet.spd_layers[1]
        recset_stiefel!(dnet, opt)
        @test all(l.alcp.ℓ == 1 for l in da.domains) && dnet.spd_layers[2].alcp.ℓ == 1
        recset_stiefel!(da, opt.spd_layers.layers[1])                # the DA_BiMap alone
        @test all(l.alcp.ℓ == 2 for l in da.domains)
    end

    @testset "mismatch between the model and the optimiser state" begin
        net = make_net(); opt = Flux.setup(Adam(1e-3), net)
        @test_throws ArgumentError recset_stiefel!(net[1], ())                       # state of a BiMap is not a NamedTuple
        @test_throws ArgumentError recset_stiefel!(net[1], (A = nothing,))           # no Leaf for A and B
        @test_throws ArgumentError recset_stiefel!(net, (layers = (opt.layers[1],),))  # wrong length
        @test_throws ArgumentError recset_stiefel!(net, (foo = 1,))                  # wrong field
        @test net[1].alcp.ℓ == 0                                                     # nothing was touched
    end

    @testset "fallback" begin
        @test recset_stiefel!(abs, ()) === nothing
        @test recset_stiefel!(randn(3), nothing) === nothing
    end
end

# ==================================================================
@testset "alcp!" begin
    X = spd_batch(Float64, 8, 5)

    @testset "below the threshold: only the usage counts advance" begin
        net = make_net(); opt = Flux.setup(Adam(1e-3), net)
        @test alcp!(net, opt) == 0
        @test all(l.alcp.usage == 1 && l.alcp.ℓ == 0 for l in net.layers)
    end

    @testset "recenters only the layers beyond the threshold" begin
        net = make_net(); opt = Flux.setup(Adam(1e-2), net)
        for _ in 1:3
            Flux.update!(opt, net, Flux.gradient(m -> loss_net(m, X), net)[1])
        end
        drift!(net[1])
        Y = net(X)
        @test block_norm(net[1]) > 1.5 && block_norm(net[2]) < 1.5
        @test alcp!(net, opt) == 1                                   # the number of recentered layers
        @test (net[1].alcp.ℓ, net[2].alcp.ℓ) == (1, 0)
        @test (net[1].alcp.usage, net[2].alcp.usage) == (0, 1)
        @test net(X) ≈ Y                                             # the model is unchanged
        @test block_norm(net[1]) <= 1 + 1e-10
        f = fresh(net, 1e-2)
        @test opt.layers[1].A.state == f.layers[1].A.state && opt.layers[1].B.state == f.layers[1].B.state
        @test opt.layers[2].B.state != f.layers[2].B.state           # optimiser of the other layer untouched
        @test alcp!(net, opt) == 0                                   # the chart is now well centered
    end

    @testset "dwell time" begin
        net = make_net(T = 1.5, τ = 1, θ = 2); opt = Flux.setup(Adam(1e-3), net)
        net[1].alcp.ℓ = 2                                            # η = 4
        drift!(net[1])
        n = [alcp!(net, opt) for _ in 1:6]
        @test n == [0, 0, 0, 1, 0, 0]                                # recentered at the 4th call, then not again
    end

    @testset "layers that are not trivialized are ignored" begin
        net = Chain(BiMap(8 => 4; optim = :direct), BiMap(4 => 3)); opt = Flux.setup(Adam(1e-3), net)
        @test alcp!(net, opt) == 0
        @test (net[1].alcp.usage, net[2].alcp.usage) == (0, 1)
    end

    @testset "subtrees" begin
        net = make_net(); opt = Flux.setup(Adam(1e-3), net)
        drift!(net[2])
        @test alcp!(net.layers, opt.layers) == 1
        @test alcp!(net[1], opt.layers[1]) == 0
    end

    @testset "no layer on the Stiefel manifold: warning and no effect" begin
        m = Chain(Flux.f64(Dense(3 => 2)), abs); st = Flux.setup(Adam(1e-3), m)
        n = @test_logs (:warn, r"no layer optimized on the Stiefel manifold") alcp!(m, st)
        @test n == 0
    end

    @testset "mismatch between the model and the optimiser state" begin
        net = make_net(); opt = Flux.setup(Adam(1e-3), net)
        @test_throws ArgumentError alcp!(net[1], (A = nothing,))
        @test_throws ArgumentError alcp!(net, (layers = (opt.layers[1],),))
        @test net[1].alcp.usage == 0                                  # counters not touched by a failed call
    end

    @testset "domain-aware: keyword `domain`" begin
        dnet = make_dnet(); opt = Flux.setup(Adam(1e-3), dnet)
        da, shared = dnet.spd_layers[1], dnet.spd_layers[2]
        drift!(da.domains[1], da.domains[2], shared)

        # only the layer of domain 2 and the shared layer are visited
        @test alcp!(dnet, opt; domain = 2) == 2
        @test [l.alcp.usage for l in da.domains] == [0, 0, 0] .+ [0, 0, 0]
        @test [l.alcp.ℓ for l in da.domains] == [0, 1, 0]
        @test shared.alcp.ℓ == 1
        # the counters of the idle domains did not advance; the others did
        dnet = make_dnet(); opt = Flux.setup(Adam(1e-3), dnet); da = dnet.spd_layers[1]
        @test alcp!(dnet, opt; domain = 3) == 0
        @test [l.alcp.usage for l in da.domains] == [0, 0, 1] && dnet.spd_layers[2].alcp.usage == 1

        # without `domain` all the domains are visited
        drift!(da.domains...)
        @test alcp!(dnet, opt) == 3
        @test all(l.alcp.ℓ == 1 for l in da.domains)

        @test_throws ArgumentError alcp!(dnet, opt; domain = 4)
        @test_throws ArgumentError alcp!(dnet, opt; domain = 0)
        @test alcp!(make_net(), Flux.setup(Adam(1e-3), make_net()); domain = 7) == 0   # ignored without DA_BiMap
    end

    @testset "premise of `domain`: idle domains get no update" begin
        dnet = make_dnet(); opt = Flux.setup(Adam(1e-2), dnet); da = dnet.spd_layers[1]
        X = spd_batch(Float64, 8, 5)
        B₁, B₃ = copy(da.domains[1].B), copy(da.domains[3].B)
        for _ in 1:3
            Flux.update!(opt, dnet, Flux.gradient(m -> loss_dnet(m, X, 2), dnet)[1])
        end
        @test da.domains[1].B == B₁ && da.domains[3].B == B₃
        @test all(iszero, opt.spd_layers.layers[1].domains[1].B.state[1])
        @test !all(iszero, opt.spd_layers.layers[1].domains[2].B.state[1])
    end
end

# ==================================================================
@testset "update_alcp!" begin
    X = spd_batch(Float64, 8, 5)

    @testset "returns what Flux.update! returns; alcp=false is Flux.update!" begin
        net1 = make_net(); net2 = deepcopy(net1)
        o1 = Flux.setup(Adam(1e-2), net1); o2 = Flux.setup(Adam(1e-2), net2)
        r = update_alcp!(o1, net1, Flux.gradient(m -> loss_net(m, X), net1)[1]; alcp = false)
        Flux.update!(o2, net2, Flux.gradient(m -> loss_net(m, X), net2)[1])
        @test r isa Tuple && length(r) == 2
        @test all(l1.A == l2.A && l1.B == l2.B for (l1, l2) in zip(net1.layers, net2.layers))
        @test all(l.alcp.usage == 0 for l in net1.layers)            # alcp! was not called
        @test all(learnable(a) ≈ learnable(b) for (a, b) in zip(r[2].layers, net1.layers))
    end

    @testset "default: alcp! is called after the update" begin
        net1 = make_net(T = 1e6); net2 = deepcopy(net1)             # T huge: the update is a plain update
        o1 = Flux.setup(Adam(1e-2), net1); o2 = Flux.setup(Adam(1e-2), net2)
        update_alcp!(o1, net1, Flux.gradient(m -> loss_net(m, X), net1)[1])
        Flux.update!(o2, net2, Flux.gradient(m -> loss_net(m, X), net2)[1])
        @test all(l1.A == l2.A && l1.B == l2.B for (l1, l2) in zip(net1.layers, net2.layers))
        @test all(l.alcp.usage == 1 && l.alcp.ℓ == 0 for l in net1.layers)
    end

    @testset "recentering and restart after the update" begin
        # T tiny and η = 0: the layers are recentered at every call
        net1 = make_net(T = 1e-9, τ = 1000); net2 = deepcopy(net1)
        o1 = Flux.setup(Adam(1e-2), net1); o2 = Flux.setup(Adam(1e-2), net2)
        t, m = o1, net1
        for step in 1:3
            g1 = Flux.gradient(m -> loss_net(m, X), net1)[1]
            g2 = Flux.gradient(m -> loss_net(m, X), net2)[1]
            update_alcp!(o1, net1, g1)
            Flux.update!(o2, net2, g2)
            # the recentered model is the same function as the plain-updated model, ...
            @test all(learnable(a) ≈ learnable(b) for (a, b) in zip(net1.layers, net2.layers))  skip = step > 1
            @test all(l.alcp.ℓ == step && l.alcp.usage == 0 && all(iszero, l.A) for l in net1.layers)
            # ... and the optimiser state of A and B has been restarted
            f = fresh(net1, 1e-2)
            @test all(o1.layers[k].A.state == f.layers[k].A.state for k in 1:2)
            @test all(o1.layers[k].B.state == f.layers[k].B.state for k in 1:2)
        end
        @test all(orthogonality_error(l) < otol(Float64) for l in net1.layers)
    end

    @testset "chaining the returned tree and model" begin
        net = make_net(T = 1e-9, τ = 1000); opt = Flux.setup(Adam(1e-2), net)
        t, m = opt, net
        for _ in 1:3
            t, m = update_alcp!(t, m, Flux.gradient(m -> loss_net(m, X), m)[1])
        end
        @test all(l.alcp.ℓ == 3 for l in net.layers)
    end

    @testset "domain-aware, keyword `domain`" begin
        dnet = make_dnet(T = 1e-9, τ = 1000); opt = Flux.setup(Adam(1e-2), dnet)
        da = dnet.spd_layers[1]
        update_alcp!(opt, dnet, Flux.gradient(m -> loss_dnet(m, X, 2), dnet)[1]; domain = 2)
        @test [l.alcp.ℓ for l in da.domains] == [0, 1, 0]            # only the domain of the batch
        @test dnet.spd_layers[2].alcp.ℓ == 1                         # and the shared layer
        update_alcp!(opt, dnet, Flux.gradient(m -> loss_dnet(m, X, 1), dnet)[1])   # no `domain`: all the domains
        @test [l.alcp.ℓ for l in da.domains] == [1, 2, 1]
    end

    @testset "Float32" begin
        net = make_net(type = Float32, T = 1e-6, τ = 1000)
        X32 = spd_batch(Float32, 8, 5); opt = Flux.setup(Adam(1f-2), net)
        for _ in 1:3
            update_alcp!(opt, net, Flux.gradient(m -> loss_net(m, X32), net)[1])
        end
        @test all(l.alcp.ℓ == 3 for l in net.layers)
        @test all(orthogonality_error(l) < 1f-4 for l in net.layers)
    end
end

# ==================================================================
@testset "training with ALCP" begin
    # learn U so that UᵀXU reproduces the output of a target layer
    N, p = 8, 3
    X = spd_batch(Float64, N, 16)
    Yt = bimap_batch(X, rand_stiefel(Float64, N, p), false)
    loss(l) = sum(abs2, l(X) .- Yt) / length(Yt)

    function train!(l; alcp, steps = 150)
        opt = Flux.setup(Adam(5e-2), l)
        l0 = loss(l)
        for _ in 1:steps
            update_alcp!(opt, l, Flux.gradient(loss, l)[1]; alcp)
        end
        return l0, loss(l)
    end

    Random.seed!(7)
    U₀ = rand_stiefel(Float64, N, p)
    for alcp in (false, true)
        l = BiMap(N, p; init = U₀, T = 1.05)
        l0, l1 = train!(l; alcp)
        @test l1 < 0.1 * l0                                          # the loss decreases
        @test orthogonality_error(l) < 1e-8                          # U stays on the Stiefel manifold
        alcp ? (@test l.alcp.ℓ >= 1 && block_norm(l) < 10) : (@test l.alcp.ℓ == 0)
    end
end

end # BiMap