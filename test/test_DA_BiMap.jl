# ==============================================================
#   Test unit for DA_BiMap
#   Container of `ndomains` BiMap layers, one per domain (each tested on its own in
#   test_BiMap.jl). Here we test:
#     - the constructors (the four methods, the options, the errors);
#     - the forward pass, which delegates to the layer of the domain, and the gradients;
#     - the behavior of the functions of the Stiefel manifold when applied to a DA_BiMap:
#         recenter_stiefel!, retract_stiefel!, recset_stiefel!, alcp!, update_alcp!
#
#   Assumes (as in runtests.jl): Test, LinearAlgebra, Random, Flux, Zygote,
#   FluxSPDlayers are loaded; the symbols listed in the header of runtests.jl are
#   imported from FluxSPDlayers (bimap_batch, Phi, Phi_inv, block_norm, alcp_check!,
#   η, orthogonality_error, _bimap_qr, _istriv); `random_spd_batch` is defined.
#   The Flux extension (FluxSPDlayersFluxExt) is active since Flux is loaded.
# ==============================================================

# ------------------------------------------------------------
# Helpers (prefixed `da_` to avoid clashes with other test files)
# ------------------------------------------------------------

# Random n×p matrix with orthonormal columns
da_randU(::Type{T}, n, p) where {T} = Matrix{T}(Matrix(qr(randn(T, n, p)).Q)[:, 1:p])
da_randU(n, p) = da_randU(Float64, n, p)

# Independent forward pass Y_k = Uᵀ X_k U
function da_expected(X::AbstractArray{T,3}, U) where {T}
    p = size(U, 2)
    Y = zeros(T, p, p, size(X, 3))
    for k in axes(X, 3)
        Y[:, :, k] = U' * X[:, :, k] * U
    end
    return Y
end

# Make the block norm of a trivialized BiMap equal to `target` (A = 0, ‖B‖₂ = target)
function da_inflate!(l::BiMap, target)
    l.A .= 0
    isempty(l.B) || (l.B .*= target / opnorm(l.B))
    return l
end

# One training step on a batch of domain d; the optional keyword arguments go to update_alcp!
function da_step!(model, st, X, d; alcp = true, domain = nothing)
    _, g = Flux.withgradient(m -> sum(abs2, m(X, d)), model)
    update_alcp!(st, model, g[1]; alcp = alcp, domain = domain)
    return nothing
end

# true if a gradient component is absent or identically zero
da_nograd(g) = g === nothing ||
    (g isa Union{Tuple,NamedTuple} ? all(da_nograd, values(g)) :
     g isa AbstractArray{<:Number} ? all(iszero, g) :
     g isa Number ? iszero(g) : false)

da_usages(l::DA_BiMap) = [d.alcp.usage for d in l.domains]
da_ells(l::DA_BiMap)   = [d.alcp.ℓ for d in l.domains]

# ------------------------------------------------------------
# DA_BiMap tests
# ------------------------------------------------------------

@testset "DA_BiMap" begin

    Random.seed!(1234)

    # ========================================================
    @testset "Constructors" begin

        # 1) same N and p for all the domains
        l = DA_BiMap(3, 5, 3)
        @test l isa DA_BiMap{Float64}
        @test l isa FluxSPDlayers.DomainAwareLayer
        @test l.ndomains == 3
        @test length(l.domains) == 3
        @test l.domains isa Vector{BiMap{Float64}}
        for d in 1:3
            @test l.domains[d].n == 5 && l.domains[d].p == 3
            @test _istriv(l.domains[d])
            @test orthogonality_error(l.domains[d]) < 1e-12
        end

        # Pair syntax
        lp = DA_BiMap(3, 5 => 3)
        @test lp.ndomains == 3
        @test all(d -> d.n == 5 && d.p == 3, lp.domains)

        # 2) one input order per domain, same p
        l2 = DA_BiMap(3, [4, 5, 6], 2)
        @test [d.n for d in l2.domains] == [4, 5, 6]
        @test all(d -> d.p == 2, l2.domains)

        # 3) same input order, one p per domain
        l3 = DA_BiMap(3, 6, [2, 3, 4])
        @test all(d -> d.n == 6, l3.domains)
        @test [d.p for d in l3.domains] == [2, 3, 4]

        # 4) one N and one p per domain
        l4 = DA_BiMap(3, [4, 5, 6], [2, 3, 4])
        @test [d.n for d in l4.domains] == [4, 5, 6]
        @test [d.p for d in l4.domains] == [2, 3, 4]

        # a single domain
        l1 = DA_BiMap(1, 4, 2)
        @test l1.ndomains == 1 && length(l1.domains) == 1

        # p = N is allowed
        @test DA_BiMap(2, 4, 4).domains[1].p == 4

        # the options are passed unchanged to every domain
        lo = DA_BiMap(3, 5, 2; optim = :direct, threaded = true, T = 2.0, τ = 3, θ = 2)
        for d in lo.domains
            @test d.optim === :direct && !_istriv(d)
            @test d.threaded
            @test d.alcp.T == 2.0 && d.alcp.τ == 3 && d.alcp.θ == 2
            @test size(d.U) == (5, 2)
        end
        lt = DA_BiMap(2, 5, 2; T = 0.5, τ = 2, θ = 3, threaded = true)
        for d in lt.domains
            @test _istriv(d) && d.threaded
            @test d.alcp.T == 0.5 && d.alcp.τ == 2 && d.alcp.θ == 3
        end

        # Float32
        l32 = DA_BiMap(2, 5, 3; type = Float32)
        @test l32 isa DA_BiMap{Float32}
        for d in l32.domains
            @test d isa BiMap{Float32}
            @test eltype(d.A) == Float32 && eltype(d.B) == Float32
            @test eltype(learnable(d).U) == Float32
        end

        # init = :eye for all the domains
        le = DA_BiMap(2, [5, 6], [3, 2]; init = :eye)
        @test learnable(le.domains[1]).U ≈ [Matrix(1.0I, 3, 3); zeros(2, 3)]
        @test learnable(le.domains[2]).U ≈ [Matrix(1.0I, 2, 2); zeros(4, 2)]

        # init = a matrix, used for all the domains (all of the same size)
        U0 = da_randU(5, 3)
        lm = DA_BiMap(3, 5, 3; init = U0)
        for d in lm.domains
            @test learnable(d).U ≈ U0
        end
        # each domain has its own copy: changing one does not change the others
        lm.domains[1].B .*= 2
        @test learnable(lm.domains[2]).U ≈ U0

        # the matrices are converted to `type`
        lmf = DA_BiMap(2, 5, 3; type = Float32, init = U0)
        @test eltype(learnable(lmf.domains[1]).U) == Float32
        @test learnable(lmf.domains[1]).U ≈ Float32.(U0) atol = 1e-4

        # init = a vector, one element per domain, symbols and matrices can be mixed
        U2 = da_randU(5, 3)
        lv = DA_BiMap(3, [4, 5, 6], [2, 3, 2]; init = [:eye, U2, :rand])
        @test learnable(lv.domains[1]).U ≈ [Matrix(1.0I, 2, 2); zeros(2, 2)]
        @test learnable(lv.domains[2]).U ≈ U2
        @test size(learnable(lv.domains[3]).U) == (6, 2)
        @test orthogonality_error(lv.domains[3]) < 1e-12

        # the same optional parameters in the direct parametrization: init is honored
        ldv = DA_BiMap(2, [4, 5], [2, 3]; init = [:eye, U2], optim = :direct)
        @test ldv.domains[1].U ≈ [Matrix(1.0I, 2, 2); zeros(2, 2)]
        @test ldv.domains[2].U ≈ U2

        # random initializations differ across domains; the ALCP states are distinct objects
        lr = DA_BiMap(2, 6, 3)
        @test norm(learnable(lr.domains[1]).U - learnable(lr.domains[2]).U) > 1e-6
        @test lr.domains[1].alcp !== lr.domains[2].alcp
        lr.domains[1].alcp.T = 9.0; lr.domains[1].alcp.ℓ = 4
        @test lr.domains[2].alcp.T == 1.5 && lr.domains[2].alcp.ℓ == 0

        # ---- invalid arguments
        @test_throws ArgumentError DA_BiMap(0, 4, 2)
        @test_throws ArgumentError DA_BiMap(-1, 4, 2)
        @test_throws ArgumentError DA_BiMap(3, [4, 5], 2)               # wrong length of Ns
        @test_throws ArgumentError DA_BiMap(3, 4, [2, 3])               # wrong length of ps
        @test_throws ArgumentError DA_BiMap(2, [4, 5, 6], [2, 3])
        @test_throws ArgumentError DA_BiMap(2, [4, 3], [2, 5])          # p > N for domain 2
        @test_throws ArgumentError DA_BiMap(2, 4, [2, 0])               # p = 0
        @test_throws ArgumentError DA_BiMap(2, 3, 5)                    # p > N
        @test_throws ArgumentError DA_BiMap(2, 4, 2; init = :unknown)
        @test_throws ArgumentError DA_BiMap(2, 4, 2; init = da_randU(5, 2))       # size does not match
        @test_throws ArgumentError DA_BiMap(2, [4, 5], 2; init = da_randU(4, 2)) # matches domain 1 only
        @test_throws ArgumentError DA_BiMap(2, [4, 5], [2, 3]; init = [:eye, da_randU(4, 3)])
        @test_throws ArgumentError DA_BiMap(2, 4, 2; init = randn(4, 2))          # not orthonormal
        @test_throws ArgumentError DA_BiMap(2, 4, 2; init = Any[:rand, 3])        # neither symbol nor matrix
        @test_throws ArgumentError DA_BiMap(3, 4, 2; init = [:rand, :eye])        # vector of the wrong length
        @test_throws ArgumentError DA_BiMap(2, 4, 2; T = 0)
        @test_throws ArgumentError DA_BiMap(2, 4, 2; τ = 0)
        @test_throws ArgumentError DA_BiMap(2, 4, 2; θ = 0)
    end

    # ========================================================
    @testset "Metadata: show, Flux" begin
        l = DA_BiMap(3, 5, 2)
        s = sprint(show, l)
        @test occursin("DA_BiMap", s)
        @test occursin("Float64", s)
        @test occursin("3 BiMap components", s)
        @test occursin("Float32", sprint(show, DA_BiMap(2, 5, 2; type = Float32)))

        # only the domains are trainable
        @test keys(Flux.trainable(l)) == (:domains,)
        @test Flux.trainable(l).domains === l.domains

        # the optimizer state mirrors the domains; each trivialized domain holds the leaves of A and B
        st = Flux.setup(Flux.Adam(0.01), l)
        @test haskey(st, :domains)
        @test length(st.domains) == 3
        for d in 1:3
            @test st.domains[d].A isa Flux.Optimisers.Leaf
            @test st.domains[d].B isa Flux.Optimisers.Leaf
        end
        std = Flux.setup(Flux.Adam(0.01), DA_BiMap(2, 5, 2; optim = :direct))
        @test std.domains[1].U isa Flux.Optimisers.Leaf

        # isstiefel
        @test FluxSPDlayers.isstiefel(l) == true
    end

    # ========================================================
    @testset "Forward pass" begin
        nb = 4
        Ns, ps = [4, 5, 6], [2, 3, 4]
        l = DA_BiMap(3, Ns, ps)
        for d in 1:3
            l.domains[d].A .= randn(ps[d], ps[d])
            l.domains[d].B .= randn(Ns[d] - ps[d], ps[d])
        end

        for d in 1:3
            X = random_spd_batch(Float64, Ns[d], nb)
            Y = l(X, d)
            @test size(Y) == (ps[d], ps[d], nb)
            @test eltype(Y) == Float64

            # delegates to the layer of the domain
            @test Y == l.domains[d](X)
            @test Y ≈ da_expected(X, learnable(l.domains[d]).U)

            for k in 1:nb
                @test issymmetric(Y[:, :, k])
                @test isposdef(Symmetric(Y[:, :, k]))
            end
        end

        # domains of the same size have different transformations
        lsame = DA_BiMap(2, 5, 2)
        Xs = random_spd_batch(Float64, 5, 3)
        @test norm(lsame(Xs, 1) - lsame(Xs, 2)) > 1e-6

        # input not mutated
        X = random_spd_batch(Float64, Ns[2], nb)
        Xc = copy(X)
        Y = l(X, 2); Y .= 0
        @test X == Xc

        # invalid domain id
        @test_throws ArgumentError l(X, 0)
        @test_throws ArgumentError l(X, 4)
        @test_throws ArgumentError l(X, -1)
        # the domain is required
        @test_throws MethodError l(X)
        # the input order must match the domain
        @test_throws DimensionMismatch l(random_spd_batch(Float64, Ns[1], 2), 2)
        # the floating-point type must match
        @test_throws MethodError l(random_spd_batch(Float32, Ns[2], 2), 2)

        # empty batch, views, threaded
        @test size(l(zeros(Ns[2], Ns[2], 0), 2)) == (ps[2], ps[2], 0)
        Xbig = random_spd_batch(Float64, Ns[3], 6)
        @test l(@view(Xbig[:, :, 2:5]), 3) ≈ l(Xbig[:, :, 2:5], 3)
        lth = DA_BiMap(2, [4, 5], [2, 3]; threaded = true)
        lsr = DA_BiMap(2, [4, 5], [2, 3]; init = [learnable(lth.domains[1]).U, learnable(lth.domains[2]).U])
        Xt = random_spd_batch(Float64, 5, 20)
        @test lth(Xt, 2) ≈ lsr(Xt, 2)

        # direct parametrization
        ld = DA_BiMap(2, [4, 5], [2, 3]; optim = :direct)
        for d in 1:2
            Xd = random_spd_batch(Float64, [4, 5][d], 3)
            @test ld(Xd, d) ≈ da_expected(Xd, ld.domains[d].U)
        end

        # Float32
        l32 = DA_BiMap(2, [4, 5], [2, 3]; type = Float32)
        X32 = random_spd_batch(Float32, 5, 2)
        Y32 = l32(X32, 2)
        @test eltype(Y32) == Float32
        @test size(Y32) == (3, 3, 2)
        @test all(isfinite, Y32)

        # a two-stage model built with two DA_BiMap layers (domain-aware reduction 6 → 4 → 2)
        l1 = DA_BiMap(2, 6, 4); l2 = DA_BiMap(2, 4, 2)
        Xc6 = random_spd_batch(Float64, 6, 3)
        Yc = l2(l1(Xc6, 2), 2)
        @test size(Yc) == (2, 2, 3)
        for k in 1:3
            @test isposdef(Symmetric(Yc[:, :, k]))
        end
    end

    # ========================================================
    @testset "Gradients: only the layer of the domain of the batch receives a gradient" begin
        Ns, ps = [4, 5, 6], [2, 3, 2]
        l = DA_BiMap(3, Ns, ps)
        for d in 1:3
            l.domains[d].A .= 0.5 .* randn(ps[d], ps[d])
            l.domains[d].B .= 0.5 .* randn(Ns[d] - ps[d], ps[d])
        end

        for d in 1:3
            X = random_spd_batch(Float64, Ns[d], 4)
            value, grads = Flux.withgradient(m -> sum(abs2, m(X, d)), l)
            g = grads[1]
            @test value ≈ sum(abs2, l(X, d))

            # the gradient of the layer of domain d is that of the BiMap layer alone
            _, gs = Flux.withgradient(m -> sum(abs2, m(X)), l.domains[d])
            @test g.domains[d].A ≈ gs[1].A
            @test g.domains[d].B ≈ gs[1].B
            @test any(!iszero, g.domains[d].B)

            # the other domains receive no gradient
            for k in 1:3
                k == d || @test da_nograd(g.domains[k])
            end

            # gradient with respect to the input
            gX = Zygote.gradient(x -> sum(abs2, l(x, d)), X)[1]
            gXs = Zygote.gradient(x -> sum(abs2, l.domains[d](x)), X)[1]
            @test gX ≈ gXs
        end

        # direct parametrization
        ld = DA_BiMap(2, [4, 5], [2, 3]; optim = :direct)
        Xd = random_spd_batch(Float64, 5, 4)
        _, gd = Flux.withgradient(m -> sum(abs2, m(Xd, 2)), ld)
        _, gds = Flux.withgradient(m -> sum(abs2, m(Xd)), ld.domains[2])
        @test gd[1].domains[2].U ≈ gds[1].U
        @test da_nograd(gd[1].domains[1])

        # an update on a batch of domain d changes only the parameters of the layer of domain d
        l = DA_BiMap(3, [4, 5, 6], [2, 3, 2])
        st = Flux.setup(Flux.Adam(0.01), l)
        before = [(copy(dd.A), copy(dd.B)) for dd in l.domains]
        X = random_spd_batch(Float64, 5, 4)
        _, g = Flux.withgradient(m -> sum(abs2, m(X, 2)), l)
        Flux.update!(st, l, g[1])
        @test l.domains[2].B != before[2][2]
        @test l.domains[1].A == before[1][1] && l.domains[1].B == before[1][2]
        @test l.domains[3].A == before[3][1] && l.domains[3].B == before[3][2]
        # and the moments of the optimizer of the other domains remain zero
        @test all(iszero, st.domains[1].B.state[1]) && all(iszero, st.domains[3].B.state[1])
        @test any(!iszero, st.domains[2].B.state[1])
        for dd in l.domains
            @test orthogonality_error(dd) < 1e-10
        end
    end

    # ========================================================
    @testset "recenter_stiefel!" begin
        Ns, ps = [5, 6, 7], [2, 3, 4]
        l = DA_BiMap(3, Ns, ps)
        for d in 1:3
            l.domains[d].A .= randn(ps[d], ps[d])
            l.domains[d].B .= 4 .* randn(Ns[d] - ps[d], ps[d])
            l.domains[d].alcp.usage = 5
        end
        Us = [learnable(dd).U for dd in l.domains]
        Xs = [random_spd_batch(Float64, Ns[d], 3) for d in 1:3]
        Ys = [l(Xs[d], d) for d in 1:3]
        @test all(dd -> block_norm(dd) > 1, l.domains)

        ret = recenter_stiefel!(l)
        @test ret === nothing

        for d in 1:3
            dd = l.domains[d]
            @test learnable(dd).U ≈ Us[d] atol = 1e-9            # the layers are unchanged
            @test l(Xs[d], d) ≈ Ys[d] atol = 1e-8
            @test dd.A ≈ zeros(ps[d], ps[d]) atol = 1e-10
            @test block_norm(dd) ≤ 1 + 1e-10
            @test dd.alcp.ℓ == 1 && dd.alcp.usage == 0
            @test orthogonality_error(dd) < 1e-10
        end

        # again: every domain advances its own ℓ
        l.domains[2].alcp.ℓ = 5
        recenter_stiefel!(l)
        @test da_ells(l) == [2, 6, 2]

        # direct parametrization: the layers must be trivialized
        @test_throws ArgumentError recenter_stiefel!(DA_BiMap(2, 4, 2; optim = :direct))

        # inside a Chain and a tuple, the DA_BiMap layer is recentered
        la = DA_BiMap(2, 5, 3)
        la.domains[1].B .*= 4; la.domains[2].B .*= 4
        recenter_stiefel!(Flux.Chain(la, ReEig()))
        @test da_ells(la) == [1, 1]
        recenter_stiefel!((la, ReEig()))
        @test da_ells(la) == [2, 2]

        # Float32
        l32 = DA_BiMap(2, 5, 2; type = Float32)
        for dd in l32.domains; dd.B .= Float32.(3 .* randn(3, 2)); end
        U32 = [learnable(dd).U for dd in l32.domains]
        recenter_stiefel!(l32)
        for d in 1:2
            @test learnable(l32.domains[d]).U ≈ U32[d] atol = 1e-4
            @test eltype(l32.domains[d].B) == Float32
        end
    end

    # ========================================================
    @testset "retract_stiefel!" begin
        Ns, ps = [5, 6, 4], [2, 3, 4]

        for method in (:qr, :polar)
            l = DA_BiMap(3, Ns, ps; optim = :direct)
            for dd in l.domains
                dd.U .+= 0.3 .* randn(size(dd.U))
            end
            @test all(dd -> orthogonality_error(dd) > 1e-2, l.domains)
            ret = retract_stiefel!(l; method = method)
            @test ret === nothing
            for dd in l.domains
                @test orthogonality_error(dd) < 1e-12
            end
        end

        # the method is applied to every domain (compare with the BiMap function on a copy)
        l = DA_BiMap(2, [5, 6], [2, 3]; optim = :direct)
        for dd in l.domains; dd.U .+= 0.3 .* randn(size(dd.U)); end
        W = [copy(dd.U) for dd in l.domains]
        retract_stiefel!(l)                                             # default: :qr
        for d in 1:2
            @test l.domains[d].U ≈ _bimap_qr(W[d])
        end
        for d in 1:2; l.domains[d].U .= W[d]; end
        retract_stiefel!(l; method = :polar)
        for d in 1:2
            S = svd(W[d])
            @test l.domains[d].U ≈ S.U * S.Vt
        end

        # orthonormal matrices are fixed points
        lf = DA_BiMap(2, 5, 3; optim = :direct)
        U0 = [copy(dd.U) for dd in lf.domains]
        retract_stiefel!(lf)
        for d in 1:2
            @test lf.domains[d].U ≈ U0[d] atol = 1e-12
        end

        # errors
        @test_throws ArgumentError retract_stiefel!(DA_BiMap(2, 5, 3); method = :qr)       # trivialized
        @test_throws ArgumentError retract_stiefel!(DA_BiMap(2, 5, 3; optim = :direct); method = :svd)

        # Float32
        l32 = DA_BiMap(2, 5, 3; type = Float32, optim = :direct)
        for dd in l32.domains; dd.U .+= Float32(0.3) .* randn(Float32, 5, 3); end
        retract_stiefel!(l32)
        for dd in l32.domains
            @test eltype(dd.U) == Float32
            @test orthogonality_error(dd) < 1e-5
        end
    end

    # ========================================================
    @testset "recset_stiefel!" begin
        Ns, ps = [5, 6, 7], [2, 3, 4]
        rule = Flux.Adam(0.01)
        l = DA_BiMap(3, Ns, ps)
        st = Flux.setup(rule, l)
        Xs = [random_spd_batch(Float64, Ns[d], 4) for d in 1:3]

        # accumulate moments in every domain
        for d in 1:3, _ in 1:2
            da_step!(l, st, Xs[d], d; alcp = false)
        end
        for d in 1:3
            @test any(!iszero, st.domains[d].A.state[1]) && any(!iszero, st.domains[d].B.state[1])
        end

        for dd in l.domains; dd.alcp.usage = 5; end
        Us = [learnable(dd).U for dd in l.domains]
        Ys = [l(Xs[d], d) for d in 1:3]
        ret = recset_stiefel!(l, st)
        @test ret === nothing

        for d in 1:3
            dd = l.domains[d]
            @test dd.alcp.ℓ == 1 && dd.alcp.usage == 0
            @test dd.A ≈ zeros(ps[d], ps[d]) atol = 1e-10
            @test learnable(dd).U ≈ Us[d] atol = 1e-9
            @test l(Xs[d], d) ≈ Ys[d] atol = 1e-8
            # optimizer restarted for every domain, rule kept
            for leaf in (st.domains[d].A, st.domains[d].B)
                @test all(iszero, leaf.state[1]) && all(iszero, leaf.state[2])
                @test leaf.state[3] == leaf.rule.beta
                @test leaf.rule === rule
            end
            @test size(st.domains[d].B.state[1]) == size(dd.B)
        end

        # training continues normally
        da_step!(l, st, Xs[2], 2; alcp = false)
        @test any(!iszero, st.domains[2].B.state[1])
        @test all(iszero, st.domains[1].B.state[1])

        # inside a larger model (named tuple), together with a plain BiMap
        model = (da = DA_BiMap(2, 5, 3), act = ReEig(), bm = BiMap(5, 3))
        stm = Flux.setup(rule, model)
        recset_stiefel!(model, stm)
        @test da_ells(model.da) == [1, 1]
        @test model.bm.alcp.ℓ == 1

        # a Chain holding a DA_BiMap
        ch = Flux.Chain(DA_BiMap(2, 5, 3), ReEig())
        stc = Flux.setup(rule, ch)
        recset_stiefel!(ch, stc)
        @test da_ells(ch.layers[1]) == [1, 1]

        # direct parametrization: nothing is done
        ld = DA_BiMap(2, 5, 3; optim = :direct)
        Ud = [copy(dd.U) for dd in ld.domains]
        @test recset_stiefel!(ld, Flux.setup(rule, ld)) === nothing
        @test da_ells(ld) == [0, 0]
        @test all(d -> ld.domains[d].U == Ud[d], 1:2)

        # a state that does not match the model is an error
        @test_throws ArgumentError recset_stiefel!(DA_BiMap(3, 5, 3), Flux.setup(rule, DA_BiMap(2, 5, 3)))
        @test_throws ArgumentError recset_stiefel!(DA_BiMap(2, 5, 3), (x = 1,))
    end

    # ========================================================
    @testset "alcp!" begin
        Ns, ps = [5, 6, 7], [2, 3, 4]
        rule = Flux.Adam(0.01)
        Xs = [random_spd_batch(Float64, Ns[d], 4) for d in 1:3]

        # ---- without the `domain` keyword all the domains are tested
        l = DA_BiMap(3, Ns, ps)
        st = Flux.setup(rule, l)
        @test alcp!(st, l) == 0
        @test da_usages(l) == [1, 1, 1]
        @test da_ells(l) == [0, 0, 0]

        # ---- with `domain = d` only the layer of that domain is tested
        @test alcp!(st, l; domain = 2) == 0
        @test da_usages(l) == [1, 2, 1]
        @test alcp!(st, l; domain = 3) == 0
        @test alcp!(st, l; domain = 3) == 0
        @test da_usages(l) == [1, 2, 3]

        # ---- one domain is far from its center point: only that domain is recentered
        da_step!(l, st, Xs[3], 3; alcp = false)                  # moments in domain 3
        @test any(!iszero, st.domains[3].B.state[1])
        da_inflate!(l.domains[3], 5.0)
        U3 = learnable(l.domains[3]).U
        Y3 = l(Xs[3], 3)
        u12 = da_usages(l)[1:2]
        nrec = alcp!(st, l)
        @test nrec == 1
        @test da_ells(l) == [0, 0, 1]
        @test l.domains[3].alcp.usage == 0
        @test da_usages(l)[1:2] == u12 .+ 1
        @test learnable(l.domains[3]).U ≈ U3 atol = 1e-9
        @test l(Xs[3], 3) ≈ Y3 atol = 1e-8
        @test block_norm(l.domains[3]) ≤ 1 + 1e-10
        @test all(iszero, st.domains[3].B.state[1]) && all(iszero, st.domains[3].A.state[1])

        # ---- restricted to a domain: the other domains are neither tested nor recentered
        for dd in l.domains; da_inflate!(dd, 5.0); end
        us = da_usages(l)
        @test alcp!(st, l; domain = 1) == 1
        @test da_ells(l) == [1, 0, 1]
        @test da_usages(l)[2:3] == us[2:3]                       # unchanged
        @test l.domains[1].alcp.usage == 0
        @test block_norm(l.domains[1]) ≤ 1 + 1e-10
        @test block_norm(l.domains[2]) > 1.5                     # still far: it was not visited

        # all the domains far from their center: all recentered at once
        for dd in l.domains; da_inflate!(dd, 5.0); end
        l.domains[1].alcp.ℓ = 0; l.domains[2].alcp.ℓ = 0; l.domains[3].alcp.ℓ = 0
        @test alcp!(st, l) == 3
        @test da_ells(l) == [1, 1, 1]

        # ---- the threshold is per domain
        l2 = DA_BiMap(2, 5, 3)
        l2.domains[2].alcp.T = 0.001
        st2 = Flux.setup(rule, l2)
        @test alcp!(st2, l2) == 1
        @test da_ells(l2) == [0, 1]

        # ---- invalid domain id
        @test_throws ArgumentError alcp!(st, l; domain = 0)
        @test_throws ArgumentError alcp!(st, l; domain = 4)

        # ---- a state that does not match the model
        @test_throws ArgumentError alcp!((x = 1,), l; domain = 1)
        @test_throws ArgumentError alcp!((x = 1,), l)
        @test_throws ArgumentError alcp!(Flux.setup(rule, DA_BiMap(2, 5, 3)), DA_BiMap(3, 5, 3))

        # ---- inside a model together with a plain BiMap: `domain` restricts the DA_BiMap only
        model = (da = DA_BiMap(3, 5, 2), act = ReEig(), bm = BiMap(5, 3))
        stm = Flux.setup(rule, model)
        da_inflate!(model.da.domains[1], 5.0); da_inflate!(model.da.domains[2], 5.0)
        da_inflate!(model.bm, 5.0)
        @test alcp!(stm, model; domain = 2) == 2                 # domain 2 of the DA_BiMap + the plain BiMap
        @test da_ells(model.da) == [0, 1, 0]
        @test model.bm.alcp.ℓ == 1
        @test da_usages(model.da) == [0, 0, 0]                   # domains 1 and 3 not visited

        # ---- in a Chain
        ch = Flux.Chain(DA_BiMap(2, 5, 3), ReEig())
        stc = Flux.setup(rule, ch)
        da_inflate!(ch.layers[1].domains[2], 5.0)
        @test alcp!(stc, ch; domain = 2) == 1
        @test da_ells(ch.layers[1]) == [0, 1]
        @test da_usages(ch.layers[1]) == [0, 0]

        # ---- matching subtrees
        dal = DA_BiMap(2, 5, 3); stl = Flux.setup(rule, dal)
        da_inflate!(dal.domains[1], 5.0)
        @test alcp!(stl.domains, dal.domains; domain = 1) == 1   # domain ignored for the plain vector of BiMaps

        # ---- direct parametrization: nothing is done
        ld = DA_BiMap(2, 5, 3; optim = :direct)
        sld = Flux.setup(rule, ld)
        nrec = @test_logs min_level = Base.CoreLogging.Error alcp!(sld, ld)
        @test nrec == 0
        @test da_ells(ld) == [0, 0] && da_usages(ld) == [0, 0]

        # ---- Float32
        l32 = DA_BiMap(2, 5, 3; type = Float32)
        st32 = Flux.setup(Flux.Adam(0.01f0), l32)
        da_inflate!(l32.domains[2], 5.0f0)
        U32 = learnable(l32.domains[2]).U
        @test alcp!(st32, l32) == 1
        @test learnable(l32.domains[2]).U ≈ U32 atol = 1e-3
    end

    # ========================================================
    @testset "update_alcp!" begin
        Ns, ps = [5, 6, 7], [2, 3, 4]
        Xs = [random_spd_batch(Float64, Ns[d], 4) for d in 1:3]

        # ---- the single call equals the update followed by alcp!, with the `domain` keyword
        for d in 1:3
            l1 = DA_BiMap(3, Ns, ps)
            l2 = deepcopy(l1)
            st1 = Flux.setup(Flux.Adam(0.01), l1)
            st2 = Flux.setup(Flux.Adam(0.01), l2)
            _, g = Flux.withgradient(m -> sum(abs2, m(Xs[d], d)), l1)

            ret = update_alcp!(st1, l1, g[1]; domain = d)
            @test length(ret) == 2
            Flux.update!(st2, l2, g[1])
            alcp!(st2, l2; domain = d)

            for k in 1:3
                @test l1.domains[k].A ≈ l2.domains[k].A && l1.domains[k].B ≈ l2.domains[k].B
            end
            @test da_usages(l1) == da_usages(l2)
            @test da_usages(l1) == [k == d ? 1 : 0 for k in 1:3]    # only the domain of the batch advances
        end

        # ---- without the keyword all the domains advance
        l = DA_BiMap(3, Ns, ps)
        st = Flux.setup(Flux.Adam(0.01), l)
        _, g = Flux.withgradient(m -> sum(abs2, m(Xs[2], 2)), l)
        update_alcp!(st, l, g[1])
        @test da_usages(l) == [1, 1, 1]

        # ---- alcp = false: only the update
        l = DA_BiMap(3, Ns, ps)
        st = Flux.setup(Flux.Adam(0.01), l)
        B2 = copy(l.domains[2].B)
        _, g = Flux.withgradient(m -> sum(abs2, m(Xs[2], 2)), l)
        update_alcp!(st, l, g[1]; alcp = false, domain = 2)
        @test da_usages(l) == [0, 0, 0]
        @test l.domains[2].B != B2

        # ---- recentering of the domain of the batch only, through update_alcp!
        l = DA_BiMap(3, Ns, ps)
        l.domains[1].alcp.T = 0.001; l.domains[2].alcp.T = 0.001; l.domains[3].alcp.T = 0.001
        st = Flux.setup(Flux.Adam(0.01), l)
        _, g = Flux.withgradient(m -> sum(abs2, m(Xs[2], 2)), l)
        U2 = learnable(l.domains[2]).U
        update_alcp!(st, l, g[1]; domain = 2)
        @test da_ells(l) == [0, 1, 0]
        @test all(iszero, st.domains[2].B.state[1])
        @test orthogonality_error(l.domains[2]) < 1e-10

        # ---- domain-aware training: batches of the different domains in turn
        l = DA_BiMap(3, Ns, ps; T = 0.2)
        st = Flux.setup(Flux.Adam(0.05), l)
        losses0 = [sum(abs2, l(Xs[d], d)) for d in 1:3]
        for it in 1:60, d in 1:3
            da_step!(l, st, Xs[d], d; domain = d)
        end
        losses1 = [sum(abs2, l(Xs[d], d)) for d in 1:3]
        for d in 1:3
            @test isfinite(losses1[d])
            @test losses1[d] < losses0[d]                          # each domain learned from its own batches
            @test orthogonality_error(l.domains[d]) < 1e-10
        end
        @test sum(da_ells(l)) ≥ 1                                   # recenterings took place

        # training a single domain leaves the others untouched, with their ALCP state
        l = DA_BiMap(3, Ns, ps; T = 0.2)
        st = Flux.setup(Flux.Adam(0.05), l)
        snap = [(copy(dd.A), copy(dd.B)) for dd in l.domains]
        for _ in 1:30
            da_step!(l, st, Xs[1], 1; domain = 1)
        end
        for k in 2:3
            @test l.domains[k].A == snap[k][1] && l.domains[k].B == snap[k][2]
            @test l.domains[k].alcp.usage == 0 && l.domains[k].alcp.ℓ == 0
        end
        @test l.domains[1].B != snap[1][2]

        # ---- Float32
        l32 = DA_BiMap(2, [4, 5], [2, 3]; type = Float32)
        st32 = Flux.setup(Flux.Adam(0.01f0), l32)
        X32 = random_spd_batch(Float32, 5, 3)
        _, g32 = Flux.withgradient(m -> sum(abs2, m(X32, 2)), l32)
        update_alcp!(st32, l32, g32[1]; domain = 2)
        @test l32.domains[2].alcp.usage == 1 && l32.domains[1].alcp.usage == 0
        @test eltype(l32.domains[2].B) == Float32
    end

end