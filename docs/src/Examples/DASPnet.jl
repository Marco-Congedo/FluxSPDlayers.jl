using Dates
using Random
using NNlib
using PosDefManifold
using PosDefManifoldML
using Statistics: mean
using Flux
using Functors
using Zygote # or Enzyme
using FluxSPDlayers

#=
Generate data for four domains and two classes.
SPD matrices of size n×n.
256 training samples and 128 test samples per domain.
Batch size b = 32 per domain.
The data is the same for all domains, but is rotated by a
different random orthogonal matrix for each domain.
=#
begin
    Random.seed!(1234)
    n = 32 # size of the input data
    p = 16 # output of the domain-aware BiMap layer
    q = 16 # output of the shared BiMap layer
    ndomains = 4
    b = 32

    # gen2ClassData and hermVec2tensor are in PosDefManifoldML.jl
    PTr, PTe, yTr, yTe = gen2ClassData(n, 256, 256, 64, 64, 0.15)
    Xtr = hermVec2tensor(PTr)
    Xte = hermVec2tensor(PTe)

    Ytr = Flux.onehotbatch(yTr, 1:2)
    Yte = Flux.onehotbatch(yTe, 1:2)

    # ndomains random orthogonal matrices
    U = [randU(n) for d in 1:ndomains]

    trainloader = [Flux.DataLoader((U[d]' ⊠ Xtr ⊠ U[d], Ytr);
                                    batchsize=b,
                                    shuffle=true)
        for d in 1:ndomains
    ]

    testdata = [(U[d]' ⊠ Xte ⊠ U[d], Yte) for d in 1:ndomains]
end

# Domain-aware network structure.
# The network is composed of a block of SPD layers and a head block
struct DomainNet
    spd_layers
    head
end

# Register the structure with Flux and specify the forward pass
# using FluxSPDlayers.forward
Functors.@functor DomainNet (spd_layers, head)
(m::DomainNet)(x, d::Integer) = m.head(forward(m.spd_layers, x, d))

# Instantiate the DASP network
spd_layers = Chain(
    DA_BiMap(ndomains, n => p),
    ReEig(ϵ=1e-3),
    BiMap(p => q),
    LogEig(robust=true, ϵ=1e-3)
)

head = Chain(
    FlattenSPD(offdiag_w=1.0),
    Flux.f64(Dense((q * (q + 1)) ÷ 2 => 2))
)    

net = DomainNet(spd_layers, head)

# loss and (Adam) optimizer - see Flux.jl for options
loss(model, x, y, d) = Flux.logitcrossentropy(model(x, d), y)
opt_state = Flux.setup(Adam(1e-3), net)

# Training loop: alcp! is called after every optimizer update.
for epoch in 1:24
    ⌚ = now()
    train_loss = 0.0
    nbatches = 0
    nrec = 0                                   # recenterings during this epoch

    # Train on each domain in turn
    for d in 1:ndomains
        for (x, y) in trainloader[d]
            l, grads = Flux.withgradient( # <- only this is traced by the AD engine
                model -> loss(model, x, y, d), net # Duplicated(net) for Enzyme
            )
            Flux.update!(opt_state, net, grads[1])
            nrec += alcp!(opt_state, net; domain=d)

            # If we do not track nrec, the last two lines can be simply replaced by:
            # update_alcp!(opt_state, net, grads[1]; domain=d)

            train_loss += l
            nbatches += 1
        end
    end

    # Test accuracy averaged across domains
    acc_te = mean([
        mean(Flux.onecold(net(X, d), 1:2) .== Flux.onecold(Y, 1:2))
        for (d, (X, Y)) in enumerate(testdata)
    ])

    # Average loss over all batches across all domains
    avg_train_loss = train_loss / nbatches

    println(
        "Epoch $epoch | Time = $(now() - ⌚) | ",
        "Train loss = $(round(avg_train_loss, digits=4)) | ",
        "Test acc = $(round(acc_te, digits=3)) | ",
        "recenterings = $nrec"
    )
end
