## DASPnet example

[💻 Full Code](@ref "Code for DASPnet example")

First, let us declare the dependencies and generate some data.

For this example, we consider 4 domains.
The data is the same for all domains, but is rotated by a
different random orthogonal matrix for each domain.

For generating the data and cast it as a tensor, we use the `gen2ClassData`
and `hermVec2tensor` functions in [PosDefManifoldML.jl](https://github.com/Marco-Congedo/PosDefManifoldML.jl).

For generating a random orthogonal matrix we use function `randU` in [PosDefManifold.jl](https://github.com/Marco-Congedo/PosDefManifold.jl).

For the batched multiplications we use the `⊠` operator in [NNlib.jl](https://github.com/FluxML/NNlib.jl).

```julia
using Dates
using Random
using NNlib
using Zygote # or Enzyme
using PosDefManifold
using PosDefManifoldML
using Statistics: mean
using Flux
using Functors
using FluxSPDlayers

#=
Generate data for four domains and two classes.
SPD matrices of size n×n.
256 training samples and 128 test samples per domain.
Batch size b = 32 per domain.
=#
begin
    Random.seed!(1234)
    n = 32 # size of the input data
    p = 16 # output of the domain-aware BiMap layer
    q = 16 # output of the shared BiMap layer
    ndomains = 4
    b = 32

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
```

Next, specify a model (architecture). 
First, define a structure composed of two blocks: a block of SPD layers and a head block.
The structure is registered in Flux and a function is provided for the forward pass.
Then, create the model.

```julia
# Domain-aware network structure.
struct DomainNet
    spd_layers
    head
end

# Register the structure with Flux 
Functors.@functor DomainNet (spd_layers, head)

# specify the forward pass using FluxSPDlayers.forward
(model::DomainNet)(x, d::Integer) = 
    model.head(forward(model.spd_layers, x, d))

# Instantiate the DASP network
# NB: the robust LogEig includes a ReEig activation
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
```

Next, set-up the loss-function and the optimiser. See [Flux.jl](https://github.com/fluxml/flux.jl) for options:

```julia
loss(model, x, y, d) = Flux.logitcrossentropy(model(x, d), y)
opt_state = Flux.setup(Adam(1e-3), net)
```

Finally, train the network.
For the `DA_Bimap` and `BiMap` layer, we use the (adaptive) localized Cayley Parametrization [kume2024](@cite) 
(either calling manually `FluxSPDlayers.alcp!` after each call to `Flux.update`, or just replacing the latter by `FluxSPDlayers.update_alcp!`):

```julia
# Training loop: alcp! is called after every optimizer update.
trainmode!(net) # good practice, see below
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
    testmode!(net) # good practice, see below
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
```
!!! details "Comments"
    - specifying `trainmode!(model)` and `testmode!(model)` is needed only for models behaving differently in train and test mode, for example, using a `Dropout` or  `BatchNorm` layer. It is good practice to use them anyway.

#### Code for DASPnet example

```@example
using FluxSPDlayers # hide
parseExample("Examples", "DASPnet.md") # hide
```

[⬆️ Go to Top  ](@ref "DASPnet example") - 
[📌 More Examples](@ref "Examples")