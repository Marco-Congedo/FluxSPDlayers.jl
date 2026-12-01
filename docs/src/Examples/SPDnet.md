
## SPDnet example

[💻 Full Code](@ref "Code for SPDnet example")


First, let us declare the dependencies. Then, generate some data and cast it as a tensor using the `gen2ClassData`
and `hermVec2tensor` functions in [PosDefManifoldML.jl](https://github.com/Marco-Congedo/PosDefManifoldML.jl).


```julia
using Dates
using Random
using Zygote
using PosDefManifoldML
using Statistics: mean
using Flux
using FluxSPDlayers

#= 
Generate random data for two classes; 
SPD matrices of size nxn;
128 training matrices per class, 64 test matrices per class
data loader with batch size b
=#
begin
    Random.seed!(1234)
    n = 32 # size of the input data
    p = 16 # output of the BiMap layer
    b = 32 # batch size

    # gen2ClassData and hermVec2tensor are in PosDefManifoldML.jl
    PTr, PTe, yTr, yTe=gen2ClassData(n, 256, 256, 64, 64, 0.15);
    Xtr = hermVec2tensor(PTr);
    Xte = hermVec2tensor(PTe);
    
    Ytr = Flux.onehotbatch(yTr, 1:2); # training set labels
    Yte = Flux.onehotbatch(yTe, 1:2); # test set labels
    
    trainloader = Flux.DataLoader((Xtr, Ytr); batchsize=b, shuffle=true)
end
```

Then, set-up the architecture, the loss-function and the optimiser:

```julia
#=
SPDnet: Bimap ➤ ReEig ➤ LogEig ➤| Flatten ➤ Dense
p is the output dimension of the BiMap layer
NB: the robust LogEig includes a ReEig activation
=#
net = Chain(
            bimap   = BiMap(n => p), 
            logEig  = LogEig(; robust=true, ϵ=1e-3), 
            flatten = FlattenSPD(; offdiag_w=1.0), 
            dense   = Flux.f64(Dense((p*(p+1))÷2 => 2 ))
        )

# loss and (Adam) optimizer - see Flux.jl for options
loss(m, x, y) = Flux.logitcrossentropy(m(x), y);

# optimiser
opt_state = Flux.setup(Adam(1e-3), net);
```

Finally, train the network.
For the `BiMap layer`, we use the (adaptive) localized Cayley parametrization [kume2024](@cite)
(either calling manually `FluxSPDlayers.alcp!` after each call to `Flux.update`, or just replacing the latter by `FluxSPDlayers.update_alcp!`):

```julia
# training loop: alcp! is called after every optimizer update
trainmode!(net) # good practice, see below
for epoch in 1:24
    ⌚ = now()
    nrec = 0                                   # recenterings during this epoch
    for (x, y) in trainloader
        # only next line is traced by the AD engine
        l, grads = Flux.withgradient(m -> loss(m, x, y), net) # Duplicated(net) for Enzyme
        Flux.update!(opt_state, net, grads[1])
        nrec += alcp!(opt_state, net) 

        # If we do not track nrec, the last two lines can be simply replaced by:
        # update_alcp!(opt_state, net, grads[1])
    end

    testmode!(net) # good practice, see below
    acc_te = mean(Flux.onecold(net(Xte), 1:2) .== yTe)
    execution_time = now()-⌚
    println("Epoch $epoch | Time = $(execution_time) | ",
            "Train loss = $(round(loss(net, Xtr, Ytr), digits=4)) | ",
            "Test acc = $(round(acc_te, digits=3)) | ",
            "recenterings = $nrec")
end
```

!!! details "Comments"
    - specifying `trainmode!(model)` and `testmode!(model)` is needed only for models behaving differently in train and test mode, for example, using a `Dropout` or  `BatchNorm` layer. It is good practice to use them anyway.

#### Code for SPDnet example

```@example
using FluxSPDlayers # hide
parseExample("Examples", "SPDnet.md") # hide
```

[⬆️ Go to Top  ](@ref "SPDnet example") - 
[📌 More Examples](@ref "Examples")