
using Dates
using Random
using PosDefManifoldML
using Statistics: mean
using Flux
using Zygote # or Enzyme
using FluxSPDlayers

#= 
Generate random data for two classes; 
SPD matrices of size nxn;
128 training matrices per class, 64 test matrices per class
data loader with batch size 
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

#=
SPDnet: Bimap ➤ ReEig ➤ LogEig ➤| Flatten ➤ Dense
p is the output dimension of the BiMap layer
NB: the robust LogEig includes a ReEig activation
=#
net = Chain(
        BiMap(n, p), 
        LogEig(; robust=true, ϵ=1e-3), 
        FlattenSPD(; offdiag_w=1.0), 
        Flux.f64(Dense((p*(p+1))÷2 => 2 ))
    )

# loss and (Adam) optimizer - see Flux.jl for options
loss(m, x, y) = Flux.logitcrossentropy(m(x), y);
opt_state = Flux.setup(Adam(1e-3), net);

# training loop: alcp! is called after every optimizer update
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

    acc_te = mean(Flux.onecold(net(Xte), 1:2) .== yTe)
    execution_time = now()-⌚
    println("Epoch $epoch | Time = $(execution_time) | ",
            "Train loss = $(round(loss(net, Xtr, Ytr), digits=4)) | ",
            "Test acc = $(round(acc_te, digits=3)) | ",
            "recenterings = $nrec")
end