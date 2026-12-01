module FluxSPDlayers

using LinearAlgebra
using ChainRulesCore
using ChainRulesSPD

include("tools.jl")

# SPD layers with a domain-aware version    
includes("SPD_layers", "DA_",
     "BiMap", "BiDMap", "ChoAct", "LedWol", "NorMat", 
     "NorScal", "NorPow", "PolyAct", "PowCho", "Stanh")

# SPD Domain-Agnostic Layers
includes("SPD_layers", "", 
    "CoshAct", "EqEig", "IdEig", "LogEig", "ReEig")

# Extra Layers
includes("Extra_layers", "", "FlattenSPD")


include("common.jl")       

# Macro for constructing networks as a sequence of layers
include("@SPDblock.jl")

export
# from this unit
    Layer, 
    DomainAgnosticLayer, 
    DomainAwareLayer,
    DomainInvariantLayer,

# SPD Domain-Agnostic and corresponding Domain-Aware layers (from folder SPD_Layers)
    BiMap, DA_BiMap, recenter_stiefel!, retract_stiefel!, alcp!,   
    BiDMap, DA_BiDMap,
    ChoAct, DA_ChoAct,
    LedWol, DA_LedWol,
    NorMat, DA_NorMat,
    NorScal, DA_NorScal,
    NorPow, DA_NorPow,
    PowCho, DA_PowCho,
    PolyAct, DA_PolyAct,
    Stanh, DA_Stanh,

# SPD Domain-Incariant layers (from folder SPD_Layers)    
    CoshAct, 
    EqEig,
    IdEig,
    LogEig,
    ReEig,

# Extra Layers
    FlattenSPD,

# from common.jl
    forward, 
    learnable, 
    dims, 
    parameters,
    isstiefel,
    recset_stiefel!,
    update_alcp!,

# from tools.jl
    parseExample,

# from @SPDblock.jl
    @SPDblock

end