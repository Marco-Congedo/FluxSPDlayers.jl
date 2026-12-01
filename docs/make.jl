# Nota Bene: Run it while in the \docs environment

using Pkg
Pkg.activate(@__DIR__)
Pkg.develop(path=joinpath(@__DIR__, ".."))  # local FloxSPDLayers
Pkg.instantiate() 

using Documenter, DocumenterCitations, DocumenterInterLinks, DocumenterTools
## ADD HERE ALL MODULES!
using FluxSPDlayers

CI = get(ENV, "CI", "false") == "true"        

bib = CitationBibliography(
    joinpath(@__DIR__, "src", "refs.bib");
    style=:authoryear #:numeric
)

makedocs(;
    plugins=[bib],
    sitename="FluxSPDlayers",
    authors="Marco Congedo and Contributors",
    format = Documenter.HTML(; prettyurls = CI,),
    #format = Documenter.HTML(repolink = "...")
                            #assets = ["assets/custom.css"],   
                            #theme = "mytheme",
    #),
    modules = [FluxSPDlayers],
    remotes = nothing, # ELIMINATE for deploying !!!!!!!!!!!!!!!!!!!!!!!!!!!!!! ! ! ! !  ! ! ! ! ! ! !
 pages = [
        "index.md",
        "  🟦➜🟨 SPD Layers" => "FluxSPDlayers.md",
        "  🗄️ API" => "API.md", 
        " 💡 Examples" => "examples.md",
        "🎓  References" => "references.md", 
    ]
)

if CI
    deploydocs(
    # root
    # target = "build", # add this folder to .gitignore!
    repo = "github.com/Marco-Congedo/FluxSPDlayers.jl.git",
    branch = "gh-pages",
    push_preview = false,
    )
else
    include("local_run.jl")  # optional local run
end
