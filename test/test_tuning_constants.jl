# =============================================================================
# The cross-validated operating points — [[class_tuning_constants]] in
# configs/default.toml, read through `tuning_constant` — and their one-source
# provenance. (Moved from VisualGeometryToolkitEstimation's test/fitting_pipelines_tests.jl
# and test/config_toml_tests.jl with the tuning constants.)
# =============================================================================
using Test
using LocalOptimizationDoneRight
using VisualGeometryToolkitEstimation: EssentialProblem, FundMatProblem, HomographyProblem, AbsolutePoseProblem, RadialHomographyProblem
using LocalOptimizationDoneRight: WELSCH_HQ_EFFICIENCY_CONSTANT_ABSOLUTE_POSE, WELSCH_HQ_EFFICIENCY_CONSTANT_ESSENTIAL,
    WELSCH_HQ_EFFICIENCY_CONSTANT_FUNDMAT, WELSCH_HQ_EFFICIENCY_CONSTANT_HOMOGRAPHY, TuningConstant, TuningProvenance
const LO = LocalOptimizationDoneRight

@testset "tuning constants" begin
@testset "the registry IS the [[class_tuning_constants]] array" begin
    @test length(LO._DEFAULTS_OF_RECORD["class_tuning_constants"]) == length(LO._TUNING_CONSTANTS)
    @test WELSCH_HQ_EFFICIENCY_CONSTANT_ESSENTIAL == tuning_constant(EssentialProblem, "welsch").efficiency_constant == 1.597
    @test tuning_constant(RadialHomographyProblem, "welsch").efficiency_constant == tuning_constant(HomographyProblem, "welsch").efficiency_constant
    @test !tuning_constant(RadialHomographyProblem, "welsch").validated
    # Every entry declares the SHAPE it was validated for.
    @test all(v.shape == "welsch" for v in values(LO._TUNING_CONSTANTS))
    @test tuning_constant(EssentialProblem, "welsch") isa TuningConstant
    @test tuning_constant(EssentialProblem, "welsch").tuning isa TuningProvenance
    # the old spelling of the efficiency constant is an unknown key, never read
    @test_throws ArgumentError LO._tuning_registry([
        Dict("class" => "essential", "features" => "any", "dataset" => "any", "shape" => "welsch",
             "k" => 1.0, "tuning" => Dict("config" => "c.toml", "name" => "n", "hash" => "h", "arm" => "a")),
    ])
end

@testset "tuning constants are the single authority" begin
    # The exported constants must BE the registry entries — a literal
    # drifting into a find_* signature is exactly what this catches.
    @test WELSCH_HQ_EFFICIENCY_CONSTANT_ESSENTIAL == tuning_constant(EssentialProblem, "welsch").efficiency_constant
    @test WELSCH_HQ_EFFICIENCY_CONSTANT_FUNDMAT == tuning_constant(FundMatProblem, "welsch").efficiency_constant
    @test WELSCH_HQ_EFFICIENCY_CONSTANT_HOMOGRAPHY == tuning_constant(HomographyProblem, "welsch").efficiency_constant
    @test WELSCH_HQ_EFFICIENCY_CONSTANT_ABSOLUTE_POSE == tuning_constant(AbsolutePoseProblem, "welsch").efficiency_constant

    # Resolution walks (problem, features, dataset) → (problem, :any, :any).
    # The specific tier must resolve to ITS registry entry, and that entry
    # must differ from the :any fallback — otherwise the test cannot tell a
    # working resolution from one that always falls through. (It used to
    # compare the call with itself, which no resolution bug could fail.)
    specific = only(
        e for e in LO._DEFAULTS_OF_RECORD["class_tuning_constants"]
            if e["class"] == "essential" && e["features"] == "splg" &&
            e["dataset"] == "scannet1500" && e["shape"] == "welsch"
    )
    splg_efficiency_constant = tuning_constant(EssentialProblem, "welsch"; features = :splg, dataset = :scannet1500).efficiency_constant
    @test splg_efficiency_constant == specific["efficiency_constant"]
    @test splg_efficiency_constant != tuning_constant(EssentialProblem, "welsch").efficiency_constant
    @test tuning_constant(EssentialProblem, "welsch"; features = :nope, dataset = :nope).efficiency_constant ==
        tuning_constant(EssentialProblem, "welsch").efficiency_constant
    @test_throws "has no problem class of record" tuning_constant(Int, "welsch")   # a class is a family problem type
    @test_throws MethodError tuning_constant(:essential, "welsch")                  # never a Symbol
end

@testset "tuning constants carry one-source provenance" begin
    LOD = LocalOptimizationDoneRight
    # A validated entry names the product tuning that produced it.
    pt = tuning_constant(EssentialProblem, "welsch"; features = :sift, dataset = :phototourism)
    @test pt.validated && pt.transfer === nothing
    # `name` follows the accv2026 rename of [tuning.miscal] to [tuning.default]
    # (configs/default.toml since RVG ef852ce); `hash` still names the spec
    # that produced the value.
    @test pt.tuning.name == "default" && pt.tuning.arm == "IG  +Lift"
    @test endswith(pt.tuning.config, ".toml") && occursin(r"^[0-9a-f]{16}$", pt.tuning.hash)
    # A transfer borrows its source's value AND provenance; it never restates efficiency_constant.
    cls = tuning_constant(EssentialProblem, "welsch")
    @test !cls.validated && cls.transfer == (:essential, :sift, :phototourism)
    @test cls.efficiency_constant == pt.efficiency_constant && cls.tuning == pt.tuning
    rh = tuning_constant(RadialHomographyProblem, "welsch")          # a two-link chain
    @test rh.transfer == (:homography, :any, :any) && rh.efficiency_constant == pt.efficiency_constant && rh.tuning == pt.tuning
    @test all(!haskey(e, "efficiency_constant") for e in LOD._DEFAULTS_OF_RECORD["class_tuning_constants"] if haskey(e, "transfer"))
    # The loader refuses what the schema forbids.
    val(; kw...) = merge(Dict{String,Any}("class" => "essential", "features" => "any", "dataset" => "any",
        "shape" => "welsch", "efficiency_constant" => 1.0, "tuning" => Dict("config" => "c.toml", "name" => "n",
        "hash" => "0123456789abcdef", "arm" => "A")), Dict{String,Any}(String(key) => v for (key, v) in kw))
    xfer(p, f, d; kw...) = merge(Dict{String,Any}("class" => p, "features" => f, "dataset" => d,
        "shape" => "welsch", "transfer" => Dict("class" => "essential", "features" => "any",
        "dataset" => "any")), Dict{String,Any}(String(key) => v for (key, v) in kw))
    @test length(LOD._tuning_registry([val(), xfer("fund_mat", "any", "any")])) == 2
    @test_throws ArgumentError LOD._tuning_registry([xfer("fund_mat", "any", "any")])           # dangling
    @test_throws ArgumentError LOD._tuning_registry([val(), xfer("fund_mat", "any", "any"; efficiency_constant = 1.0)])  # efficiency_constant restated
    @test_throws ArgumentError LOD._tuning_registry([val(transfer = Dict("class" => "x", "features" => "any", "dataset" => "any"))])
    @test_throws ArgumentError LOD._tuning_registry([val(cell = "x")])                      # unknown key
    @test_throws ArgumentError LOD._tuning_registry([val(), val()])                          # duplicate
    cyc = [xfer("fund_mat", "any", "any"; transfer = Dict("class" => "homography", "features" => "any", "dataset" => "any")),
           xfer("homography", "any", "any"; transfer = Dict("class" => "fund_mat", "features" => "any", "dataset" => "any"))]
    @test_throws ArgumentError LOD._tuning_registry(cyc)
    # pending re-validation: the producing hash stays, the pending one is stated beside it
    tval(; kw...) = val(tuning = merge(Dict{String,Any}("config" => "c.toml", "name" => "n",
        "hash" => "0123456789abcdef", "arm" => "A"), Dict{String,Any}(String(key) => v for (key, v) in kw)))
    reg = LOD._tuning_registry([tval(pending_hash = "fedcba9876543210")])
    p = only(values(reg)).tuning
    @test p.hash == "0123456789abcdef" && p.pending_hash == "fedcba9876543210"
    @test only(values(LOD._tuning_registry([val()]))).tuning.pending_hash === nothing
    @test_throws ArgumentError LOD._tuning_registry([tval(pending_hash = "0123456789abcdef")])   # nothing pending
    @test_throws ArgumentError LOD._tuning_registry([tval(revalidated = "x")])                  # unknown key
end
end
