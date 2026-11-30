# =============================================================================
# config_defaults.jl — THE default mechanism of LocalOptimizationDoneRight:
# configs/default.toml, read through `_config_default`.
#
# Every keyword default and constant of the package that changes a
# refinement reads it here, so there is no second set of Julia literals to drift
# from it. The lookup is VisualGeometryToolkitCore's `toml_default`, which throws on a missing
# table or key by design. Parsed at precompile by Core's `parse_defaults`, the
# stack's one defaults reader, which records the file as an include dependency:
# an edit forces a recompile (a Revise session needs a restart to see one).
# =============================================================================

"The defaults of record (configs/default.toml)."
const DEFAULTS_PATH = normpath(joinpath(@__DIR__, "..", "configs", "default.toml"))

# Version 2 → 3: StuTuRegemm's `adapt_scale::Bool` becomes its `scale_interface` tag (Core's `ConfigMigration`
# `values` step, the one owner of a value that changes form). A non-Bool is refused naming the key.
_scale_interface_of_adapt_scale(v::Bool) =
    "optimization_strategy.stu_tu_regemm.scale_interface" => (v ? "self_scaling" : "consensus_anchored")
_scale_interface_of_adapt_scale(v) = throw(ArgumentError(
    "[optimization_strategy.stu_tu_regemm] adapt_scale (configuration version 2) is a Bool, got $(repr(v))"))

# Version 3 → 4 (Core 0.14, the owner's ruling of 2026-11-30): a class is named by its problem TYPE, and stored by the
# tag rule's name of it, Estimation's `class_tag` ("fund_mat"; version 3 stored Estimation's class Symbols, "fundmat").
# The per-class tuning constants are `[[class_tuning_constants]]`, each entry's class `class` (its transfer's too) — a
# `values` step on the whole array, which moves it to its version-4 name (a stored array's entries have no dotted path of
# their own). The one tag that changed; every other stored tag reads as it is.
const _CLASS_TAGS_OF_VERSION_3 = Dict("fundmat" => "fund_mat")
_class_tag_of_version_3(t::AbstractString) = get(_CLASS_TAGS_OF_VERSION_3, t, String(t))
_class_tag_of_version_3(t) = throw(ArgumentError("[[tuning_constants]] problem (configuration version 3) is a tag string, got $(repr(t))"))
function _class_entry_of_version_3(e::AbstractDict)
    out = Dict{String, Any}(e)
    haskey(out, "problem") && (out["class"] = _class_tag_of_version_3(pop!(out, "problem")))
    if get(out, "transfer", nothing) isa AbstractDict
        t = Dict{String, Any}(out["transfer"])
        haskey(t, "problem") && (t["class"] = _class_tag_of_version_3(pop!(t, "problem")))
        out["transfer"] = t
    end
    return out
end
_class_entry_of_version_3(e) = throw(ArgumentError("[[tuning_constants]] (configuration version 3) holds tables, got $(repr(e))"))
_class_tuning_constants_of(entries::AbstractVector) = "class_tuning_constants" => Any[_class_entry_of_version_3(e) for e in entries]
_class_tuning_constants_of(x) = throw(ArgumentError("[[tuning_constants]] (configuration version 3) is an array of tables, got $(repr(x))"))

"""
    LODR_CONFIG_VERSIONS

LocalOptimizationDoneRight's configuration converter (VisualGeometryToolkitCore's `ConfigVersions`):
`configs/default.toml` is version 4. Version 1 (0.7 and earlier, no `config_version` key) held the adaptive refit's
defaults under the deleted PoseLib arms' names; its migration moves `[optimization_strategy.poselib_adapt]` to
`[adaptive_loss_width_refit]` (its `max_iter`, the total LM budget, to `[adaptive_loss_width_refit.stops]`) and
`[optimization_strategy.poselib] cheirality_vote_points` to `[adaptive_loss_width_refit]`. Version 2 stated
[`StuTuRegemm`](@ref)'s scale policy as the Bool `adapt_scale`; its migration converts the value to the
`scale_interface` tag (`true` → `"self_scaling"`, `false` → `"consensus_anchored"`). Version 3 named a tuning constant's
class by VisualGeometryToolkitEstimation's class Symbol, `[[tuning_constants]] problem` (`"fundmat"`); version 4 by its
problem type's tag (`class_tag`), `[[class_tuning_constants]] class` (`"fund_mat"`, its `transfer.class` too). Read a stored file at the
current version with `VisualGeometryToolkitCore.migrate_config(stored, LODR_CONFIG_VERSIONS)`, `stored` the parsed file.
"""
const LODR_CONFIG_VERSIONS = ConfigVersions("LocalOptimizationDoneRight",
    ConfigMigration(; tables = ["optimization_strategy", "tuning_constants"],
        renames = ["optimization_strategy.poselib_adapt" => "adaptive_loss_width_refit",
                   "adaptive_loss_width_refit.max_iter" => "adaptive_loss_width_refit.stops.max_iter",
                   "optimization_strategy.poselib.cheirality_vote_points" => "adaptive_loss_width_refit.cheirality_vote_points"]),
    ConfigMigration(; tables = ["optimization_strategy", "tuning_constants", "adaptive_loss_width_refit"],
        values = ["optimization_strategy.stu_tu_regemm.adapt_scale" => _scale_interface_of_adapt_scale]),
    ConfigMigration(; tables = ["optimization_strategy", "tuning_constants", "adaptive_loss_width_refit"],
        values = ["tuning_constants" => _class_tuning_constants_of]);
    tables = ["optimization_strategy", "class_tuning_constants", "adaptive_loss_width_refit"])

const _DEFAULTS_OF_RECORD = parse_defaults(DEFAULTS_PATH; versions = LODR_CONFIG_VERSIONS)

"""
    _config_default(table, key)

The default `key` of `[table]` (a dotted path, `"adaptive_loss_width_refit.stops"`)
in configs/default.toml. Throws a `KeyError` naming a missing table or key.
"""
_config_default(table::AbstractString, key::AbstractString) = toml_default(_DEFAULTS_OF_RECORD, table, key)
