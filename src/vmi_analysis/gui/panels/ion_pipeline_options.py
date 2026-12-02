"""LUNA controls for the Ion Pipeline."""

from nicegui import ui

from vmi_analysis.ion_pipeline_backend import LUNA_DEFAULTS

from .. import shared, theme
from ..agent_panels import boolean, number
from .common import field_grid, num_input


ALGORITHMS = ("DFSCluster", "Kuttruff2024")
COUNT_SOURCES = {"pixels": "Raw pixel hits", "clusters": "Clustered events"}
WSL_FIELDS = ("wsl_distribution", "wsl_executable")


def integer(value, label):
    value = number(value)
    if value != int(value):
        raise ValueError(f"Enter a whole number for {label}.")
    return int(value)


def luna_settings(values):
    options = {key: values.get(key, default) for key, default in LUNA_DEFAULTS.items()}
    if options["source"] not in tuple(COUNT_SOURCES) or options["clustering_algorithm"] not in ALGORITHMS:
        raise ValueError("Choose a valid count source and clustering algorithm.")
    for key in ("timewalk", "disable_clustering"):
        options[key] = boolean(options[key])
    if options["disable_clustering"] and (options["timewalk"] or options["source"] == "clusters"):
        raise ValueError("Enable clustering for timewalk correction or clustered counts.")
    gap = options["eps_t"]
    if not isinstance(gap, str) or not gap.strip() or gap.strip().startswith("-") or "\x00" in gap:
        raise ValueError("Enter a valid LUNA clustering time gap.")
    options["eps_t"] = gap.strip()
    for key, minimum in (("eps_s", 0), ("kuttruff_buffer_size", 1), ("ctot_cut", 0)):
        options[key] = integer(options[key], key.replace("_", " "))
        if options[key] < minimum:
            raise ValueError(f"{key.replace('_', ' ').capitalize()} must be at least {minimum}.")
    if options["timewalk"] and options["ctot_cut"] % 25:
        raise ValueError("Cluster ToT cut must be a multiple of 25 ns.")
    for key in WSL_FIELDS:
        value = "" if shared.SERVER else values.get(key, "")
        if not isinstance(value, str) or "\x00" in value:
            raise ValueError("Enter valid Windows WSL2 settings.")
        options[key] = value.strip()
    return options


def options_form(save, *, fallback=False, default_source=LUNA_DEFAULTS["source"]):
    if fallback:
        from vmi_analysis.tpx3_analysis import UNWRAP_MODE

        theme.form_section("Standalone decoding")
        save(ui.select({"signed": "Signed (default)", "go4": "Go4"}, value=UNWRAP_MODE,
                                label="Timestamp unwrapping").props("outlined dense"), "unwrap")
        ui.label("Decodes raw pixel hits.").classes("vmi-subtitle")
        return

    theme.form_section("LUNA decoding")
    with field_grid():
        save(ui.select(COUNT_SOURCES,
                                value=default_source, label="Count source").props("outlined dense"), "source")
        timewalk = save(ui.checkbox("Apply timewalk correction", value=LUNA_DEFAULTS["timewalk"]), "timewalk")
    ui.label("Uses the 32-byte acquisition prefix and the TDC1 rising edge. "
             "Runs LUNA separately for each detected acquisition.").classes("vmi-subtitle")
    with ui.expansion("LUNA processing options", icon="tune").classes("w-full"):
        with field_grid(3):
            algorithm = save(ui.select(list(ALGORITHMS), value=LUNA_DEFAULTS["clustering_algorithm"],
                                       label="Clustering algorithm").props("outlined dense"), "clustering_algorithm")
            save(ui.input("Clustering time gap", value=LUNA_DEFAULTS["eps_t"]).props("outlined dense"), "eps_t")
            save(num_input("Clustering space gap (pixels)", LUNA_DEFAULTS["eps_s"], min=0, step=1), "eps_s")
            buffer = save(num_input("Kuttruff buffer size", LUNA_DEFAULTS["kuttruff_buffer_size"], min=1, step=1), "kuttruff_buffer_size")
            buffer.bind_visibility_from(algorithm, "value", lambda selected: selected == "Kuttruff2024")
            cut = save(num_input("Cluster ToT cut (ns)", LUNA_DEFAULTS["ctot_cut"], min=0, step=25), "ctot_cut")
            cut.bind_visibility_from(timewalk, "value")
            save(ui.checkbox("Disable clustering", value=LUNA_DEFAULTS["disable_clustering"]), "disable_clustering")
    if not shared.SERVER:
        with ui.expansion("Windows WSL2 settings", icon="settings").classes("w-full"), field_grid():
            save(ui.input("WSL distribution (blank = default)").props("outlined dense"), "wsl_distribution")
            save(ui.input("LUNA executable in WSL (blank = PATH)").props("outlined dense"), "wsl_executable")
