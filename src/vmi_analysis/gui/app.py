"""VMI Analysis GUI.

Launch from the repository root:  uv run vmi-analysis
"""

import asyncio
from importlib.resources import files
import json
from math import isfinite
import os

from nicegui import app, background_tasks, ui

from vmi_analysis.paths import WORKSPACE_ROOT

from vmi_analysis.agent_backend import AGENTS

from . import analysis_runs, shared, theme, workflow
from .jobs import MANAGER, ResourceBusyError
from .panel_operations import build_registry
from .startup import startup_port
from .panels import (accumulate, agent, binning, calibration, centroid, circularize,
                     dark, delay_feature_covariance, electron_delay_scan, gmd2_shot_counts, gmd_map,
                     ion_clustering_checklist, ion_delay_scan, ion_gated_electron_spectra,
                     ion_live, ion_luna, ion_momenta, ion_pipeline, ion_tof,
                     ion_tof_fallback, ion_unpack, movie, pes, pes_julia, shot_covariance, shot_pairing,
                     tof_energy_covariance)
from .panels.common import file_url, init_zoom_overlay
from .panels.picker import LocalFilePicker

# Keep the saved key so existing on/off preferences carry over.
KEEP_ALIVE_KEY = "server.keep_alive_while_jobs"
APP_TITLE = "Agent-native VMI analysis"
DEFAULT_RECONNECT_TIMEOUT = 30.0
DEFAULT_SHUTDOWN_GRACE = 2.0

_shutdown_task: asyncio.Task | None = None


def _env_float(name: str, default: float, minimum: float = 0.1) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(value, minimum) if isfinite(value) else default


def _keep_alive_enabled() -> bool:
    return shared.SERVER is not None or bool(app.storage.general.get(KEEP_ALIVE_KEY, False))


def _has_connected_client() -> bool:
    return any(client.has_socket_connection for client in app.clients())


def _cancel_shutdown_check() -> None:
    global _shutdown_task
    if _shutdown_task is not None:
        _shutdown_task.cancel()
        _shutdown_task = None


app.on_connect(_cancel_shutdown_check)


@app.on_shutdown
async def _cleanup_jobs() -> None:
    await asyncio.gather(
        asyncio.to_thread(MANAGER.shutdown),
        asyncio.to_thread(AGENTS.shutdown),
    )


def _shutdown_now(reason: str) -> None:
    if app.is_stopping:
        return
    MANAGER.begin_shutdown()
    AGENTS.begin_shutdown()
    print(f"[gui] {reason} — shutting down", flush=True)
    app.shutdown()


def _stop_server() -> None:
    shared.require_admin()
    _shutdown_now("stop requested in Settings")


async def _shutdown_after(delay: float) -> None:
    await asyncio.sleep(max(delay, 0.0))
    if not _has_connected_client() and not _keep_alive_enabled():
        _shutdown_now("last client disconnected")


@app.on_disconnect
def _schedule_shutdown_after_last_client(client) -> None:
    """Schedule automatic shutdown only when the last client leaves and keep-alive is off."""
    global _shutdown_task
    _cancel_shutdown_check()
    if app.is_stopping or _has_connected_client() or _keep_alive_enabled():
        return
    _shutdown_task = background_tasks.create(
        _shutdown_after(_env_float("VMI_GUI_SHUTDOWN_GRACE", DEFAULT_SHUTDOWN_GRACE)),
        name="auto-shutdown-check")

PANEL_OPERATIONS = build_registry()
ACTIVE_JOB_LABELS = {
    **dict.fromkeys(pes.JOB_NAMES, "PES (PyAbel)"),
    **dict.fromkeys(pes_julia.JOB_NAMES, "PES (PBASEX)"),
}

TABS = [
    ("GMD Map", gmd_map),
    ("Movie", movie),
    ("Dark Frame", dark),
    ("Accumulate", accumulate),
    ("Centroiding", centroid),
    ("Binning", binning),
    ("Trig Calibration", calibration),
    ("Circularize", circularize),
    ("PES", pes),
    ("Agent", agent),
    ("TPX3 Dump", ion_luna),
    (ion_tof.JOB_NAME, ion_tof),
    (shot_pairing.PANEL_NAME, shot_pairing),
    (tof_energy_covariance.JOB_NAME, tof_energy_covariance),
    (ion_momenta.JOB_NAME, ion_momenta),
    (ion_pipeline.JOB_NAME, ion_pipeline),
    (ion_delay_scan.JOB_NAME, ion_delay_scan),
    (electron_delay_scan.JOB_NAME, electron_delay_scan),
    (gmd2_shot_counts.JOB_NAME, gmd2_shot_counts),
    (ion_clustering_checklist.PANEL_NAME, ion_clustering_checklist),
    (shot_covariance.JOB_NAME, shot_covariance),
    (ion_gated_electron_spectra.JOB_NAME, ion_gated_electron_spectra),
    (delay_feature_covariance.JOB_NAME, delay_feature_covariance),
    (ion_live.JOB_NAME, ion_live),
    (ion_unpack.JOB_NAME, ion_unpack),
    (ion_tof_fallback.JOB_NAME, ion_tof_fallback),
    (ion_pipeline.FALLBACK_JOB_NAME, ion_pipeline),
]
TAB_ICONS = {
    "GMD Map": "link",
    "Movie": "movie",
    "Dark Frame": "dark_mode",
    "Accumulate": "layers",
    "Centroiding": "center_focus_strong",
    "Binning": "bar_chart",
    "Trig Calibration": "track_changes",
    "Circularize": "donut_large",
    "PES": "multiline_chart",
    "TPX3 Dump": "memory",
    ion_tof.JOB_NAME: "timer",
    ion_momenta.JOB_NAME: "open_with",
    ion_pipeline.JOB_NAME: "schema",
    ion_delay_scan.JOB_NAME: "show_chart",
    electron_delay_scan.JOB_NAME: "multiline_chart",
    gmd2_shot_counts.JOB_NAME: "scatter_plot",
    ion_clustering_checklist.PANEL_NAME: "checklist",
    shot_pairing.PANEL_NAME: "link",
    shot_covariance.JOB_NAME: "scatter_plot",
    tof_energy_covariance.JOB_NAME: "grid_on",
    ion_gated_electron_spectra.JOB_NAME: "multiline_chart",
    delay_feature_covariance.JOB_NAME: "show_chart",
    ion_live.JOB_NAME: "sensors",
    ion_unpack.JOB_NAME: "memory",
    ion_tof_fallback.JOB_NAME: "timer",
    ion_pipeline.FALLBACK_JOB_NAME: "schema",
}
FALLBACK_TABS = (ion_unpack.JOB_NAME, ion_tof_fallback.JOB_NAME, ion_pipeline.FALLBACK_JOB_NAME)
SIDEBAR_GROUPS = (
    ("Electron", (
        ("Acquire", ("GMD Map", "Movie", "Dark Frame", "Accumulate")),
        ("Analyze", ("Centroiding", "Binning", "Trig Calibration", "Circularize", "PES")),
    )),
    ("Ion", ((None, ("TPX3 Dump", ion_tof.JOB_NAME, shot_pairing.PANEL_NAME,
                    tof_energy_covariance.JOB_NAME, ion_momenta.JOB_NAME, ion_pipeline.JOB_NAME, ion_live.JOB_NAME)),)),
    ("Experimental", ((None, (ion_delay_scan.JOB_NAME, electron_delay_scan.JOB_NAME,
                              gmd2_shot_counts.JOB_NAME, ion_clustering_checklist.PANEL_NAME, shot_covariance.JOB_NAME,
                              ion_gated_electron_spectra.JOB_NAME, delay_feature_covariance.JOB_NAME)),)),
)
SIDEBAR_JS = files("vmi_analysis.gui.assets") / "sidebar.js"


@ui.page("/")
def index(panel: str | None = None, pes_tab: str | None = None) -> None:
    theme.apply_theme()
    account = shared.current_account()
    agent_enabled = shared.agent_enabled()
    available_panels = {name for name, module in TABS if module is not agent or agent_enabled}
    initial_panel = panel if panel in available_panels else ("Agent" if agent_enabled else TABS[0][0])
    analysis_history_enabled = analysis_runs.available()
    administrator = account is None or account.admin
    store = shared.settings_store()
    workflow_fields = workflow.result_fields(store)

    async def save_workflow():
        path = await LocalFilePicker(start=shared.workspace_root(WORKSPACE_ROOT), mode="save", filters=[".json"],
                                     default_name="vmi-workflow.json")
        if not path:
            return
        try:
            with MANAGER.write_access([path]):
                workflow.save_workflow(path, workflow_fields, store=store)
        except (OSError, ValueError, ResourceBusyError) as exc:
            ui.notify(f"Could not save workflow. {exc}", type="negative")
            return
        ui.notify(f"Workflow saved to {path}", type="positive")

    async def load_workflow():
        path = await LocalFilePicker(start=shared.workspace_root(WORKSPACE_ROOT), filters=[".json"])
        if not path:
            return
        try:
            settings = workflow.load_workflow(shared.checked_path(path), workflow_fields)
        except (OSError, ValueError) as exc:
            ui.notify(f"Could not load workflow. {exc}", type="negative")
            return
        store.update(settings)
        ui.navigate.reload()

    async def download_workspace_file():
        path = await LocalFilePicker(start=shared.workspace_root(), mode="download")
        if not path:
            return
        try:
            private_path = shared.checked_path(path, write=True)
            if not private_path.is_file():
                raise ValueError("This file is no longer available.")
            ui.download.from_url(file_url(private_path) + "&download=true", filename=private_path.name)
        except (OSError, ValueError) as exc:
            ui.notify(str(exc), type="warning")

    def change_limit(event):
        shared.require_admin()
        if event.value is None:
            return
        try:
            MANAGER.set_max_concurrent(event.value)
        except ValueError as exc:
            ui.notify(str(exc), type="warning")
            concurrency.value = MANAGER.max_concurrent
            return
        if account is None:
            app.storage.general["jobs.max_concurrent"] = MANAGER.max_concurrent

    def change_keep_alive(event):
        shared.require_admin()
        app.storage.general[KEEP_ALIVE_KEY] = bool(event.value)

    with ui.dialog() as stop_dialog, ui.card().classes("w-96 gap-3"):
        ui.label("Stop VMI Analysis?").classes("text-lg font-semibold")
        ui.label("This disconnects every browser and cancels running and queued jobs.")
        with ui.row().classes("w-full justify-end"):
            ui.button("Cancel", on_click=stop_dialog.close).props("flat")
            ui.button("Stop server", on_click=_stop_server).props("color=negative unelevated")

    with ui.dialog() as about_dialog, ui.card().classes("w-96 gap-3"):
        ui.label("About VMI Analysis").classes("text-lg font-semibold")
        ui.label("Electron and ion imaging toolbox.").classes("vmi-subtitle")
        ui.separator()
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("Author").classes("vmi-caption")
            ui.link("Tao · jakiesumrain@163.com", "mailto:jakiesumrain@163.com") \
                .classes("vmi-subtitle")
        with ui.row().classes("w-full justify-end"):
            ui.button("Close", on_click=lambda: about_dialog.close()).props("flat")

    def open_about():
        settings_dialog.close()
        about_dialog.open()

    with ui.dialog() as settings_dialog, ui.card().classes(
            "w-full max-w-xl gap-3" if agent_enabled else "w-96 gap-3"):
        ui.label("Settings").classes("text-lg font-semibold")
        ui.separator()
        if agent_enabled:
            connection_settings = ui.expansion("Agent connection", icon="tune").classes("w-full")
        if account is None:
            with ui.row().classes("w-full items-center justify-between"):
                ui.label("Keep running on disconnect").classes("vmi-subtitle")
                keep_alive = ui.checkbox(
                    value=_keep_alive_enabled(),
                ).props("dense").classes("vmi-setting-keep-alive")
            keep_alive.tooltip(
                "Keep the server available after the last browser disconnects, even "
                "when no jobs are running. Turn off to shut down and cancel jobs "
                "after the last browser disconnects.")
            keep_alive.on_value_change(change_keep_alive)
        if administrator:
            limits = list(range(1, len(TABS) + 1))
            if MANAGER.max_concurrent not in limits:
                limits.append(MANAGER.max_concurrent)
            with ui.row().classes("w-full items-center justify-between"):
                ui.label("Maximum concurrent jobs").classes("vmi-subtitle")
                concurrency = ui.select(
                    limits, value=MANAGER.max_concurrent,
                ).props('outlined dense aria-label="Maximum concurrent jobs"') \
                    .classes("w-24 vmi-setting-concurrency")
            concurrency.on_value_change(change_limit)
            concurrency.tooltip("Lowering the limit lets running jobs finish; "
                                "conflicts remain queued.")
        ui.separator()
        ui.label("Workflow files restore panel inputs and parameters.").classes("vmi-subtitle")
        with ui.row().classes("w-full gap-2"):
            ui.button("Save workflow", icon="save", on_click=save_workflow).props("flat")
            ui.button("Load workflow", icon="folder_open", on_click=load_workflow).props("flat")
        if account:
            ui.button("Download workspace file", icon="download", on_click=download_workspace_file).props("flat")
        with ui.row().classes("w-full justify-between items-center"):
            with ui.row().classes("gap-1"):
                ui.button("About", icon="info",
                          on_click=open_about).props("flat")
                if administrator:
                    ui.button("Stop server", icon="power_settings_new",
                              on_click=stop_dialog.open).props("flat color=negative")
                if account:
                    ui.button("Sign out", on_click=lambda: ui.run_javascript(
                        "fetch('/logout', {method: 'POST'}).then(() => location.assign('/login'))")).props("flat")
            ui.button("Close", on_click=lambda: settings_dialog.close()).props("flat")

    with ui.header().classes("vmi-header items-center justify-between px-6 py-3"):
        with ui.row().classes("items-center gap-3 no-wrap"):
            ui.button(icon="view_sidebar").props(
                'flat round dense data-sidebar-toggle aria-label="Collapse sidebar" aria-expanded="true"'
            ).classes("vmi-sidebar-toggle")
            ui.label(APP_TITLE).classes("vmi-title vmi-title-md vmi-title-bold")
            ui.label("electron and ion imaging toolbox").classes("vmi-subtitle")

    def status_item(label, value, note):
        with ui.row().classes("vmi-status-item items-baseline gap-1"):
            ui.label(label).classes("vmi-status-label")
            value_label = ui.label(value).classes("vmi-status-value")
            note_label = ui.label(note).classes("vmi-status-note")
        return value_label, note_label

    def refresh_queue():
        running = MANAGER.running()
        n_queued = sum(1 for job in MANAGER.jobs() if job.status == "queued")
        running_value.text = str(len(running))
        running_note.text = (" · ".join(ACTIVE_JOB_LABELS.get(job.name, job.name) for job in running)
                             if running else "idle")
        queued_value.text = str(n_queued)
        queued_note.text = "waiting for a slot" if n_queued else "none waiting"
        limit_value.text = str(MANAGER.max_concurrent)
        keep_alive = _keep_alive_enabled()
        keep_value.text = "Keep-alive" if keep_alive else "Auto-stop"
        keep_note.text = ("after disconnect" if keep_alive
                          else "after last client")
        keep_dot.classes(remove="vmi-status-dot-keep vmi-status-dot-auto")
        keep_dot.classes("vmi-status-dot-keep" if keep_alive
                         else "vmi-status-dot-auto")

    tab_groups = []
    panel_disclosures = {}
    agent_entry = None

    def reveal_active_group(name):
        if agent_entry is not None:
            if name == "Agent":
                agent_entry.props('aria-current="page"')
            else:
                agent_entry.props(remove="aria-current")
        if disclosure := panel_disclosures.get(name):
            ui.run_javascript(f"""
                for (let group = getHtmlElement({disclosure.id}); group;
                     group = group.parentElement.closest('.vmi-sidebar-disclosure')) {{
                    group.open = true;
                }}
            """)

    def remember_panel():
        name = panels.value
        if name not in available_panels:
            return
        current_pes_tab = pes_workflows.value if name == pes.JOB_NAME else None
        ui.run_javascript(f"""
            const url = new URL(location.href);
            url.searchParams.set('panel', {json.dumps(name)});
            const pesTab = {json.dumps(current_pes_tab)};
            if (pesTab) url.searchParams.set('pes_tab', pesTab);
            else url.searchParams.delete('pes_tab');
            history.replaceState(history.state, '', url);
        """)

    def change_panel(event):
        reveal_active_group(event.value)
        remember_panel()

    def sidebar_group(group, sections):
        with ui.element("details").classes("vmi-sidebar-disclosure").props(
                f'data-workspace-group="{group}"') as disclosure:
            with ui.element("summary"):
                ui.label(group)
                ui.icon("expand_more").props('aria-hidden="true"')
            with ui.tabs().props(f'inline-label aria-label="{group} tools"') as tabs:
                tab_groups.append(tabs)
                for index, (section, names) in enumerate(sections):
                    if section:
                        ui.label(section).classes(
                            "vmi-sidebar-group" + (" vmi-sidebar-group-first" if index == 0 else ""))
                    for name in names:
                        ui.tab(name, icon=TAB_ICONS[name]).props(
                            f'aria-label="{name}"').tooltip(name)
                        panel_disclosures[name] = disclosure
        return disclosure

    with ui.row().classes("vmi-workbench w-full no-wrap"):
        with ui.element("aside").classes("vmi-sidebar-rail") as rail, ui.column().classes("vmi-sidebar"):
            if agent_enabled:
                with ui.column().classes("vmi-sidebar-agent w-full gap-0"):
                    with ui.row().classes("vmi-sidebar-agent-heading w-full no-wrap items-center gap-0"):
                        with ui.element("button").props('type="button" aria-label="Agent"').classes(
                                "vmi-sidebar-primary") as agent_entry:
                            ui.label("Agent").classes("vmi-sidebar-agent-label")
                            ui.icon("smart_toy").classes("vmi-sidebar-agent-icon").props('aria-hidden="true"')
                        with ui.element("button").props(
                            'type="button" aria-label="Agent actions" aria-expanded="true"'
                        ).classes("vmi-sidebar-agent-disclosure") as agent_disclosure:
                            ui.icon("expand_more").props('aria-hidden="true"')
                    with ui.column().classes("vmi-sidebar-agent-actions w-full gap-0") as agent_actions:
                        history_navigation = ui.column().classes("vmi-agent-history w-full gap-0")
                        if analysis_history_enabled:
                            ui.button("Analysis runs", icon="folder_open", on_click=lambda: analysis_runs.open_history(MANAGER)) \
                                .props('flat no-caps aria-label="Analysis runs"').tooltip("Analysis runs")
                    agent_disclosure.props(f'aria-controls="c{agent_actions.id}"')

                    def set_agent_actions_visible(visible):
                        agent_actions.visible = visible
                        agent_disclosure.props(f'aria-expanded="{str(visible).lower()}"')

                    agent_disclosure.on("click", lambda: set_agent_actions_visible(not agent_actions.visible))
            with ui.element("details").classes("vmi-sidebar-disclosure vmi-sidebar-workbench").props(
                    'open data-workspace-group="Workbench"'):
                with ui.element("summary").classes("vmi-sidebar-primary"):
                    ui.label("Workbench")
                    ui.icon("expand_more").props('aria-hidden="true"')
                for group, sections in SIDEBAR_GROUPS:
                    disclosure = sidebar_group(group, sections)
                    if group == "Ion":
                        with disclosure:
                            sidebar_group("Fallback", ((None, FALLBACK_TABS),)).classes("vmi-sidebar-fallback")
            with ui.row().classes("vmi-sidebar-foot items-center no-wrap"):
                if account:
                    ui.label(account.name).classes("vmi-sidebar-account").tooltip(account.name)
                settings_button = ui.button(icon="settings", on_click=settings_dialog.open).props(
                    'flat round dense aria-label="Settings"').classes("vmi-sidebar-settings")
                settings_button.tooltip("Settings")

        with rail:
            ui.element("div").classes("vmi-sidebar-resizer").props(
                'role="separator" aria-label="Resize sidebar" aria-orientation="vertical" tabindex="0"')

        with ui.column().classes("vmi-workspace"):
            with ui.tab_panels(value=initial_panel, on_change=change_panel).props(
                    "transition-prev=fade transition-next=fade").classes("vmi-tab-panels w-full bg-transparent") as panels:
                pes_workflows = None

                def navigate(name):
                    if name in pes.JOB_NAMES or name in pes_julia.JOB_NAMES:
                        pes_workflows.value = "pyabel" if name in pes.JOB_NAMES else "julia"
                        panels.value = pes.JOB_NAME
                    else:
                        panels.value = name

                def export_calibration(extracted_path, image_path, manual_center, **settings):
                    return use_calibration(extracted_path, image_path, manual_center, **settings)

                ask_agent = None
                handoff_to_agent = (lambda view: ask_agent(view)) if agent_enabled else None
                with workflow.collect_fields(workflow_fields):
                    for name, module in TABS:
                        if module is agent and not agent_enabled:
                            continue
                        with ui.tab_panel(name):
                            if module is circularize:
                                use_calibration = module.build(MANAGER)
                            elif module is calibration:
                                module.build(MANAGER, use_calibration=export_calibration,
                                             ask_agent=handoff_to_agent)
                            elif module is pes:
                                with theme.panel_header(pes.JOB_NAME, pes.PANEL_SUBTITLE):
                                    pyabel_status = ui.row().classes("grow items-center gap-3 no-wrap")
                                    julia_status = ui.row().classes("grow items-center gap-3 no-wrap")
                                with ui.tabs().props('align="left" aria-label="PES workflows"').classes("w-full") as tabs:
                                    ui.tab("pyabel", label="PyAbel")
                                    ui.tab("julia", label="PBASEX")
                                with ui.tab_panels(tabs, value="julia" if pes_tab == "julia" else "pyabel", animated=False) \
                                        .classes("w-full bg-transparent") as pes_workflows:
                                    with ui.tab_panel("pyabel").classes("q-pa-none"):
                                        module.build(MANAGER, ask_agent=handoff_to_agent, status_slot=pyabel_status)
                                    with ui.tab_panel("julia").classes("q-pa-none"):
                                        pes_julia.build(MANAGER, status_slot=julia_status, ask_agent=handoff_to_agent)
                                pes_workflows.on_value_change(lambda: remember_panel() if panels.value == pes.JOB_NAME else None)
                                pyabel_status.bind_visibility_from(pes_workflows, "value", lambda value: value == "pyabel")
                                julia_status.bind_visibility_from(pes_workflows, "value", lambda value: value == "julia")
                            elif name == ion_pipeline.FALLBACK_JOB_NAME:
                                module.build(MANAGER, fallback=True)
                            elif module is agent:
                                ask_agent = module.build(MANAGER, registry=PANEL_OPERATIONS,
                                                         navigate=navigate,
                                                         settings_dialog=settings_dialog,
                                                         connection_settings=connection_settings,
                                                         history_navigation=history_navigation)
                            elif module is ion_clustering_checklist:
                                module.build(navigate=navigate)
                            elif module in (ion_luna, ion_tof, ion_momenta, ion_live):
                                module.build(MANAGER, ask_agent=handoff_to_agent)
                            else:
                                module.build(MANAGER)

    for tabs in tab_groups:
        tabs.bind_value(panels)
    if agent_entry is not None:
        if initial_panel == "Agent":
            agent_entry.props('aria-current="page"')
        def open_agent(event):
            if not event.args:
                set_agent_actions_visible(panels.value != "Agent" or not agent_actions.visible)
            panels.value = "Agent"

        agent_entry.on("click", open_agent, js_handler=(
            "event => emit(Boolean(event.currentTarget.closest('.vmi-sidebar--collapsed')))"
        ))
    def initialize_sidebar():
        ui.run_javascript(SIDEBAR_JS.read_text(encoding="utf-8"))
        if panel in available_panels:
            reveal_active_group(panels.value)

    ui.context.client.on_connect(initialize_sidebar)

    with ui.footer().classes(
            "vmi-footer vmi-status-footer px-6 py-2 items-center justify-between"):
        with ui.row().classes("vmi-statusbar items-center no-wrap"):
            running_value, running_note = status_item("Active jobs", "0", "idle")
            queued_value, queued_note = status_item("Queued", "0", "none waiting")
            limit_value, _ = status_item("Job limit", str(MANAGER.max_concurrent),
                                         "concurrent")
            with ui.row().classes("vmi-status-item items-baseline gap-1"):
                ui.label("Server").classes("vmi-status-label")
                keep_dot = ui.element("span").classes("vmi-status-dot self-center")
                keep_value = ui.label(
                    "Keep-alive" if _keep_alive_enabled() else "Auto-stop",
                ).classes("vmi-status-value")
                keep_note = ui.label(
                    "after disconnect" if _keep_alive_enabled() else "after last client",
                ).classes("vmi-status-note")
    refresh_queue()
    shared.workspace_timer(1.0, refresh_queue)


def main(*, host: str = "0.0.0.0", launch_command: str = "uv run vmi-analysis") -> None:
    config_path = os.environ.get("VMI_SHARED_CONFIG")
    if config_path:
        host = "127.0.0.1"
        shared.install(config_path)
    port = startup_port(host=host, launch_command=launch_command)
    from vmi_analysis.paths import prepare_workspace
    prepare_workspace()
    try:
        MANAGER.set_max_concurrent(shared.SERVER.limit if shared.SERVER else app.storage.general.get("jobs.max_concurrent", 2))
    except ValueError:
        MANAGER.set_max_concurrent(2)
    init_zoom_overlay()
    pes.init_axes()
    pes_julia.init_plots()
    ion_momenta.init_area_selection()
    ui.run(title=APP_TITLE,
           favicon=str(files("vmi_analysis.gui.assets") / "electron-spectrum-icon.svg"),
           host=host,
           port=port,
           dark=False,
           reconnect_timeout=_env_float("VMI_GUI_RECONNECT_TIMEOUT",
                                        DEFAULT_RECONNECT_TIMEOUT, minimum=4.0),
           reload=False,
           show=not config_path and os.environ.get("VMI_GUI_NO_SHOW", "") != "1")


if __name__ in {"__main__", "__mp_main__"}:
    main()
