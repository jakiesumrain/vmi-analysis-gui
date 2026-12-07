"""Interactive per-user agent sessions for shared data and private workspaces."""

import asyncio
from base64 import b64encode
from importlib.resources import files
import json
import os
from pathlib import Path, PurePosixPath
import re
from uuid import uuid4

from nicegui import ui

from vmi_analysis.agent_backend import (AGENTS, API_FORMATS, SLASH_CONTROLS, AgentRequest, ContainerLauncher,
                                        list_provider_models)
from vmi_analysis.agent_history import conversation_title as _conversation_title
from vmi_analysis.paths import GENERATED_DIR

from .. import shared, theme
from ..agent_attachments import (IMAGE_SUFFIXES, MAX_ATTACHMENT_BYTES, MAX_ATTACHMENT_FILES, MAX_BATCH_BYTES,
                                 MAX_PROMPT_IMAGES, attachment_root, prompt_image)
from ..agent_completion import path_completions
from ..agent_panels import PanelInspection, PanelView, RunCapture, SkillLaunch
from ..jobs import ACTIVE
from .agent_markdown import AgentMarkdown
from .common import JobView, checkpoint_view, field_grid, file_url
from .picker import LocalFilePicker
from .agent_timewalk import IncompleteTimewalkBatch, open_timewalk_authorization


MODEL_SETTINGS = "\0model-settings"
SLASH_BUILTINS = {
    "model": "Choose a model",
    "settings": "Open Agent connection settings",
    **{name: description for name, (_, description) in SLASH_CONTROLS.items()},
}
AGENT_CHAT_JS = files("vmi_analysis.gui.assets") / "agent_chat.js"
WELCOME_ICON = "data:image/svg+xml;base64," + b64encode(
    (files("vmi_analysis.gui.assets") / "electron-spectrum-welcome.svg").read_bytes()
).decode("ascii")


def _render_review_details(details):
    with ui.element("dl").classes("vmi-agent-review-details"):
        for label, value in details.items():
            with ui.element("dt"):
                ui.label(str(label))
            with ui.element("dd"):
                _render_review_value(value)


def _render_review_value(value):
    if isinstance(value, dict) and value:
        _render_review_details(value)
    elif isinstance(value, (list, tuple)) and value:
        if all(isinstance(item, (int, float)) or (isinstance(item, str) and item.isalnum()) for item in value):
            ui.label(", ".join(map(str, value)))
        elif len(value) == 1:
            _render_review_value(value[0])
        else:
            with ui.element("ul"):
                for item in value:
                    with ui.element("li"):
                        _render_review_value(item)
    else:
        ui.label("None" if value is None or isinstance(value, (dict, list, tuple)) else str(value))


def _workflow_card(jobs, job, targets, navigate):
    view = JobView(jobs)
    with theme.panel_card().classes("vmi-agent-workflow"):
        theme.form_section(job.name)
        with ui.row().classes("items-center gap-4"):
            steps = ui.label().classes("vmi-caption")
            stop = ui.button("Stop workflow", icon="stop", on_click=view.cancel).props("flat")
        if targets:
            with ui.row().classes("items-center gap-2"):
                for target in targets:
                    ui.button(f"Open {target}", on_click=lambda target=target: navigate(target)).props("flat")
        show_checkpoint = checkpoint_view(jobs)
        view.place_console("Workflow console" if job.stages else "Run console", monitor=False, auto_open=False)
    view.attach(job)

    def refresh():
        view.refresh()
        show_checkpoint(job)
        steps.text = " · ".join(f"{stage.name} {stage.status}" for stage in job.stages or ()) or job.status
        stop.set_visibility(job.status in ACTIVE)
        stop.set_enabled(not job.cancel_requested)
        return job.status in ACTIVE

    refresh()
    return refresh


def _attachment_reference(value, *, container):
    path = shared.checked_path(value)
    if not (path.is_file() or path.is_dir()):
        raise ValueError(f"Attachment is no longer available: {path.name}")
    if not container:
        return str(path)
    workspace = shared.workspace_root()
    if path.is_relative_to(workspace):
        return str(PurePosixPath("/workspace", *path.relative_to(workspace).parts))
    if shared.SERVER:
        for root, mount in ((shared.SERVER.datasets, "/datasets"),
                            (shared.analysis_root(shared.current_account()), "/analysis")):
            if path.is_relative_to(root):
                return str(PurePosixPath(mount, *path.relative_to(root).parts))
    raise ValueError("Choose an attachment inside the Agent workspace.")


def build(jobs, *, registry, navigate, settings_dialog, connection_settings, history_navigation):
    with ui.column().classes("vmi-agent-page w-full gap-0"):
        return _build_page(jobs, registry=registry, navigate=navigate, settings_dialog=settings_dialog,
                           connection_settings=connection_settings, history_navigation=history_navigation)


def _build_page(jobs, *, registry, navigate, settings_dialog, connection_settings, history_navigation):
    account = shared.current_account()
    owner = account.name if account else "local"
    workspace = shared.workspace_root()
    history = shared.agent_history(account)
    with ui.element("h1").classes("vmi-agent-header w-full"):
        title = ui.label(_conversation_title(()))
    with ui.dialog() as archive_dialog, ui.card().classes("w-[32rem] max-w-[92vw]"):
        ui.label("Archive").classes("vmi-title-sm")
        archive_records = ui.column().classes("w-full gap-2")
        ui.button("Close", on_click=archive_dialog.close).props("flat no-caps").classes("self-end")
    with connection_settings, ui.column().classes("vmi-agent-connection w-full"):
        with field_grid():
            base_url = ui.input("Base URL", placeholder="https://provider.example/v1") \
                .classes("w-full").props("outlined dense autocomplete=off")
            model = ui.input("Model IDs", placeholder="model-id, another-model-id") \
                .classes("w-full").props("outlined dense autocomplete=off")
        with field_grid():
            api = ui.select(API_FORMATS, value="openai-completions", label="API format") \
                .classes("w-full").props("outlined dense")
            api_key = ui.input("API key", password=True, password_toggle_button=True) \
                .classes("w-full").props("outlined dense autocomplete=off")
        image_models = ui.select({}, label="Image-capable models", multiple=True).classes("w-full")
        image_models.props("outlined dense use-chips")
        image_models.tooltip("Select models whose endpoint accepts images before starting the session.")
        if provider := AGENTS.connection(owner):
            base_url.value = provider.base_url
            model.value = ", ".join(provider.model_ids)
            api.value = provider.api
            image_models.set_options({name: name for name in provider.model_ids}, value=list(provider.image_models))
        ui.label("Connect once to use this provider in any chat. The key stays in memory until you "
                 "disconnect the provider or stop the server.").classes("vmi-subtitle")
        if shared.SERVER:
            ui.label("The isolated agent can read Shared datasets and change files only in My workspace. "
                     "Prompts and data content are sent to the endpoint you choose.").classes("vmi-subtitle")
        else:
            ui.label("Local development starts pi directly unless VMI_AGENT_BACKEND=container is set. "
                     "The agent can change files in this workspace.").classes("vmi-subtitle")
        with ui.row().classes("vmi-action-bar w-full items-center gap-2"):
            session_button = theme.run_button("Connect provider")
            load_models_button = ui.button("Load models", icon="sync").props("flat")
            load_models_button.visible = not shared.SERVER and os.environ.get("VMI_AGENT_BACKEND") != "container"
            load_models_note = ui.label("").classes("vmi-caption").props('role="status"')
        connection_error = ui.label().classes("vmi-agent-error").props('role="alert"')
        connection_error.visible = False
        theme.form_section("Diagnostics")
        diagnostics_log = theme.log_console().classes("vmi-agent-diagnostics")
    error_label = ui.label("").classes("vmi-agent-error vmi-agent-notice w-full") \
        .props('role="alert" tabindex="-1"')
    error_label.visible = False

    with ui.column().classes("vmi-agent-timeline w-full gap-0"):
        with ui.column().classes("vmi-agent-entries w-full"):
            entries_column = ui.column().classes("vmi-agent-transcript w-full")
            with ui.row().classes("vmi-agent-activity items-center gap-2") as activity_row:
                activity_label = ui.label().props('role="status"')
                activity_spinner = ui.spinner("dots", size="sm", color="primary").props('aria-hidden="true"')
            activity_row.visible = False
    workflow_targets = registry.workflows()

    with ui.column().classes("vmi-agent-composer w-full") as composer:
        ui.button("Latest messages", icon="arrow_downward").props(
            'flat dense no-caps hidden').classes("vmi-agent-latest")
        context_note = ui.label().classes("vmi-agent-context")
        context_note.visible = False
        upload_status = ui.label("").classes("vmi-agent-upload-status vmi-caption").props('role="status"')
        upload_status.visible = False
        attachments_row = ui.row().classes("vmi-agent-attachments w-full items-center gap-2")
        attachments_row.visible = False
        prompt = (
            ui.textarea("Instruction", placeholder="Message the Agent")
            .classes("vmi-agent-prompt w-full")
            .props('borderless dense autogrow rows=1 aria-label="Instruction" autocomplete=off '
                   'aria-description="Paste or drop files to attach them"')
        )
        completion_event = f"agent-completion-{prompt.id}"
        upload_event = f"agent-upload-{prompt.id}"
        composer.props(
            f'data-agent-upload-event="{upload_event}" data-agent-max-files="{MAX_ATTACHMENT_FILES}" '
            f'data-agent-max-file-bytes="{MAX_ATTACHMENT_BYTES}" data-agent-max-batch-bytes="{MAX_BATCH_BYTES}" '
            'aria-busy="false"')
        ui.element("div").classes("vmi-agent-completions").props(
            f'role="listbox" aria-label="Suggestions" hidden '
            f'data-agent-event="{completion_event}" data-agent-prompt="{prompt.id}"')
        with ui.row().classes("vmi-agent-composer-actions w-full items-center no-wrap"):
            with ui.button(icon="add").props(
                    'flat round aria-label="Attach file or folder"').classes("vmi-agent-attach"):
                ui.tooltip("Attach file or folder · paste or drop files")
                with ui.menu().props('anchor="top left" self="bottom left" auto-close'):
                    attach_file = ui.menu_item("Attach file")
                    attach_folder = ui.menu_item("Attach folder")
            model_select = ui.select({}, label="Model").props(
                'borderless dense hide-dropdown-icon aria-label="Model"').classes("vmi-agent-model")
            authorize_button = ui.button("Run after preflight", on_click=lambda: open_timewalk_authorization(jobs, send)) \
                .props("flat dense no-caps").tooltip("Authorize one TPX3 timewalk batch")
            with ui.button(icon="arrow_upward").props(
                    'round color=primary unelevated aria-label="Send"').classes("vmi-agent-send") as send_button:
                send_tooltip = ui.tooltip("Send (Enter)")
        with ui.row().classes("vmi-agent-drop-label items-center justify-center gap-2").props('aria-hidden="true"'):
            ui.icon("upload_file")
            ui.label("Drop files to attach")

    rendered = []
    rendered_session = None
    saved_revision = None
    diagnostics_cursor = 0
    empty_state = None
    approval = None
    approval_view = None
    approval_slots = {}
    running_views = {}
    view_context = None
    active_review = None
    attached_paths = []
    linked_run = None
    updating_models = False
    stop_visible = False
    loading_models = False
    connecting = False
    sending = False
    archiving = False
    uploading = 0
    upload_note = ""
    selected_chat = None
    selected_project = None
    follow_current = True
    navigation_state = None
    expanded_projects = set()

    def visible_session():
        session = AGENTS.current(owner)
        if session is not None and (follow_current or (
                selected_chat is not None and session.chat is not None and session.chat.id == selected_chat.id)):
            return session
        return None

    def configured_models():
        values = (model.value or "").split(",")
        return list(dict.fromkeys(value.strip() for value in values if value.strip()))

    def update_models(snapshot, provider):
        nonlocal updating_models
        active = snapshot is not None and snapshot["status"] in ("starting", "ready", "running", "stopping")
        models = snapshot["models"] if active and "models" in snapshot else (
            provider.model_ids if provider else configured_models())
        selected = snapshot.get("model") if active else model_select.value
        if selected not in models:
            selected = next(iter(models), None)
        options = {model_id: model_id for model_id in models}
        options[MODEL_SETTINGS] = "Configure models…"
        if options != model_select.options or selected != model_select.value:
            updating_models = True
            try:
                model_select.set_options(options, value=selected)
            finally:
                updating_models = False
        model_select.set_enabled(not active or snapshot["status"] == "ready" and not snapshot.get("model_pending"))

    def request_model_change(event):
        if updating_models or not event.value:
            return
        if event.value == MODEL_SETTINGS:
            open_connection_settings()
            refresh()
        elif (session := visible_session()) is not None and session.active:
            return change_model(session, event.value)

    async def load_models():
        nonlocal loading_models
        if container_mode() or loading_models or AGENTS.connection(owner) is not None:
            return
        if api.value not in ("openai-completions", "openai-responses"):
            return
        clear_error()
        endpoint, key = base_url.value.strip(), api_key.value or ""
        loading_models = True
        load_models_note.text = "Loading models…"
        refresh()
        try:
            discovered = await asyncio.to_thread(list_provider_models, endpoint, key)
            if endpoint == base_url.value.strip() and key == (api_key.value or ""):
                current = configured_models()
                model.value = ", ".join(dict.fromkeys((*current, *discovered)))
                load_models_note.text = f"Loaded {len(discovered)} model IDs."
            else:
                load_models_note.text = ""
        except ValueError as exc:
            load_models_note.text = str(exc)
        finally:
            loading_models = False
            refresh()

    async def change_model(session, value):
        try:
            await asyncio.to_thread(session.set_model, value)
        except (RuntimeError, ValueError) as exc:
            show_error(exc)
        refresh()

    def container_mode():
        session = AGENTS.current(owner)
        return bool(shared.SERVER or os.environ.get("VMI_AGENT_BACKEND") == "container"
                    or isinstance(getattr(session, "launcher", None), ContainerLauncher))

    def refresh_attachments():
        attachments_row.clear()
        attachments_row.visible = bool(attached_paths or linked_run)
        with attachments_row:
            if linked_run is not None:
                with ui.row().classes("vmi-agent-attachment items-center no-wrap"):
                    ui.icon("link").props('aria-hidden="true"')
                    ui.label(f"{linked_run.name} · {linked_run.id}").classes("ellipsis")
                    ui.button(icon="close", on_click=unlink_run).props(
                        'flat dense round aria-label="Remove linked run"').tooltip("Remove linked run")
            for path in attached_paths:
                with ui.row().classes("vmi-agent-attachment items-center no-wrap"):
                    ui.label(path.name or str(path)).classes("ellipsis").tooltip(str(path))
                    ui.button(icon="close", on_click=lambda path=path: remove_attachment(path)).props(
                        'flat dense round').tooltip(f"Remove {path.name or path}")

    def unlink_run():
        nonlocal linked_run
        linked_run = None
        refresh_attachments()

    def remove_attachment(path):
        if path in attached_paths:
            attached_paths.remove(path)
            refresh_attachments()

    def add_attachment(selected):
        path = shared.checked_path(selected)
        _attachment_reference(path, container=container_mode())
        if path not in attached_paths:
            attached_paths.append(path)
            refresh_attachments()

    def add_uploaded(paths):
        if not isinstance(paths, list) or not paths or len(paths) > MAX_ATTACHMENT_FILES:
            raise ValueError("The upload returned an invalid attachment list.")
        root = attachment_root()
        selected = []
        for value in paths:
            if not isinstance(value, str):
                raise ValueError("The upload returned an invalid attachment path.")
            path = shared.checked_path(value)
            if not path.is_relative_to(root):
                raise ValueError("The upload is outside the Agent attachment workspace.")
            _attachment_reference(path, container=container_mode())
            if path not in attached_paths and path not in selected:
                selected.append(path)
        attached_paths.extend(selected)
        refresh_attachments()

    def receive_upload(event):
        nonlocal uploading, upload_note
        payload = event.args
        if not isinstance(payload, dict):
            return
        action = payload.get("action")
        if action == "start":
            clear_error()
            uploading += 1
            count = payload.get("count")
            upload_note = f"Uploading {count} attachment{'s' if count != 1 else ''}…"
        elif action == "add":
            try:
                add_uploaded(payload.get("paths"))
            except (OSError, RuntimeError, ValueError) as exc:
                show_error(exc)
        elif action == "error":
            show_error(str(payload.get("message") or "Could not upload the attachments."))
        elif action == "finish":
            uploading = max(0, uploading - 1)
            if not uploading:
                upload_note = ""
        upload_status.text = upload_note
        upload_status.visible = bool(upload_note)
        refresh()

    async def attach_path(mode):
        clear_error()
        try:
            session = visible_session()
            folder = session.request.working_directory if session is not None else None
            selected = await LocalFilePicker(start=folder or workspace, mode=mode)
            if selected:
                add_attachment(selected)
        except (OSError, RuntimeError, ValueError) as exc:
            show_error(exc)

    def completion_roots():
        workspace = (("workspace", shared.workspace_root()),)
        return (*workspace, ("datasets", shared.SERVER.datasets)) if shared.SERVER else workspace

    async def complete(event):
        payload = event.args
        if not isinstance(payload, dict):
            return
        kind, query, request_id = payload.get("kind"), payload.get("query"), payload.get("id")
        if type(request_id) is not int or not isinstance(query, str) or len(query) > 256:
            return

        if kind == "@":
            try:
                roots = completion_roots()
                items = await asyncio.to_thread(path_completions, query, roots)
            except (OSError, RuntimeError, ValueError):
                items = []
        elif kind == "/":
            commands = dict(SLASH_BUILTINS)
            session = visible_session()
            if session is not None and session.active:
                try:
                    for name, detail in await asyncio.to_thread(session.slash_commands):
                        if re.fullmatch(r"[\w:.-]+", name):
                            commands.setdefault(name, detail)
                except RuntimeError:
                    pass
            items = [{"label": f"/{name}", "detail": detail, "value": f"/{name}"}
                     for name, detail in commands.items() if name.casefold().startswith(query.casefold())]
        else:
            return
        ui.run_javascript(f"window.vmiAgentCompletionResults?.({prompt.id}, {request_id}, {json.dumps(items)})")

    def open_connection_settings():
        connection_settings.open()
        settings_dialog.open()

    def open_view_context(view: PanelView | PanelInspection | RunCapture | SkillLaunch):
        nonlocal view_context, linked_run
        if isinstance(view, SkillLaunch):
            return launch_skill(view)
        if active_review is not None:
            ui.notify("Approve or decline the existing Agent draft first.", type="warning")
            return
        if isinstance(view, RunCapture):
            try:
                run = registry.evidence_run(jobs, view.job_id)
                add_uploaded(view.paths)
            except (OSError, RuntimeError, ValueError) as exc:
                ui.notify(str(exc), type="warning")
                return
            linked_run = run
            view_context = None
            context_note.visible = False
            clear_error()
            refresh_attachments()
            navigate("Agent")
            return
        view_context = (uuid4().hex, view)
        context_note.text = view.label
        context_note.visible = True
        if isinstance(view, PanelView) and view.prompt and not (prompt.value or "").strip():
            prompt.value = view.prompt
        navigate("Agent")

    def clear_review():
        nonlocal active_review
        if active_review is not None and not active_review.is_deleted:
            active_review.clear()
        active_review = None

    def clear_approval():
        nonlocal approval, approval_view
        if approval_view is not None:
            notice, controls = approval_view
            if not controls.is_deleted:
                controls.clear()
                controls.visible = False
                notice.visible = True
        approval = None
        approval_view = None
        clear_review()

    def open_approval(session, key, label):
        nonlocal approval, approval_view
        entry_id = session.record_approval(key, label)
        if entry_id is None:
            return None
        sync_live_transcript(session, session.snapshot())
        approval = (session.id, key)
        approval_view = approval_slots[entry_id]
        notice, controls = approval_view
        notice.visible = False
        controls.visible = True
        return controls

    async def answer(session, key, value):
        try:
            await asyncio.to_thread(session.answer_panel_request, key, value)
        except RuntimeError as exc:
            show_error(exc)

    async def decide(session, key, job, approved, *, rebuild=None, interactive=None, authorization=None):
        nonlocal view_context
        if approved and rebuild is not None:
            try:
                job, _ = rebuild()
            except (OSError, TypeError, ValueError) as exc:
                ui.notify(str(exc), type="warning")
                return
        claim = {"authorization": authorization} if authorization is not None else {}
        if visible_session() is not session or not session.take_panel_request(key, **claim):
            ui.notify("This approval request is no longer pending.", type="warning")
            return
        label = job.name if job is not None else "Agent draft"
        if job is None and view_context is not None:
            label = view_context[1].panel
        if active_review is not None:
            view_context = None
            context_note.text = ""
            context_note.visible = False
        clear_approval()
        if authorization is not None:
            skipped = job.extra["skipped_recordings"]
            detail = f"{len(job.stages)} stages · {job.extra['master_calibration']}\nSeed {authorization.seed}"
            if skipped:
                detail += "\nSkipped recordings: " + ", ".join(item["input"] for item in skipped)
            session.record_timeline("approval_decision", f"Authorized before preflight · {label}", detail)
        else:
            session.record_timeline("approval_decision", f"{'Approved' if approved else 'Declined'} · {label}")
        if not approved:
            await answer(session, key, {"status": "declined"})
            return
        try:
            if interactive is not None:
                await answer(session, key, await interactive())
                return
            track_run(session, job)
            submitted = jobs.submit(job)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            session.record_timeline("approval_decision", "Could not start the approved run", str(exc))
            await answer(session, key, {"error": str(exc)})
            return
        result = {"job_id": submitted.id, "panel": submitted.name, "status": submitted.status}
        if authorization is not None:
            result["skipped_recordings"] = skipped
        await answer(session, key, result)

    def track_run(session, job):
        on_admit, on_terminal = job.on_admit, job.on_terminal

        def admit(run):
            if on_admit is not None:
                on_admit(run)
            session.record_timeline("run", run.name, job_id=run.id)

        def finish(run, status):
            run.on_admit, run.on_terminal = on_admit, on_terminal
            label = run.stages[0].name if run.stages and len(run.stages) == 1 else run.name
            try:
                if on_terminal is not None:
                    on_terminal(run, status)
            except Exception:
                AGENTS.record_run_result(session, run.id, label, "failed", [])
                raise
            images = registry.timeline_images(run) if status == "done" else []
            AGENTS.record_run_result(session, run.id, label, status, images)

        job.on_admit, job.on_terminal = admit, finish

    async def refresh_panel():
        nonlocal active_review
        session = visible_session()
        pending = session.panel_request() if session else None
        if pending is None:
            if approval is not None:
                clear_approval()
            return
        key, request = pending
        if approval == (session.id, key):
            return
        clear_approval()
        view_id = request.get("view_id")
        if view_id is not None and (view_context is None or view_context[0] != view_id):
            return
        try:
            match request.get("action"):
                case "describe":
                    value = registry.describe(request.get("operation"))
                case "status" | "wait":
                    value = registry.status(jobs, request.get("job_id"))
                    if request["action"] == "wait" and value["status"] in ("queued", "running"):
                        return
                case "measure":
                    value = registry.measure(jobs, request.get("job_id"), request.get("parameters"))
                case "inspect":
                    view = view_context[1] if view_id is not None else None
                    if (not isinstance(view, PanelInspection) or request.get("operation") != view.operation
                            or request.get("parameters", {}) != {}):
                        raise ValueError("Open the panel's Ask Agent control to read its preview.")
                    value = view.read_snapshot()
                case "propose":
                    operation = request.get("operation")
                    parameters = request.get("parameters", {})
                    authorization = session.run_authorization
                    view = view_context[1] if view_id is not None else None
                    if isinstance(view, PanelInspection):
                        raise ValueError("Use inspect to read this panel's preview.")
                    if view is not None:
                        if operation != view.operation or not isinstance(parameters, dict):
                            raise ValueError(f"Use {view.operation} with this view.")
                        parameters = view.bind(parameters)
                    interactive = view.run_interactive if view is not None else None
                    job, inputs = (None, parameters) if interactive is not None else await registry.prepare_proposal(
                        jobs, operation, parameters)
                    if visible_session() is not session:
                        return
                    if authorization is not None:
                        try:
                            if view is not None:
                                raise ValueError("The authorization covers a timewalk batch from Agent chat.")
                            await asyncio.to_thread(authorization.prepare_submission, operation, parameters, job)
                        except IncompleteTimewalkBatch:
                            raise
                        except (OSError, ValueError) as exc:
                            if visible_session() is not session:
                                return
                            session.discard_run_authorization(authorization)
                            inputs = {"Approval required": str(exc), **inputs}
                        else:
                            await decide(session, key, job, True, authorization=authorization)
                            return
                    if view is not None:
                        async def approve(edits):
                            if interactive is not None:
                                async def run():
                                    return await interactive(view.bind({**parameters, **edits}))

                                await decide(session, key, None, True, interactive=run)
                                return
                            await decide(session, key, job, True, rebuild=lambda: registry.prepare(
                                jobs, operation, view.bind({**parameters, **edits})
                            ))

                        async def decline():
                            await decide(session, key, job, False)

                        controls = open_approval(session, key, f"Review requested · {view.panel}")
                        if controls is None:
                            return
                        view.render_review(job, inputs, approve, decline)
                        active_review = view.review_container
                        with controls:
                            ui.label(f"The Agent draft is ready to review in {view.panel}.")
                            with ui.row():
                                ui.button(f"Review on {view.panel}",
                                          on_click=lambda: navigate(view.panel)).props("flat")
                                ui.button("Decline draft", on_click=decline).props("flat")
                        navigate(view.panel)
                        return
                    controls = open_approval(session, key, f"Review requested · {job.name}")
                    if controls is None:
                        return
                    with controls, theme.panel_card().classes("vmi-agent-approval-card"):
                        theme.form_section(f"Review {job.name} run")
                        _render_review_details({label: value for label, value in inputs.items() if value is not None})
                        registry.render_review(job)
                        with ui.row().classes("items-center gap-2"):
                            ui.button("Approve and run", icon="play_arrow",
                                      on_click=lambda: decide(session, key, job, True))
                            ui.button("Decline", on_click=lambda: decide(session, key, job, False)).props("flat")
                    return
                case _:
                    raise ValueError("Choose describe, inspect, measure, propose, status, or wait.")
        except KeyError as exc:
            value = {"error": f"Unknown operation or missing parameter {exc.args[0]}."}
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            value = {"error": str(exc)}
        if session.take_panel_request(key):
            await answer(session, key, value)

    def show_error(error):
        error_label.text = str(error)
        error_label.visible = True
        ui.run_javascript(f"getHtmlElement({error_label.id}).focus()")

    def clear_error():
        error_label.text = ""
        error_label.visible = False

    def reset_transcript(session_id):
        nonlocal rendered, rendered_session, saved_revision, diagnostics_cursor, empty_state
        clear_approval()
        rendered = []
        rendered_session = session_id
        saved_revision = None
        approval_slots.clear()
        running_views.clear()
        diagnostics_cursor = 0
        diagnostics_log.clear()
        entries_column.clear()
        with entries_column:
            with ui.column().classes("vmi-agent-empty w-full items-center justify-center") as empty:
                ui.element("img").props(f'src="{WELCOME_ICON}" alt="" width="76" height="76"')
                ui.label("What would you like to analyze?")
            empty_state = empty

    def add_entry(entry, *, cwd):
        kind = entry["kind"]
        with entries_column, ui.column().classes(f"vmi-agent-entry vmi-agent-entry-{kind} w-full") as row:
            element = row
            if kind == "approval":
                notice = ui.label(entry["text"]).classes("vmi-caption")
                controls = ui.column().classes("vmi-agent-approval w-full gap-2")
                controls.visible = False
                approval_slots[entry["approval_id"]] = (notice, controls)
            elif kind == "run":
                job = jobs.get(entry["job_id"])
                if job is None:
                    ui.label(f"Submitted · {entry['text']} · {entry['job_id']}").classes("vmi-caption")
                else:
                    running_views[job.id] = _workflow_card(jobs, job, workflow_targets.get(job.name, ()), navigate)
            elif kind == "run_result":
                with theme.panel_card().classes("vmi-agent-workflow"):
                    status = {"done": "Finished", "failed": "Failed", "cancelled": "Cancelled"}.get(entry["status"], entry["status"])
                    theme.form_section(f"{entry['text']} · {status}")
                    ui.label(f"Run {entry['job_id']}").classes("vmi-caption")
                    for image in entry.get("images", ()):
                        try:
                            path = shared.checked_path(image["path"])
                            if not path.is_file():
                                ui.label(f"{image['label']} is no longer available.").classes("vmi-caption")
                                continue
                            ui.image(file_url(path)).props(f'alt={json.dumps(image["label"])}').classes("w-full")
                        except (OSError, ValueError):
                            ui.label("The plot is no longer available in this workspace.").classes("vmi-caption")
            elif kind == "user":
                ui.label("You").classes("vmi-overline")
                element = ui.label(entry["text"]).classes("vmi-agent-message vmi-agent-user")
                if detail := entry.get("detail"):
                    ui.label(detail).classes("vmi-agent-tool-detail")
            elif entry["kind"] == "assistant":
                ui.label("Agent").classes("vmi-overline")
                element = AgentMarkdown(entry["text"], cwd=cwd).classes("vmi-agent-message")
            elif entry["kind"] == "tool":
                with ui.row().classes("vmi-agent-tool items-center gap-2"):
                    ui.icon("construction").props('aria-hidden="true"')
                    element = ui.label(entry["text"]).classes("vmi-caption")
                if detail := entry.get("detail"):
                    ui.label(detail).classes("vmi-agent-tool-detail")
            elif entry["kind"] == "error":
                element = ui.label(entry["text"]).classes("vmi-agent-error").props('role="alert"')
            else:
                element = ui.label(entry["text"]).classes("vmi-caption")
                if entry.get("detail"):
                    ui.label(entry["detail"]).classes("vmi-agent-tool-detail")
        rendered.append((kind, element))

    def refresh_running_views():
        for job_id, refresh_view in tuple(running_views.items()):
            if not refresh_view():
                del running_views[job_id]

    def sync_transcript(transcript_id, entries, *, cwd):
        if transcript_id != rendered_session or len(entries) < len(rendered):
            reset_transcript(transcript_id)
        empty_state.visible = not entries
        for index, entry in enumerate(entries):
            if index >= len(rendered):
                add_entry(entry, cwd=cwd)
            elif entry["kind"] in ("assistant", "user"):
                kind, element = rendered[index]
                if kind == "assistant" and element.content != entry["text"]:
                    element.content = entry["text"]
                elif kind == "user" and element.text != entry["text"]:
                    element.text = entry["text"]
        refresh_running_views()

    def sync_live_transcript(session, snapshot):
        cwd = session.request.working_directory or session.request.workspace
        sync_transcript(snapshot.get("transcript_id", snapshot["id"]), snapshot["entries"], cwd=cwd)

    def select_conversation(chat=None, project=None):
        nonlocal selected_chat, selected_project, follow_current, view_context, linked_run
        if connecting or sending or uploading or archiving:
            show_error("Wait for the current action before switching chats.")
            return
        if approval is not None:
            show_error("Approve or decline the current draft before switching chats.")
            return
        current = visible_session()
        if view_context is not None and current is not None and current.running:
            show_error("Wait for the current Workbench request before switching chats.")
            return
        follow_current = False
        selected_chat = chat
        selected_project = project
        if project is not None:
            expanded_projects.add(project.id)
        view_context = None
        linked_run = None
        context_note.visible = False
        attached_paths.clear()
        prompt.value = ""
        refresh_attachments()
        clear_error()
        navigate("Agent")
        refresh()
        refresh_history()

    def select_saved(chat, project):
        try:
            select_conversation(chat, project)
        except (OSError, ValueError) as exc:
            show_error(exc)

    def project_dialog():
        with ui.dialog() as dialog, ui.card().classes("w-[28rem] max-w-[92vw]"):
            ui.label("New project").classes("vmi-subtitle")
            name = ui.input("Project name").props("outlined dense maxlength=80").classes("w-full")
            folder = workspace
            folder_label = ui.label("My workspace").classes("vmi-caption break-all")
            issue = ui.label("").classes("vmi-agent-error").props('role="alert"')

            async def choose_folder():
                nonlocal folder
                if chosen := await LocalFilePicker(start=folder, mode="dir"):
                    candidate = Path(chosen).resolve()
                    if not candidate.is_relative_to(workspace.resolve()):
                        issue.text = "Choose a folder inside your workspace."
                        return
                    issue.text = ""
                    folder = candidate
                    folder_label.text = candidate.relative_to(workspace.resolve()).as_posix()

            def save_project():
                try:
                    project = history.create_project(name.value or "", folder)
                except (OSError, ValueError) as exc:
                    issue.text = str(exc)
                    return
                dialog.close()
                select_conversation(project=project)

            ui.button("Choose workspace folder", icon="folder_open", on_click=choose_folder).props("flat no-caps")
            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=dialog.close).props("flat no-caps")
                ui.button("Create project", on_click=save_project).props("unelevated no-caps")
        dialog.open()

    async def change_archive(*, chat=None, project=None, archived, on_success=None):
        nonlocal archiving
        if connecting or sending or uploading or archiving:
            ui.notify("Wait for the current action before changing the archive.", type="warning")
            return
        visible = visible_session()
        current = visible.chat if visible is not None else selected_chat
        project_id = current.project_id if current is not None else (
            selected_project.id if selected_project is not None else None)
        archive_current_chat = chat is not None and current is not None and current.id == chat.id
        archive_current_project = project is not None and project_id == project.id
        clear_selection = archived and (archive_current_chat or archive_current_project)
        archiving = True
        try:
            await asyncio.to_thread(
                AGENTS.set_archived, owner, history, chat_id=chat.id if chat is not None else None,
                project_id=project.id if project is not None else None, archived=archived)
        except (OSError, RuntimeError, ValueError) as exc:
            ui.notify(str(exc), type="warning")
            return
        finally:
            archiving = False
        if clear_selection:
            select_conversation()
        refresh_history()
        if on_success is not None:
            on_success()

    def open_archive():
        async def confirm_delete(label, *, chat=None, project=None):
            nonlocal archiving
            if connecting or sending or uploading or archiving:
                ui.notify("Wait for the current action before changing the archive.", type="warning")
                return
            kind = "project" if project is not None else "chat"
            scope = "the project and all its Agent chats" if project is not None else "the Agent conversation"
            with ui.dialog() as dialog, ui.card().classes("w-[28rem] max-w-[92vw]"):
                ui.label(f"Delete archived {kind}?").classes("vmi-title-sm")
                ui.label(label).classes("w-full break-words")
                ui.label(f"This permanently deletes {scope}. Analysis results and workspace files are kept.")
                with ui.row().classes("w-full justify-end"):
                    ui.button("Cancel", on_click=lambda: dialog.submit(False)).props("flat no-caps autofocus")
                    ui.button(f"Delete {kind}", on_click=lambda: dialog.submit(True)) \
                        .props("color=negative unelevated no-caps")
            archiving = True
            try:
                if not await dialog:
                    return
                await asyncio.to_thread(
                    AGENTS.delete_archived, owner, history, chat_id=chat.id if chat is not None else None,
                    project_id=project.id if project is not None else None)
            except (OSError, RuntimeError, ValueError) as exc:
                ui.notify(str(exc), type="warning")
            finally:
                archiving = False
                dialog.delete()
            refresh_history()
            render_archive()

        def archive_row(label, *, chat=None, project=None):
            kind = "project" if project is not None else "chat"
            with ui.row().classes("w-full no-wrap items-center justify-between"):
                ui.label(label).classes("min-w-0 break-words")
                with ui.row().classes("no-wrap items-center gap-0 shrink-0"):
                    ui.button(f"Restore {kind}", on_click=lambda: change_archive(
                        chat=chat, project=project, archived=False, on_success=render_archive)).props("flat no-caps")
                    ui.button(icon="delete_outline", on_click=lambda: confirm_delete(label, chat=chat, project=project)) \
                        .props(f'flat dense round color=negative aria-label="Delete {kind}"').tooltip(f"Delete {kind}")

        def render_archive():
            projects = {project.id: project for project in history.projects()}
            archived_projects = [project for project in projects.values() if project.archived]
            archived_chats = [chat for chat in history.chats() if chat.archived]
            archive_records.clear()
            with archive_records:
                if not (archived_projects or archived_chats):
                    ui.label("No archived chats or projects.").classes("vmi-subtitle")
                for project in archived_projects:
                    archive_row(project.name, project=project)
                for chat in archived_chats:
                    project = projects.get(chat.project_id)
                    label = f"{project.name} / {chat.title}" if project is not None else chat.title
                    archive_row(label, chat=chat)

        render_archive()
        archive_dialog.open()

    def refresh_history():
        nonlocal navigation_state
        projects = history.projects()
        chats = history.chats()
        missing_chat = selected_chat is not None and not any(chat.id == selected_chat.id for chat in chats)
        missing_project = selected_project is not None and not any(project.id == selected_project.id for project in projects)
        if (missing_chat or missing_project) and not (connecting or sending or uploading or archiving or approval is not None):
            select_conversation()
            return
        current = visible_session()
        selected = current.chat if current is not None else selected_chat
        active_id = selected.id if selected is not None else None
        state = (projects, chats, active_id)
        if state == navigation_state:
            return
        if navigation_state is None and selected is not None and selected.project_id is not None:
            expanded_projects.add(selected.project_id)
        navigation_state = state
        chat_groups = {}
        for chat in chats:
            chat_groups.setdefault(chat.project_id, []).append(chat)

        def archive_menu(label, archive):
            with ui.button(icon="more_horiz").props(f'flat dense round aria-label="{label} actions"') \
                    .classes("vmi-agent-row-action"):
                with ui.menu().props("auto-close"):
                    ui.menu_item(f"Archive {label.lower()}", on_click=archive)

        def chat_button(chat, project=None):
            if chat.archived:
                return
            with ui.row().classes("vmi-agent-action-row w-full no-wrap items-center gap-0"):
                button = ui.button(chat.title, on_click=lambda: select_saved(chat, project)) \
                    .props("flat dense no-caps").classes("vmi-agent-history-label").tooltip(chat.title)
                if chat.id == active_id:
                    button.props('aria-current="true"')
                archive_menu("Chat", lambda: change_archive(chat=chat, archived=True))

        def project_group(project):
            with ui.row().classes("vmi-agent-action-row w-full no-wrap items-center gap-0"):
                with ui.button(project.name, icon="folder_open").props("flat dense no-caps") \
                        .classes("vmi-agent-history-label vmi-agent-project-toggle").tooltip(project.name) as toggle:
                    ui.icon("expand_more").props('aria-hidden="true"').classes("vmi-agent-project-chevron")
                archive_menu("Project", lambda: change_archive(project=project, archived=True))
            with ui.column().classes("vmi-agent-project-chats w-full gap-0") as children:
                ui.button("New project chat", on_click=lambda: select_conversation(project=project)) \
                    .props("flat dense no-caps").classes("vmi-agent-history-label").tooltip("New project chat")
                for chat in chat_groups.get(project.id, ()):
                    chat_button(chat, project)

            def set_expanded(expanded):
                children.visible = expanded
                toggle.props(f'aria-expanded="{str(expanded).lower()}"')
                if expanded:
                    expanded_projects.add(project.id)
                else:
                    expanded_projects.discard(project.id)

            toggle.props(f'aria-controls="c{children.id}"')
            set_expanded(project.id in expanded_projects)
            toggle.on_click(lambda: set_expanded(not children.visible))

        history_navigation.clear()
        with history_navigation:
            with ui.row().classes("vmi-agent-action-row vmi-agent-section-heading w-full no-wrap items-center gap-0"):
                ui.label("New chat").classes("vmi-agent-history-label")
                ui.button(icon="add", on_click=select_conversation).props('flat dense round aria-label="New chat"') \
                    .classes("vmi-agent-row-action vmi-agent-add-button").tooltip("New chat")
            for chat in chat_groups.get(None, ()):
                chat_button(chat)
            with ui.row().classes("vmi-agent-action-row vmi-agent-section-heading w-full no-wrap items-center gap-0"):
                ui.label("Projects").classes("vmi-agent-history-label")
                ui.button(icon="add", on_click=project_dialog).props('flat dense round aria-label="New project"') \
                    .classes("vmi-agent-row-action vmi-agent-add-button").tooltip("New project")
            for project in projects:
                if not project.archived:
                    project_group(project)
            if any(project.archived for project in projects) or any(chat.archived for chat in chats):
                ui.button("Archive", on_click=open_archive).props("flat dense no-caps") \
                    .classes("vmi-agent-history-label")

    def refresh():
        nonlocal diagnostics_cursor, stop_visible, saved_revision
        session = AGENTS.current(owner)
        provider = AGENTS.connection(owner)
        visible = visible_session()
        live_snapshot = session.snapshot() if session is not None else None
        snapshot = live_snapshot if visible is session else (visible.snapshot() if visible else None)
        session_status = live_snapshot["status"] if live_snapshot else "idle"
        waiting_for_approval = session_status == "running" and approval is not None
        model_pending = bool(snapshot and snapshot.get("model_pending"))
        control_pending = bool(snapshot and snapshot.get("control_pending"))
        activity_text = {
            "starting": "Connecting…",
            "stopping": "Closing session…",
            "failed": "Open Agent connection in Settings for diagnostics.",
        }.get(session_status, "")
        if model_pending:
            activity_text = "Changing model…"
        elif session_status == "running":
            activity_text = "Waiting for approval…" if waiting_for_approval else "Working"
        activity_label.text = activity_text
        if sending and visible is None:
            activity_label.text = "Opening chat…"
        activity_row.visible = (visible is not None and bool(activity_text)) or (sending and visible is None)
        activity_spinner.visible = model_pending or (
            session_status in ("starting", "running", "stopping") and not waiting_for_approval) or sending
        connected = provider is not None
        session_button.text = ("Disconnect provider" if connected else "Connect provider")
        session_button.props("color=negative" if connected else "color=primary")
        session_button.set_enabled(not connecting and not sending and not loading_models
                                   and session_status not in ("starting", "stopping"))
        load_models_button.set_enabled(not connected and not loading_models
                                       and api.value in ("openai-completions", "openai-responses"))
        for field in (base_url, model, api, api_key, image_models):
            field.set_enabled(not connected and not connecting)
        available = {name: name for name in configured_models()}
        if available != image_models.options:
            image_models.set_options(available, value=[value for value in image_models.value or [] if value in available])
        update_models(snapshot, provider)
        stop_visible = visible is not None and session_status == "running"
        if stop_visible:
            send_button.props('icon=stop aria-label="Stop reply"')
            send_button.classes(add="vmi-agent-stop")
        else:
            send_button.props('icon=arrow_upward aria-label="Send"')
            send_button.classes(remove="vmi-agent-stop")
        send_tooltip.text = "Stop reply" if stop_visible else "Send (Enter)"
        ready = visible is not None and session_status == "ready" and not (model_pending or control_pending)
        can_open_chat = connected and (visible is None or not visible.active)
        send_button.set_enabled(stop_visible or not connecting and not sending and not uploading and not archiving
                                and (ready or can_open_chat))
        authorize_button.set_enabled(not connecting and not sending and not uploading and not archiving
                                     and view_context is None and (ready or can_open_chat))
        if snapshot is None and selected_chat is not None:
            archive_id = f"saved:{selected_chat.id}"
            try:
                revision = history.entries_revision(selected_chat)
                if rendered_session != archive_id or revision != saved_revision:
                    selected = history.chat(selected_chat.id)
                    cwd = history.workspace / selected_project.folder if selected_project else history.workspace
                    sync_transcript(archive_id, history.entries(selected), cwd=cwd)
                    title.text = selected.title
                    saved_revision = revision
                else:
                    refresh_running_views()
            except (OSError, ValueError) as exc:
                show_error(exc)
            return
        if snapshot is None:
            title.text = selected_project.name if selected_project is not None else _conversation_title(())
            if rendered_session is not None:
                reset_transcript(None)
            return
        chat = visible.chat
        title.text = (chat.title if chat is not None and chat.title != "New chat" else
                      _conversation_title(snapshot["entries"]))
        sync_live_transcript(visible, snapshot)
        diagnostics = snapshot["diagnostics"]
        if diagnostics_cursor > len(diagnostics):
            diagnostics_log.clear()
            diagnostics_cursor = 0
        while diagnostics_cursor < len(diagnostics):
            diagnostics_log.push(diagnostics[diagnostics_cursor])
            diagnostics_cursor += 1

    async def toggle_session():
        nonlocal connecting
        clear_error()
        connection_error.visible = False
        if AGENTS.connection(owner) is not None:
            connecting = True
            session_button.set_enabled(False)
            try:
                await asyncio.to_thread(AGENTS.stop, owner)
            except Exception as exc:
                connection_error.text = f"Could not disconnect the provider cleanly: {exc}"
                connection_error.visible = True
            finally:
                api_key.value = ""
                connecting = False
                refresh()
            return
        models = configured_models()
        selected = model_select.value if model_select.value in models else next(iter(models), "")
        request = AgentRequest(
            owner=owner,
            workspace=shared.workspace_root(),
            config_root=account.root.parent / ".agent" if account else GENERATED_DIR / "agent",
            datasets=shared.SERVER.datasets if shared.SERVER else None,
            analysis=shared.analysis_root(account) if account else None,
            base_url=base_url.value.strip(),
            model=selected,
            additional_models=tuple(item for item in models if item != selected),
            image_models=tuple(image_models.value or ()),
            api_key=api_key.value or "",
            api=api.value,
        )
        connecting = True
        session_button.set_enabled(False)
        try:
            await asyncio.to_thread(AGENTS.connect_provider, request, shared_mode=shared.SERVER is not None, history=history)
            api_key.value = ""
            clear_error()
        except (OSError, RuntimeError, ValueError) as exc:
            api_key.value = ""
            connection_error.text = f"Could not connect the provider: {exc}"
            connection_error.visible = True
        finally:
            connecting = False
            refresh()
            refresh_history()

    async def run_slash(message, session):
        token, _, argument = message.strip().partition(" ")
        name = token[1:] if token.startswith("/") else ""
        argument = argument.strip()
        if name == "settings":
            open_connection_settings()
            return True
        if name == "new":
            if argument:
                raise ValueError("/new takes no argument.")
            current = visible_session()
            chat = current.chat if current is not None else selected_chat
            project = history.project(chat.project_id) if chat and chat.project_id else selected_project
            select_conversation(project=project)
            return True
        if name == "model":
            if argument and session is not None and session.active:
                await asyncio.to_thread(session.set_model, argument)
            elif argument:
                provider = AGENTS.connection(owner)
                if argument not in (provider.model_ids if provider else configured_models()):
                    raise ValueError("Choose a model configured under Agent connection in Settings.")
                model_select.value = argument
            else:
                model_select.run_method("showPopup")
            return True
        if name in SLASH_CONTROLS:
            if session is None or not session.active:
                raise RuntimeError("Send a message to open this chat before using the command.")
            await asyncio.to_thread(session.run_slash_control, name, argument)
            return True
        return False

    async def submit_prompt(session, message, **options):
        nonlocal selected_chat, follow_current
        if session is not None and session.active:
            await asyncio.to_thread(session.prompt, message, **options)
            return
        resume = selected_chat or (session.chat if session is not None else None)
        refresh()
        started = await asyncio.to_thread(
            AGENTS.prompt_chat, owner, message,
            chat_id=resume.id if resume is not None else None,
            project_id=selected_project.id if selected_project is not None else None,
            model=model_select.value, **options)
        selected_chat = started.chat
        follow_current = False
        refresh_history()

    async def launch_skill(launch):
        nonlocal sending
        session = visible_session()
        if (sending or connecting or archiving or approval is not None
                or (session is not None and session.running)):
            ui.notify("Finish the current Agent interaction before starting a skill.", type="warning")
            return
        navigate("Agent")
        clear_error()
        if (session is None or not session.active) and AGENTS.connection(owner) is None:
            open_connection_settings()
            return
        sending = True
        try:
            references = tuple(_attachment_reference(path, container=container_mode()) for path in launch.paths)
            await submit_prompt(
                session, f"/skill:{launch.name} {launch.instruction}", attachments=references,
                model_context=f"\n\n[{launch.panel} form settings]\n" + json.dumps(launch.settings),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            show_error(exc)
        finally:
            sending = False
            refresh()

    async def send(*, run_authorization=None):
        nonlocal linked_run, sending
        if sending or connecting or archiving:
            return
        clear_error()
        session = visible_session()
        provider = AGENTS.connection(owner)
        try:
            if uploading:
                raise RuntimeError("Wait for the attachments to finish uploading.")
            message = prompt.value or ""
            if run_authorization is not None:
                if view_context is not None or (session is not None and session.running):
                    raise RuntimeError("Use an idle Agent chat to authorize a timewalk batch.")
                message = message.strip() or "Extend the timewalk master with the authorized recordings."
            elif await run_slash(message, session):
                if prompt.value == message:
                    prompt.value = ""
                refresh()
                return
            sending = True
            use_live = session is not None and session.active
            if not use_live and provider is None:
                raise RuntimeError("Connect a provider in Settings before sending a message.")
            paths = tuple(attached_paths)
            if not message.strip() and not (paths or linked_run):
                return
            image_paths = [path for path in paths if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()]
            if len(image_paths) > MAX_PROMPT_IMAGES:
                raise ValueError(f"Attach up to {MAX_PROMPT_IMAGES} images per message.")
            if image_paths:
                snapshot = session.snapshot() if use_live else None
                active_model = snapshot.get("model") if snapshot else (model_select.value or provider.model)
                image_capable = snapshot.get("image_models", ()) if snapshot else provider.image_models
                if active_model not in image_capable:
                    raise ValueError("Select an image-capable model. Configure image support under Agent connection "
                                     "in Settings before starting the session.")
            run = registry.evidence_run(jobs, linked_run.id) if linked_run is not None else None
            references = tuple(_attachment_reference(path, container=container_mode()) for path in paths)
            model_context = ""
            if view_context is not None:
                identifier, view = view_context
                if isinstance(view, PanelInspection):
                    model_context = (f"\n\n[App context from {view.panel}. Call vmi_panel with action inspect, "
                                     f"operation {view.operation}, and this view_id to read the current preview.]\n"
                                     + json.dumps({"view_id": identifier}))
                else:
                    model_context = (f"\n\n[App context from {view.panel}. Call vmi_panel with action propose, "
                                     f"operation {view.operation}, and this view_id. {view.instruction}]\n"
                                     + json.dumps({"view_id": identifier, "parameters": view.settings,
                                                   **({"context": view.context} if view.context is not None else {})}))
            if image_paths:
                model_context += ("\n\n[Use the attached image for visible features. Label visual readings as estimates. "
                                  "Distinguish them from values verified using saved data.]")
            if run:
                model_context += ("\n\n[The user linked this run. Use vmi_panel with action measure and this job_id "
                                  "and the supplied measurement parameters to verify features against the saved data. "
                                  "Report the measurement method returned by the tool.]\n"
                                  + json.dumps(registry.measurement_context(run)))
            prompt_options = {}
            if run_authorization is not None:
                model_context += run_authorization.model_context()
                prompt_options["run_authorization"] = run_authorization
            if image_paths:
                account = shared.current_account()
                roots = (account.root, shared.SERVER.datasets, shared.analysis_root(account)) if account else ()
                prompt_options["images"] = await asyncio.to_thread(
                    lambda: tuple(prompt_image(path, roots=roots) for path in image_paths)
                )
            if run:
                prompt_options["linked_run"] = f"Linked run · {run.name} · {run.id}"
            prompt_options.update(model_context=model_context, attachments=references)
            draft = prompt.value
            await submit_prompt(session, message, **prompt_options)
            if prompt.value == draft:
                prompt.value = ""
            for path in paths:
                if path in attached_paths:
                    attached_paths.remove(path)
            if run is linked_run:
                linked_run = None
            if paths or run:
                refresh_attachments()
        except (OSError, RuntimeError, ValueError) as exc:
            show_error(exc)
        finally:
            sending = False
            refresh()

    async def abort():
        clear_error()
        session = visible_session()
        try:
            if session is not None:
                await asyncio.to_thread(session.abort)
        except RuntimeError as exc:
            show_error(exc)
        refresh()

    async def send_or_stop():
        if stop_visible:
            await abort()
        else:
            await send()

    async def browse_file():
        await attach_path("file")

    async def browse_folder():
        await attach_path("dir")

    session_button.on_click(toggle_session)
    attach_file.on_click(browse_file)
    attach_folder.on_click(browse_folder)
    model.on_value_change(lambda _: refresh())
    api.on_value_change(lambda _: refresh())
    load_models_button.on_click(load_models)
    model_select.on_value_change(request_model_change)
    send_button.on_click(send_or_stop)
    ui.on(completion_event, complete)
    ui.on(upload_event, receive_upload)
    prompt.on(
        "keydown", send,
        js_handler="(event) => { if (!event.defaultPrevented && event.key === 'Enter' && !event.shiftKey && !event.isComposing) "
                   "{ event.preventDefault(); emit(event); } }",
    )
    ui.context.client.on_connect(lambda: ui.run_javascript(AGENT_CHAT_JS.read_text(encoding="utf-8")))
    reset_transcript(None)
    refresh()
    refresh_history()
    shared.workspace_timer(0.4, refresh)
    shared.workspace_timer(0.4, refresh_panel)
    shared.workspace_timer(2.0, refresh_history)
    return open_view_context
