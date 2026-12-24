# Application architecture

VMI Analysis is one NiceGUI server with a panel registry, a shared job scheduler, and an embedded Agent. `gui/app.py` composes navigation, authentication integration, settings, panels, and shutdown. `gui/panel_operations.py` explicitly assembles the Agent registry from panel-owned declarations.

![Architecture map showing the browser, server components, execution workers, and result stores](assets/architecture.svg)

All source paths below are relative to [`src/vmi_analysis`](../src/vmi_analysis/).

| Area | Code | Responsibility |
| --- | --- | --- |
| Workbench and views | `gui/app.py`, `gui/panels/`, `gui/theme.py`, `gui/assets/` | Forms, plots, panel navigation, approvals, and rendering. |
| Panel contract | `gui/agent_panels.py`, `gui/panel_operations.py` | Operation discovery, request validation, artifact discovery, and approved-run measurements. |
| Interactive Agent | `agent_backend.py`, `agent_history.py`, `gui/agent_api.py`, `gui/panels/agent.py` | Pi RPC sessions, saved chats and projects, provider connection, proposal review, and cleanup. |
| Job execution | `gui/jobs.py`, `gui/resources.py`, `gui/job_sandbox.py` | Queue, owner checks, resource reservations, process launch, cancellation, and terminal state. |
| Shared deployment | `gui/shared.py`, `gui/workspace_io.py` | Accounts, request policy, per-user settings, and protected file access. |
| Reviewed Python | `gui/analysis_runs.py`, `gui/analysis_definition.py`, `analysis_worker.py`, `analysis_container.py` | Approved script snapshots, run records, artifact handling, and saved analysis forms. |
| Scientific implementation | `centroiding/`, `circularization/`, `gmd/`, `imaging/`, and top-level ion and PES modules | Scientific algorithms and standalone command-line entry points. |

## Follow a panel request

![Manual and Agent entry points converge at the panel builder, then share the scheduler and results](assets/execution.svg)

1. A manual form invokes the panel's job builder. An Agent request uses `vmi_panel` and `PanelRegistry.prepare` to call the same builder with named parameters. The builder validates input and creates an unsubmitted `Job` with its CLI arguments, working directory, resolved form snapshot, and output references.
2. The Agent's proposal presents the resolved run for review. A seeded timewalk batch can use authorization from **Run after preflight**. The session holds that authorization for one reply, and the workbench compares the prepared job with the authorized scope before submission. A `PanelView` can bind permitted edits and rebuild against the original plot or run. The same contract supports interactive actions such as Trig Calibration fitting, Ion momenta gates and reconstruction, and Live TPX3 receiver control.
3. `JobManager.submit` records ownership and checks paths in shared mode. It queues the job and reserves input, output, and exclusive resources. Reads can overlap with reads. Conflicting writes wait. A workflow reserves all of its stages for the run.
4. The runner starts the scientific subprocess and collects logs, progress, and terminal status. Cancellation stops the process tree. A workflow stage can provide a `Stage.result` for the ordinary panel to open. A `Checkpoint` can release the worker while waiting for a user decision.
5. `JobView` renders the run. The panel reads outputs from the job snapshot so later edits to the form cannot redirect results. `attach_builder` and `adopt_agent_form` restore Agent-approved settings when the view attaches and preserve subsequent manual edits.

## Agent requests and evidence

The browser Agent panel talks to the Pi RPC process through `AgentSession`. The launcher appends the VMI Analysis Agent identity and workbench instructions to Pi's system prompt. `vmi_panel` exposes `describe`, `propose`, `status`, `wait`, `inspect`, and `measure`. Inspection uses a `PanelInspection` tied to one browser tab. Exact measurements require a supported completed run visible to the current account. See the [capability matrix](agent-first-design.md#agent-capabilities).

`AgentSession` copies bundled skills into the session configuration before it
starts Pi. A `SkillLaunch` can pass the selected panel input and settings as
the first chat message. The TPX3 skills use registered panel operations.
The [scan report skill](agent-first-design.md#vmi-scan-reports) combines
panel jobs with reviewed Python analyses. It uses the same approval
and account boundaries as other Agent jobs.

Local Pi reads the session's skills directly. In sandboxed shared mode,
the container entrypoint copies them from the read-only `/agent/skills`
mount into Pi's temporary configuration. The workbench snapshots each
approved Python script separately. The analysis worker uses the declared
inputs and its own output directory. A script that needs a skill helper
must include the relevant definitions in the reviewed source. The worker
has no access to the Agent container's temporary configuration.

## Scientific handoffs

- Electron Delay Scan, Electron–Ion Covariance, and TOF–Electron Covariance select the Centroiding backend per scan. HGCM uses the saved Centroiding detector settings. Checkpoint identities keep the results of different backends and detector configurations separate.
- Circularize checkpoint export writes an integer NumPy histogram and a paired HDF5 file with corrected event coordinates, a complete processed-shot roster, and explicit histogram bin edges. PES → PBASEX uses the integer image for Poisson errors or the HDF5 checkpoint for shot-bootstrap errors.
- PES → PyAbel builds its pooled image from a corrected HDF5 checkpoint for shot uncertainties. Its bootstrap subprocess uses the full shot roster and repeats the inversion for each resampled image.
- PES → PBASEX uses the selected Julia checkout locally or the prepared Julia environment in shared mode. The fit supplies the detector quadrants, calibration and peak windows. The uncertainty job uses the currently selected basis. For simultaneous fitting, the Julia bridge combines per-shot component projections for each draw.
- Both PES tabs use `pes_slice.py` for the angular bin weights in FWHM integration. PyAbel samples the inverted image. The GUI adapter in `pes_julia_slice.jl` applies the same weights to the PBASEX slice. The two PBASEX traces share the inversion's angular basis.
- For shot data, `pes_joint.py` fits the signed component spectra from either tab. The energy fit supplies the initial centers, widths, profiles, range and baseline type. Per-peak limits restrict the fitted areas while retaining a background for each selected order. The pooled fit starts the bootstrap refits. See [the fitting procedure](manual.pdf#nameddest=subsubsection.5.9.3).
- The timewalk skill scans prefixed calibration inputs for restarts before review. The operation reports skipped recordings and chains the accepted statistics HDF5 files in order. It keeps the stage outputs and publishes the final master path. Optional target stages produce a separate seeded dump and corrected output. Ion TOF and Ion momenta select science dumps and corrected targets for their latest-dump shortcuts.
- TOF–Electron Covariance uses a centroid checkpoint followed by a timestamp-matched covariance stage at each delay. The HDF5 archive stores both control modes, TOF and energy bin edges, bootstrap estimates, and matched shot arrays. The panel and Agent read the archives from the submitted job's output folder.
- Live Electron subscribes to the camera publisher in the workbench process. Each preview warms its HGCM and pBASEX worker with overlapping synthetic flashes and discards one complete test exchange before subscribing. No warmup data enters the plots or counters.
  The worker reads one private frame slot through a Linux memory file or a Windows session-local mapping. The server signals each frame over stdin and waits for the entire histogram and spectrum reply before reusing the slot. If the server cannot allocate a mapping, it sends raw frames over stdin instead. The camera's ZeroMQ format is unchanged.
  Shared deployments use the configured camera address and managed Julia checkouts. In sandboxed mode the worker receives a read-only frame descriptor, opens calibration files and processes frames inside Bubblewrap with networking disabled.

The Agent's ordinary shell and file tools run inside its own session. A reviewed Python analysis takes a separate route through the queue and runs a saved script snapshot. The run record stores the script digest, input references and file metadata, parameters, runtime, logs, and outputs. A saved analysis form describes fields and result views for the approved script. The app renders those declarations with its own controls.

## State and recovery

| State | Owner | Lifetime |
| --- | --- | --- |
| Active view, plot selection, contextual Agent request | Browser tab and its server-side view | Current view session |
| Live Agent process and pending proposals | `AgentManager` / `AgentSession` | Current server process |
| Agent projects, saved chats, Pi context | `AgentHistory` and Pi | Account-local disk |
| Queue, job ownership, status, reservations, checkpoints | `JobManager` | Current server process |
| Saved form settings | NiceGUI storage in local mode, account `settings.json` in shared mode | Disk |
| Scientific output, calibration, workflow export, approved Python record | Workspace and account analysis storage | Disk |
| Model API key | Account connection in memory and active child environment | Until provider disconnect or server shutdown |

A reconnect can reattach to live jobs or an Agent session in the same process.
Open a saved chat in the Agent sidebar and send a message to resume it. VMI
loads the displayed transcript and starts Pi with the chat's saved context.
Projects associate chats with working directories inside the workspace. The
account's provider connection follows the user across chats. After a server
restart, connect the provider again or start the GUI from the desktop client.
A resumed chat uses the current account's mounts and requests fresh approval
for any new panel proposal.

`AgentHistory` keeps messages, approval decisions, and workflow result records
in time order. While a job is available on the server, its chat card can show
the workflow console and open stage results in their panels. Saved result
records can also refer to plots on disk.

Saved results and records also reopen from disk. A portable workflow restores
form values. Save a Trig Calibration session separately to preserve rings,
masks, and fits.

`vmi_analysis.paths` resolves the workspace. A checkout defaults to the repository root and an installed copy uses its startup directory. `VMI_WORKSPACE_DIR` overrides the default. Local generated previews live under `.cache/vmi-analysis/` by default. In shared mode the account supplies the workspace and cache roots. `centroiding/options.py` owns its option defaults and CLI serialization. `gui/settings.py` owns GUI persistence and read-only migration from older settings.

## Execution and trust

| Mode | Standard panel jobs | Agent session | Reviewed Python runs |
| --- | --- | --- | --- |
| Local single user | Host process under the local OS user | Local Pi process by default | Host Python with the local user's permissions |
| Manual-only shared | Host process under the shared Linux service account | Disabled | Disabled |
| Sandboxed shared | Bubblewrap per subprocess, including workflow stages | Docker or Podman per active account session | A fresh Docker or Podman worker per run |

A shared server authenticates HTTP and Socket.IO requests, scopes the queue to the account, and binds to loopback. Shared panel jobs in Bubblewrap see the account's writable workspace, read-only shared datasets and analysis records, and the required runtime files. The Agent container has a writable workspace, a writable history mount for its current chat, and read-only input mounts. The reviewed Python container has read-only inputs and a writable run-output folder, with networking disabled. Browser file downloads use protected file handles. See the [deployment guide](shared-server.md#security-boundary).

Manual-only shared mode keeps application-level path checks and ownership. All panel jobs inherit the service account's permissions, so cross-account reads and writes remain possible. Linux permissions still govern access to host files and shared datasets. The [manual-only setup](shared-server.md#manual-only-shared-mode) explains the required trust and service-account setup.

## Development

Use the [panel playbook](panel-development.md) to choose a job, inspection, or interactive view contract. Follow the [GUI design guide](DESIGN.md) for panel composition and the [contributor checks](../CONTRIBUTING.md#local-tests) before review.
