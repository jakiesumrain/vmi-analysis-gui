"""Run a short, read-only panel inspection in the selected deployment mode."""

import os
import subprocess

from . import shared
from .job_sandbox import panel_command


def run_panel_probe(command):
    env = dict(os.environ)
    cwd = str(shared.workspace_root())
    if shared.SERVER:
        account = shared.current_account()
        if account is None:
            raise shared.WorkspaceDenied("Sign in again to inspect the selected files.")
        cwd = str(account.root)
        env.update(VMI_WORKSPACE_DIR=cwd, VMI_CACHE_DIR=str(account.root / ".cache"),
                   VMI_SHARED_CONFIG="", PYTHONSAFEPATH="1", PYTHONNOUSERSITE="1")
        if shared.SERVER.manual_only:
            env.update(HOME=cwd, TMPDIR=str(account.root / ".cache"))
        else:
            command = panel_command(command, cwd, account.root, shared.SERVER.datasets, shared.analysis_root(account))
            cwd = None
    try:
        result = subprocess.run(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                capture_output=True, encoding="utf-8", timeout=60)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("File inspection timed out.") from exc
    if result.returncode:
        raise ValueError(result.stderr.strip() or "Could not inspect the selected files.")
    return result.stdout
