"""Administrator-provisioned Julia tools for shared panel jobs."""

from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path


CENTROID_MODULE = "vmi_analysis.centroiding.process_andor_vmi_PICASSO_v5_h5_batch"
PBASEX_MODULE = "vmi_analysis.pes_julia"
GATED_SPECTRA_MODULE = "vmi_analysis.ion_gated_electron_spectra"
COVARIANCE_MODULES = {"vmi_analysis.shot_covariance", "vmi_analysis.tof_energy_covariance"}
ENV_KEYS = ("VMI_MANAGED_JULIA_EXE", "VMI_MANAGED_PBASEX_PROJECT", "VMI_MANAGED_JULIA_ID")


def _digest(root, paths):
    digest = sha256()
    for path in sorted(set(paths)):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _depot_environment(depot):
    return {"JULIA_DEPOT_PATH": str(depot) + os.pathsep, "JULIA_PKG_OFFLINE": "true"}


@dataclass(frozen=True)
class ManagedJulia:
    root: Path
    executable: Path
    depot: Path
    hgcm: Path | None
    pbasex: Path | None
    pbasex_project: Path | None
    hgcm_id: str | None
    pbasex_id: str | None

    @classmethod
    def load(cls, config, *, protected):
        from vmi_analysis.centroiding.hgcm_backend import hgcm_repo_path
        from vmi_analysis.pes_julia import _linked_repo, julia_project_files, pbasex_repo_path

        if not isinstance(config, dict) or not {"root", "executable", "depot"} <= config.keys():
            raise ValueError("Managed Julia requires root, executable, and depot paths.")
        root = Path(config["root"]).expanduser()
        if not root.is_absolute() or not root.is_dir():
            raise ValueError("The managed Julia root must be an existing absolute directory.")
        root = root.resolve()
        if any(root.is_relative_to(path) or path.is_relative_to(root) for path in protected):
            raise ValueError("Use a separate managed Julia directory outside datasets and workspaces.")

        def entry(key, *, file=False):
            path = (root / config[key]).resolve()
            if (not path.is_relative_to(root) or path == root
                    or not (path.is_file() if file else path.is_dir())):
                raise ValueError(f"Managed Julia {key} must exist inside the managed Julia root.")
            return path

        executable, depot = entry("executable", file=True), entry("depot")
        if not os.access(executable, os.X_OK):
            raise ValueError("The managed Julia binary must be executable.")
        hgcm = hgcm_repo_path(entry("hgcm_checkout")) if "hgcm_checkout" in config else None
        pbasex = pbasex_repo_path(entry("pbasex_checkout")) if "pbasex_checkout" in config else None
        project = entry("pbasex_project") if "pbasex_project" in config else None
        if (pbasex is None) != (project is None):
            raise ValueError("The managed pBASEX project must link the configured pBASEX checkout.")
        if hgcm is None and pbasex is None:
            raise ValueError("Configure at least one managed Julia checkout.")

        def active_files(environment):
            files = julia_project_files(executable, environment, env=_depot_environment(depot))
            if any(not path.is_relative_to(root) or not path.resolve().is_relative_to(root) or not path.is_file()
                   for path in files if path is not None):
                raise ValueError("The active Julia project and manifest must be files inside the managed Julia root.")
            return files

        def identity(repo, files):
            return _digest(root, [executable, repo / "Project.toml", *(repo / "src").rglob("*.jl"),
                                  *(path for path in files if path is not None)])

        hgcm_id = identity(hgcm, active_files(hgcm)) if hgcm else None
        pbasex_id = None
        if project is not None:
            files = active_files(project)
            if _linked_repo(project, project_files=files) != pbasex:
                raise ValueError("The active managed pBASEX manifest must link the configured pBASEX checkout.")
            pbasex_id = identity(pbasex, files)
        return cls(root, executable, depot, hgcm, pbasex, project, hgcm_id, pbasex_id)

    def environment(self, checkouts):
        return {
            "VMI_MANAGED_JULIA_EXE": str(self.executable),
            "VMI_MANAGED_PBASEX_PROJECT": str(self.pbasex_project) if self.pbasex in checkouts else "",
            "VMI_MANAGED_JULIA_ID": self.hgcm_id if self.hgcm in checkouts else "",
            **_depot_environment(self.depot),
        }


def command_checkout(command):
    """Read checkout arguments from the supported panel commands."""
    if not command or len(command) < 3 or command[1] != "-m":
        return None
    args = list(map(str, command[3:]))

    def value(flag):
        matches = [args[index + 1] if arg == flag and index + 1 < len(args) else arg.partition("=")[2]
                   for index, arg in enumerate(args) if arg == flag or arg.startswith(flag + "=")]
        if len(matches) > 1:
            raise ValueError(f"Use one {flag} option for a shared Julia job.")
        return matches[0] if matches else ""

    if command[2] == CENTROID_MODULE and value("--backend") == "hgcm":
        return "hgcm", value("--hgcm-repo")
    if command[2] == PBASEX_MODULE:
        return "pbasex", value("--pbasex-repo")
    if (command[2] == GATED_SPECTRA_MODULE or command[2] in COVARIANCE_MODULES) and (repo := value("--managed-pbasex")):
        return "pbasex", repo
    return None
