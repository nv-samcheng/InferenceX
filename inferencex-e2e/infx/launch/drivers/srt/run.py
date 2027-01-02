"""One srt-slurm launch and the environment its children (git, uv, make, srtctl) run with."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from infx.config import repository_root
from infx.launch.backends.slurm import SlurmBackend, cli
from infx.launch.context import Launch, LaunchError
from infx.launch.policy import runtime_env
from infx.launch.request import LaunchRequest, RequestError

if TYPE_CHECKING:
    from infx.clusters import Cluster
    from infx.clusters.slurm import SrtSlurmSettings
    from infx.launch.lifecycle import Lifecycle
    from infx.launch.request import SrtRequest


@dataclass
class SrtRun:
    cluster: Cluster
    backend: SlurmBackend
    request: SrtRequest
    life: Lifecycle
    env: dict[str, str]
    srt: SrtSlurmSettings
    account: str | None

    @classmethod
    def create(
        cls, launch: Launch, request: SrtRequest, job_env: Mapping[str, str] | None = None
    ) -> SrtRun:
        """Children get the runtime settings: the cluster's, ``srt-slurm.env``, then ``job_env``."""
        backend = slurm_backend(launch)
        srt = backend.settings.srt_slurm
        if srt is None:
            raise LaunchError(f"cluster {launch.cluster.id!r} has no slurm.srt-slurm settings")
        env = runtime_env(launch.cluster, request, srt.env, job_env or {})
        env["SBATCH_PARTITION"] = backend.settings.partition
        env["SLURM_PARTITION"] = backend.settings.partition
        env.pop("VIRTUAL_ENV", None)
        root = str(repository_root())
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
        account = backend.settings.account or env.get("SLURM_ACCOUNT") or cli.default_account()
        run = cls(launch.cluster, backend, request, launch.life, env, srt, account)
        if run.packaged_ergo:
            env.pop("INFMAX_WORKSPACE", None)
        else:
            env["INFMAX_WORKSPACE"] = str(request.workspace)
        return run

    @property
    def packaged_ergo(self) -> bool:
        """This release packages clients and uses an unmodified SRT submodule."""
        return (
            self.request.is_agentic
            and self.request.framework == "sglang"
            and self.request.model_prefix == "ergo"
            and self.request.precision == "fp4"
            and "ergo/sglang/gb300-fp4/agentx/" in self.request.env.get("SRT_RECIPE", "")
        )

    @property
    def workspace(self) -> Path:
        """Return the request's runner workspace directory."""
        return self.request.workspace

    def prepend_path(self, directory: Path) -> None:
        """Put ``directory`` first on the children's ``PATH``."""
        self.env["PATH"] = os.pathsep.join(filter(None, (str(directory), self.env.get("PATH"))))


def require(request: LaunchRequest, *names: str) -> None:
    """Fail unless every variable is set: inputs only some lanes need."""
    missing = [name for name in names if not request.env.get(name)]
    if missing:
        raise RequestError.missing(*missing)


def slurm_backend(launch: Launch) -> SlurmBackend:
    """Return the launch's Slurm backend, or raise TypeError if it uses another backend."""
    if not isinstance(launch.backend, SlurmBackend):
        raise TypeError(
            f"{launch.path} needs the Slurm backend, got {type(launch.backend).__name__}"
        )
    return launch.backend
