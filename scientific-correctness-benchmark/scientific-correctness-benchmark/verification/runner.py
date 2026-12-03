import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import uuid

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SANDBOX_IMAGE = os.environ.get("BENCHMARK_SANDBOX_IMAGE", "scientific-correctness-benchmark:audit-candidate")


class RunResult:
    def __init__(self, ok, x=None, t=None, U=None, error=""):
        self.ok, self.x, self.t, self.U, self.error = ok, x, t, U, error


def _docker_available():
    try:
        p = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=20)
        return p.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def run_candidate(path, config, timeout=120):
    if not shutil.which("docker") or not _docker_available():
        return RunResult(False, error="Docker sandbox unavailable; refusing host execution")

    candidate = pathlib.Path(path).resolve()
    if not candidate.is_file():
        return RunResult(False, error="candidate file not found")

    with tempfile.TemporaryDirectory(prefix="benchmark-sandbox-") as tmp:
        tmpdir = pathlib.Path(tmp)
        tmpdir.chmod(0o755)
        mounted_candidate = tmpdir / "candidate.py"
        shutil.copyfile(candidate, mounted_candidate)
        mounted_candidate.chmod(0o644)
        outdir = tmpdir / "out"
        outdir.mkdir()
        outdir.chmod(0o777)
        out = outdir / "out.npz"
        container_name = f"benchmark-sandbox-{uuid.uuid4().hex}"

        cmd = [
            "docker", "run", "--rm", "--name", container_name, "--network", "none", "--read-only", "--user", "10001:10001",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", "32", "--cpus", "1", "--memory", "512m",
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m",
            "--mount", f"type=bind,src={mounted_candidate},dst=/sandbox/candidate.py,readonly",
            "--mount", f"type=bind,src={outdir},dst=/sandbox/out",
            "--workdir", "/benchmark",
            SANDBOX_IMAGE,
            "python", "/sandbox/worker.py",
            "/sandbox/candidate.py", json.dumps(config), "/sandbox/out/out.npz",
        ]
        try:
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                cleanup = subprocess.run(["docker", "rm", "--force", container_name], capture_output=True, text=True, timeout=20)
            except (OSError, subprocess.TimeoutExpired):
                return RunResult(False, error=f"timeout; could not remove container {container_name}")
            if cleanup.returncode != 0:
                return RunResult(False, error=f"timeout; could not remove container {container_name}: {cleanup.stderr.strip()}")
            return RunResult(False, error="timeout")
        if p.returncode != 0:
            error = (p.stderr.strip().splitlines() or ["failed"])[-1][:300]
            return RunResult(False, error=error)
        if not out.is_file():
            return RunResult(False, error="sandbox did not produce output")
        with np.load(out, allow_pickle=False) as d:
            x = np.array(d["x"], copy=True)
            t = np.array(d["t"], copy=True)
            U = np.array(d["U"], copy=True)
        return RunResult(True, x, t, U)
