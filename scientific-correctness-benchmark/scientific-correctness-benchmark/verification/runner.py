import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class RunResult:
    def __init__(self, ok, x=None, t=None, U=None, error=""):
        self.ok, self.x, self.t, self.U, self.error = ok, x, t, U, error


def run_candidate(path, config, timeout=120):
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out.npz")
        cmd = [sys.executable, "-m", "verification.worker", str(path), json.dumps(config), out]
        try:
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return RunResult(False, error="timeout")
        if p.returncode != 0:
            return RunResult(False, error=(p.stderr.strip().splitlines() or ["failed"])[-1][:300])
        d = np.load(out)
        try:
            x = np.array(d["x"], copy=True)
            t = np.array(d["t"], copy=True)
            U = np.array(d["U"], copy=True)
        finally:
            d.close()
        return RunResult(True, x, t, U)
