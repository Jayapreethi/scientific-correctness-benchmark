# Windows PowerShell setup
    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope Process Bypass
    pip install -r requirements.txt
    pip install -e .
    python -m mutations.generate
    python -m verification.calibrate
    python -m pytest -q
    python -m experiments.validate_variants
    python -m experiments.run_pilot --model stub --dry-run --reps 1 --out results\dryrun
    python -m experiments.analyze results\dryrun
Not validated on Windows by the author. verification\worker.py imports the POSIX resource module for a memory
limit; on Windows that import fails. Use the patched worker in this repo (guarded import) and run under WSL if
anything else differs. Run untrusted model code in a container or WSL, not directly on the host.
