# Manual evaluation with Claude Pro (no API)

Before starting: disable memory, projects, web search and any tools. Record the model shown in the UI in
templates/run_metadata.json. Do not open manual/key.json or results/ during collection. Do not paste more than
one prompt per conversation.

1. Generate prompts (Windows PowerShell, repo root, venv active):
       python -m experiments.manual_export --round 1 --reps 1 --seed 0
   Default: 19 variants x 4 conditions = 76 prompts in manual\prompts\p0000.txt, p0001.txt and so on.
2. For each file: open a NEW conversation, paste the whole file, send once, copy the full reply, save it as
   manual\responses\<same name>.txt. Do not edit the reply and do not ask follow ups. Log it in
   templates\manual_run_log.csv. If the format is wrong, record it, do not fix it.
3. Round 2 (conditions D and S only, one correction round each, matched budget):
       python -m experiments.manual_export --round 2
   Repeat step 2 for the new files only.
4. Score and summarize:
       python -m experiments.manual_score
   Output: results\manual\items.csv and summary.json.
Limits: manual runs cannot control temperature or token logging, so cost and latency are not recorded and runs
are not exactly reproducible. Report that. With reps 1 the intervals are wide.
