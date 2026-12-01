# Evaluation protocol

## Pre-run freeze

Before model evaluation, freeze:

1. the Git commit and dependency lock,
2. `configs/thresholds.json`,
3. `configs/experiment.yaml`,
4. variant manifest and labels,
5. prompts and parsing rules.

The frozen commit and SHA-256 hashes must be recorded in `templates/run_metadata.json`.

## Manual protocol

- Disable memory, projects, web search, tools, browsing, and extensions.
- Open a fresh conversation for every prompt.
- Submit one prompt and collect one reply; do not ask follow-up questions.
- Preserve the exact reply, including formatting and missing fields.
- Record the model name exactly as shown in the UI.
- Keep `manual/key.json` outside public releases and private from model contexts.
- Do not inspect model prompts or responses for variants outside the collection group.

## Reporting

Report model version, date, UI mode, temperature if known, thinking mode, tools disabled, seed, reps,
conditions, parse failures, and any platform retry or regeneration. No public result should claim general
model-scientific ability beyond this single Fisher-KPP pilot.
