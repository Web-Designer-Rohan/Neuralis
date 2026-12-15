# AGENTS.md

Project instructions for AI coding agents working on Neuralis.

## Source of truth

- `context/NEURALIS_MASTER_SPEC.md` is the canonical specification.
- `context/execution-state.md` is the persistent resume point. Update it after
  each verified milestone.
- Keep `context/experiments.md` and `context/benchmark-results.md` factual.
  Every number must come from a real run with recorded configuration and seed.

## Hard rules

- No fabricated metrics, no unverified licenses, no test-set tuning.
- Do not commit datasets, checkpoints, `.venv/`, logs, or secrets.
- Never force-push. Never overwrite existing remote history.
- Do not present a pretrained model as from-scratch. Neuralis trains from
  random initialization only.

## Environment

- Python venv at `.venv` (Python 3.14, torch 2.9.1 CPU, numpy 2.5.5,
  tokenizers 0.23.3, PyYAML 6.0.5, pytest 9.2.0). See `requirements.lock`.
- CPU only. Use 2 torch threads (`training.threads: 2`) — measured fastest on
  this 4-vCPU VM.
- Run commands from the repository root with `.venv/bin/python`.

## Layout

- `src/neuralis/`: tokenizer, model, data, checkpoint, train, evaluate, generate.
- `configs/`: `baseline.yaml` (300-step baseline), `final.yaml` (release run).
- `scripts/`: `download_data.sh`, `prepare_data.py`.
- `tests/`: pytest suite. Run `.venv/bin/python -m pytest -q`.
- `context/`: provenance, architecture, experiments, benchmarks, execution state.

## Conventions

- Deterministic seeds everywhere; checkpoint contains RNG and data position.
- Pure functions of step for the LR schedule.
- Keep the smallest complete implementation (Ponytail). Add a dependency only
  when it removes real code or risk.
