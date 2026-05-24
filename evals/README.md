# Evaluation Experiments

This folder contains a reproducible experiment suite for Octave AI Agent.

## Task Set

`tasks.json` contains 30 simulation tasks across ODEs, stochastic simulation, signal processing, optimization, control, linear algebra, and numerical methods.

## Metrics

- Code generation success rate: generated text looks like runnable Octave code and the model call did not return an API error stub.
- Syntax success rate: first Octave syntax validation returns no issues.
- Execution success rate: first execution attempt succeeds before runtime repair.
- Automatic repair success rate: among runs that attempted syntax or runtime repair, the final code executes successfully.
- RAG lift: final success rate with `enable_rag=True` minus final success rate with `enable_rag=False` for the same model.
- Cloud/local latency: mean generation, execution, and total seconds grouped by backend.

## Run

Quick wiring check without LLM calls or Octave:

```powershell
poetry run python evals/run_eval.py --dry-run --limit 3
```

Full comparison with the default 30 tasks:

```powershell
poetry run python evals/run_eval.py --models qwen3.5-plus phi3:mini
```

Smaller smoke run:

```powershell
poetry run python evals/run_eval.py --models qwen3.5-plus phi3:mini --limit 5
```

Code-generation-only comparison:

```powershell
poetry run python evals/run_eval.py --models qwen3.5-plus phi3:mini --no-octave
```

Outputs are written under `output/evals/<timestamp>/`:

- `records.json`
- `records.csv`
- `summary.json`
- `summary.md`

## Seed RAG

Rebuild the RAG case store with clean references for all 30 evaluation tasks:

```powershell
python evals/seed_rag_cases.py
```

The script backs up the existing `rag_cases.json` before writing the new store.
