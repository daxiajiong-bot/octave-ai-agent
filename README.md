# Octave AI Agent

[中文说明](README_CN.md)

Octave AI Agent is an AI-powered command-line assistant for GNU Octave simulation tasks. It can generate Octave scripts from natural-language descriptions, execute simulations, save figures, retrieve similar RAG examples, and attempt automatic code repair when execution errors occur.

## Project Information

- Author: Wang Xianjiong, Artificial Intelligence Class 2201
- Institution: School of Computer Science and Technology, Guizhou University
- Advisor: Teacher Tang Jinchuan
- Research Direction: LLM-based agents for scientific computing and simulation workflows

This project explores how large language models can be integrated with traditional scientific computing tools. By combining code generation, GNU Octave execution, retrieval-augmented examples, local model deployment, and automatic error correction, the project aims to provide a practical prototype for simulation-oriented AI agents.

The system is designed for course projects, teaching demonstrations, research prototyping, and local large-model fine-tuning experiments. It emphasizes reproducibility, extensibility, and a clear separation between prompt design, model configuration, simulation execution, and RAG case management.

## Features

- Generate self-contained GNU Octave simulation code from natural-language tasks.
- Execute generated scripts and save text or figure outputs.
- Preview figures in Octave GUI mode and close them manually.
- Run simulations in background mode for automated testing.
- Switch between cloud OpenAI-compatible models and local Ollama models.
- Retrieve similar generation and repair cases from a lightweight RAG knowledge base.
- Store successful generation tasks and repair cases for future retrieval.

## Requirements

- Python 3.8 or later
- Poetry
- GNU Octave
- Optional: Ollama for local LLM inference

Check that Octave is available:

```powershell
octave --version
```

## Installation

```powershell
cd octave-ai-agent
poetry install
copy .env.example .env
```

Edit `.env` before running the project. Do not commit `.env` to GitHub.

## Model Configuration

Cloud backend example:

```env
CLOUD_API_KEY=your-cloud-api-key
CLOUD_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
CLOUD_DEFAULT_MODEL=qwen3.5-plus
```

Local backend example:

```env
LOCAL_API_KEY=ollama
LOCAL_BASE_URL=http://localhost:11434/v1
LOCAL_DEFAULT_MODEL=phi3:mini
```

When a cloud model is selected, the program reads the `CLOUD_*` variables. When a local model is selected, it reads the `LOCAL_*` or `OLLAMA_*` variables. Users can change API keys, base URLs, and model names in `.env` without modifying source code.

## Usage

Start interactive mode:

```powershell
poetry run octave-ai-agent interactive
```

Run with a specific cloud model:

```powershell
poetry run octave-ai-agent interactive --model qwen3.5-plus
```

Run with a local Ollama model:

```powershell
poetry run octave-ai-agent interactive --model phi3:mini
```

Execute an existing `.m` file:

```powershell
poetry run octave-ai-agent execute path/to/script.m
```

## RAG Knowledge Base

The default RAG file is:

```text
rag_cases.json
```

It contains two main types of cases:

- `generation`: successful task-to-code examples used before code generation.
- `fix`: error-repair examples used when generated code fails.

For formal evaluation, a read-only RAG setup is recommended to avoid contaminating benchmark results.

## Evaluation

Run a quick dry-run evaluation:

```powershell
poetry run python evals/run_eval.py --dry-run --limit 3
```

Run a small model comparison:

```powershell
poetry run python evals/run_eval.py --models qwen3.5-plus phi3:mini --limit 5
```

## Tests

```powershell
poetry run pytest tests/unit
```

## Notes

Please do not commit:

- `.env`
- `output/`
- `logs/`
- `.pytest_cache/`
- `__pycache__/`
- `.coverage`
- `coverage.xml`
- API keys, tokens, personal paths, or runtime outputs

## Acknowledgements

The author would like to thank the School of Computer Science and Technology, Guizhou University, for providing the learning and research environment. Special thanks are given to Teacher Tang Jinchuan for guidance on project direction, technical design, and experimental organization.

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
