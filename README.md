# LLM Sampling Benchmark

Benchmarking LLM sampling parameters (Temperature, Top-K, Top-P) using Ollama and Python to evaluate output determinism, hallucination rates, and JSON validity across multiple local language models. Includes automated benchmarking, CSV results, charts, and a PDF report.

## Setup

1. Install [Ollama](https://ollama.com).
2. Install the Python packages:
   ```bash
   pip install -r requirements.txt
   ```
3. The script downloads the models automatically. To download them beforehand:
   ```bash
   ollama pull llama3.2:3b
   ollama pull qwen2.5:3b
   ollama pull gemma4:e2b
   ```

## Usage

| Command | What it does |
|---|---|
| `python benchmark.py` | Full run |
| `python benchmark.py --quick` | Small smoke test |
| `python benchmark.py --resume` | Continue an interrupted run |
| `python benchmark.py --report-only` | Rebuild tables, charts and report from saved answers |

Results are saved in `results/` (on Kaggle: `/kaggle/working/results`).

**Note:** A full or `--quick` run overwrites the saved results. Back them up first.

## Team Contributions

- azwerraza: Benchmark script and Ollama integration
- Mahnoor237: Prompt design and evaluation metrics
- muniza332: Results analysis, charts, PDF report and documentation
