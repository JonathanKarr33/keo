# Sensemaking QA

This directory is the paper's evaluation pipeline: local knowledge-graph answers against text chunks, under a matched context budget, scored by pinned judges and by ROUGE-L where the task has a gold string.

The manuscript is `papers/latex/acl_latex.tex`. Task status is `todo.md` at the repo root. Human annotation is `human_validation/`.

## Environments

From the repo root:

```bash
# Paper evaluation and homemade benchmarks. Python 3.9.
python3.9 -m venv .venv
.venv/bin/python -m pip install -r keo/sensemaking_QA/requirements.txt

# Official LightRAG and GraphRAG only. Python 3.12.
python3.12 -m venv .venv-official
.venv-official/bin/python -m pip install -r keo/sensemaking_QA/requirements-official.txt
```

The Phi-4 server uses `.venv-mlx` and is separate. Paper judging uses the Claude Code CLI (`claude auth login`), not an API key. `OPENAI_API_KEY` in the repo `.env` is for the legacy GPT judge and for official indexing. Do not commit that file.

Run commands from this directory with `PYTHONPATH` set to the `keo/` package root when a script imports `sensemaking_QA` neighbors. The offline runner sets its own interpreter.

## What a run is

The published comparison is seven arms on 83 sensemaking questions: the graph, length-matched chunks, an under-filled chunk retriever, summaries, deduplicated chunks, an edge shuffle, and a label strip. Action items, 50 of them, are scored with ROUGE-L only. Haiku and Sonnet are reported separately. A nonsignificant gap is not equivalence.

`main.sh` is the old end-to-end demo. It is not the revision protocol.

## Commands that match the paper

Offline checks, no API calls:

```bash
bash run_offline_tests.sh
```

Homemade public-corpus comparison (text, neighborhood graph, rewired graph; or the LightRAG-style theme split). This does not call the GraphRAG or LightRAG programs:

```bash
python run_graphrag_bench_protocol.py --help
python run_grbench_protocol.py --help
```

Official packages, same 60 medical questions, each program's own retrieval:

```bash
../../.venv-official/bin/python run_official_baselines.py \
  --system both \
  --questions revision_runs/graphrag_bench/lightrag/low.json \
  --corpus revision_runs/graphrag_bench/medical_corpus.json \
  --out-dir revision_runs/official
```

Judge an existing answers file. `--provider openai --judge-grade legacy` is the GPT judge and is not a replacement for the published tables. Output directories whose path contains `anchored_rejudge` skip the extra four-criterion rubric.

```bash
python run_evaluation.py \
  --questions-file revision_runs/haiku_e4b_keo/questions.json \
  --answers-file ANSWERS.json \
  --output-dir OUT
```

## Layout

| Path | Role |
| --- | --- |
| `answer_generator.py`, `generate_ablation_answers.py` | Build the arm answers |
| `evaluator.py`, `run_evaluation.py` | Holistic judge, five-criterion mean |
| `graphrag_bench_protocol.py`, `grbench_protocol.py` | Homemade retrieval comparisons |
| `run_official_baselines.py` | Installed LightRAG and GraphRAG |
| `revision_protocol.py`, `prepare_revision_runs.py` | Graph copies, label restore, shuffles |
| `human_validation/pref_site/` | Expert site |
| `revision_runs/` | Finished and in-progress result files |
| `requirements.txt`, `requirements-official.txt` | The two install lists |

Knowledge-graph extraction lives in `../kg/` and uses `../kg/requirements.txt`. That list is unpinned and is not this environment.
