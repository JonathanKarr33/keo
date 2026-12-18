# KEO data release

Anonymous reproducibility package for a controlled comparison of graph context and text-chunk context under a matched budget. KEO is the local pipeline the protocol is run on. This package does not claim that the graph beats GraphRAG or LightRAG.

This directory is the final anchored release.

Check the files with no API key:

```bash
python3 verify_release.py
```

That recomputes every anchored mean, every official ROUGE-L score, and every homemade benchmark score from the shipped answer and judge files, then checks `SHA256SUMS`.

When the last judge finishes, rebuild from the repository root. The command replaces this directory. Do not hand-edit `scores.json`.

```bash
python3 keo/sensemaking_QA/build_data_release.py
```

## What is a score

A row in `scores.json` is reportable only when `reportable` is true. A benchmark is a graph test only when `reportable_as_graph_test` is true.

- `benchmarks/graphrag_bench_900_not_a_graph_test/` used 900-character chunks. Two chunks fill the 1,800-character budget before any neighbor is added. It is kept so the failed pass is visible. It is not the graph result.
- Gemma-4 31B Sonnet is complete and is in the table above.

The anchored means are the briefing result in the paper. The pre-anchor matrices are the setup. `anchored_means.csv` is the same table as below. `anchored_paired.csv` is each other arm minus KEO, with a bootstrap 95% interval and a Holm test across the six non-KEO arms. A gap is detected only when `detected` is true. The detected length-matched gaps in the finished files are E4B under Haiku and Gemma-4 31B under GPT.

## Anchored rescore

Holistic mean of five criteria, 83 questions, no failed questions: global perspective, theme identification, synthesis quality, strategic value, and pattern recognition.

| Run | Text | KEO | Length-matched | Summaries | Dedup | Shuffle | Labels removed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E4B Haiku | 2.417 | 2.222 | 2.508 | 2.590 | 2.467 | 2.267 | 2.195 |
| E4B Sonnet | 1.901 | 1.961 | 2.007 | 2.152 | 1.877 | 1.952 | 1.952 |
| E4B GPT | 2.347 | 2.386 | 2.439 | 2.511 | 2.325 | 2.330 | 2.352 |
| Phi-4 Haiku | 2.371 | 2.424 | 2.366 | 2.542 | 2.386 | 2.414 | 2.506 |
| Phi-4 Sonnet | 2.002 | 2.188 | 2.087 | 2.272 | 1.986 | 2.152 | 2.212 |
| Phi-4 GPT | 2.386 | 2.439 | 2.458 | 2.571 | 2.359 | 2.431 | 2.431 |
| Gemma-4 31B Haiku | 2.935 | 3.207 | 3.166 | 3.202 | 2.925 | 3.258 | 3.193 |
| Gemma-4 31B GPT | 2.802 | 2.908 | 3.075 | 2.973 | 2.802 | 2.942 | 3.058 |
| Gemma-4 31B Sonnet | 2.525 | 2.773 | 2.901 | 2.860 | 2.489 | 2.894 | 2.875 |

GPT is gpt-5.6-luna, a third judge on the anchored files. It is scored separately from Haiku and Sonnet and is not pooled with them.

## Official programs

GraphRAG 3.3.0 and LightRAG 1.5.8 use their own retrieval, not the 1,800-character cap. The answer model is gpt-5.6-luna. ROUGE-L on 60 questions, no failed answers.

| Program | basic or naive | local | global | hybrid |
| --- | --- | --- | --- | --- |
| GraphRAG 3.3.0 | 0.271 | 0.239 | 0.177 | |
| LightRAG 1.5.8 | 0.249 | 0.265 | 0.276 | 0.256 |

LightRAG hybrid is the program's combined entity and relation query. It is not the homemade theme split in `benchmarks/lightrag_style/`.

## This paper's retrieval

Same medical questions and a 1,800-character budget. With 280-character chunks under gpt-5.6-luna, text / neighborhood / rewired is 0.274 / 0.266 / 0.272. Text leads. Phi-4 and Gemma-4 31B are in `scores.json` under `this_paper_retrieval`.

On GRBench healthcare the gold string is the neighbor list. Real edges raise ROUGE-L, and rewiring the endpoints removes the gain. The other nine GRBench graphs were not used. Questions are `questions/grbench_healthcare.json`. The graph is `graphs/grbench_healthcare/`, one JSON file per node type, listed in `index.json`.

## Phi-4 follow-up

These are later graph conditions, not the anchored rescore of the published files.

- `phi4_labeled` — haiku: keo 2.417; sonnet: keo 2.120; gpt: keo 2.412
- `phi4_stripped` — haiku: keo 2.446; sonnet: keo 2.125; gpt: keo 2.388
- `phi4_shuffled` — haiku: keo_shuf 2.371; sonnet: keo_shuf 2.043
- `phi4_closed_book` — haiku: vanilla 2.111; sonnet: vanilla 1.651
- `phi4_supported` — haiku: keo 2.316; sonnet: keo 2.128
- `phi4_supported_shuffle` — haiku: keo_shuf 2.410; sonnet: keo_shuf 2.111
- `main_graph/phi4_labeled` — haiku: keo 2.349; sonnet: keo 2.065; gpt: keo 2.378
- `main_graph/phi4_stripped` — haiku: keo_norel 2.417; sonnet: keo_norel 2.080; gpt: keo_norel 2.381
- `main_graph/phi4_labeled_shuffle` — haiku: keo_shuf 2.282; sonnet: keo_shuf 2.010; gpt: keo_shuf 2.323
- `main_graph/phi4_labeled_shuffle_s29` — haiku: keo_shuf 2.342; sonnet: keo_shuf 2.101; gpt: keo_shuf 2.342
- `main_graph/phi4_labeled_shuffle_s47` — haiku: keo_shuf 2.342; sonnet: keo_shuf 1.995; gpt: keo_shuf 2.376

## Layout

| Path | Contents |
| --- | --- |
| `questions/` | 83 sensemaking questions, and the 60 GRBench healthcare questions |
| `graphs/` | Control graph, label-removed copy, 37-edge supported copy, GRBench healthcare graph split by node type |
| `answers/anchored/` | Published answer files that the anchored judges scored |
| `judges/anchored/` | One complete judge file per finished run |
| `official/` | GraphRAG 3.3.0 and LightRAG 1.5.8 answers |
| `benchmarks/` | Homemade retrieval answers. The 900-character folder is not a graph test |
| `scores.json` | Every headline number, full precision and rounded |
| `SHA256SUMS` | Hash of every shipped file except this list |

## Sources

The sensemaking questions are derived from public FAA narratives in OMIn. The medical document and questions are the public GraphRAG-Bench medical split. The healthcare graph is the public GRBench healthcare graph. No annotator names, passwords, or private maintenance text are included.

## Not in this release

API keys, annotator passwords, the second annotator's severity labels, index caches, and the LightRAG or GraphRAG vector stores. Those caches are not needed to check the scores.
