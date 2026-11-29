# Revision todos (ARR reviews)

Sunday 29 Nov 2026, afternoon. The anchored rejudge is finished. Restored-graph Haiku and Sonnet are both complete, and those means are in the follow-up text. GPT-5.6 Luna on the published E4B files is in that same section. Annotator 1 has finished the 17 E4B disagreements. Manuscript source is `papers/latex/acl_latex.tex`. The review PDF ends the conclusion on the last line of page 8. Limitations start on page 9.

## Done in the manuscript

- [x] **Reframe the contribution.** The abstract and the three contribution items say this is a protocol. Length bias and judge disagreement are named as already known. KEO is the pipeline the protocol is run on. A disagreement is both scores. A nonsignificant 31B gap is not equivalence.
- [x] **Opening a reviewer can follow.** The introduction cites GraphRAG and LightRAG, says the judges do not see the retrieved context, and gives the section order. The evaluation section follows the same three questions.
- [x] **Rebuild Related Work.** OMIn is the corpus. GraphRAG and LightRAG are contrasted with what KEO actually runs.
- [x] **Pipeline readability.** Record-to-graph steps, DFS verbalization, component summaries, and the risk arm are in the method. The unused router is marked unused. Cosine is clipped at 0 before edge relevance.
- [x] **Public-corpus story, in black.** GraphRAG-Bench, the LightRAG-style split, and GRBench healthcare are in the follow-up section for Phi-4, gpt-5.6-luna, and Gemma-4 31B. Text leads when the gold answer is a summary. Real edges help when it is the neighbor list. These are this paper's retrieval rules, not those programs.
- [x] **Anchored E4B rescore, reported separately.** Both judges are in the follow-up section and do not replace the published tables. Phi-4 and Gemma-4 31B are complete under both judges and are in black.
- [x] **Layout.** Figure 1 is in the method. Conclusion ends at the bottom of page 8.

## Passed

- [x] **Labeled, stripped, supported graph, supported shuffle, closed-book.** Haiku and Sonnet scored the earlier Phi-4 files. On the restored control graph, GPT scores labeled 2.378 and labels removed 2.381.
- [x] **Restored-graph shuffles, GPT only.** Seeds 13, 29, and 47 score 2.323, 2.342, and 2.376, against 2.378 for the intact labeled graph. 83 questions, no failures. Legacy grade. Not a replacement table.
- [x] **E4B answers under GPT.** Same published files, current anchored prompt, legacy grade. Text 2.347, KEO 2.386, length-matched chunks 2.439, summaries 2.511, dedup 2.325, shuffle 2.330, label removal 2.352. GPT takes the same side as Haiku. In the follow-up section. Not a replacement of the published tables.
- [x] **GraphRAG-Bench medical, edges inside the budget.** gpt-5.6-luna 0.274 / 0.266 / 0.272, Phi-4 0.273 / 0.251 / 0.253, Gemma-4 31B 0.299 / 0.291 / 0.289. The 900-character-chunk pass did not test the graph.
- [x] **LightRAG-style dual retrieval.** gpt-5.6-luna 0.259 / 0.242 / 0.265 / 0.246, Phi-4 0.257 / 0.233 / 0.253 / 0.251, Gemma-4 31B 0.293 / 0.241 / 0.279 / 0.257.
- [x] **GRBench healthcare.** Luna 0.011 / 0.148 / 0.034, Phi-4 0.008 / 0.094 / 0.008, Gemma-4 31B 0.008 / 0.128 / 0.007. Haiku and Sonnet have not scored these files.
- [x] **Official GraphRAG 3.3.0.** Same 60 medical questions, the program's own retrieval. Basic 0.271, local 0.239, global 0.177. In `papers/REVIEW_RESPONSE.md`, not in the published tables.
- [x] **Official LightRAG 1.5.8.** Same 60 questions, the program's own retrieval. Naive 0.249, local 0.265, global 0.276, hybrid 0.256. 60 of 60 in every mode, no failures. In the letter, not in the published tables.
- [x] **Phi-4 Haiku, anchored.** Text 2.371, KEO 2.424, length-matched chunks 2.366, summaries 2.542, dedup 2.386, shuffle 2.414, label removal 2.506. In the follow-up section. Not a replacement of the pre-anchor tables.
- [x] **Phi-4 Sonnet, anchored.** Text 2.002, KEO 2.188, length-matched chunks 2.087, summaries 2.272, dedup 1.986, shuffle 2.152, label removal 2.212. In the follow-up section. Not a replacement of the pre-anchor tables.
- [x] **Gemma-4 31B Haiku, anchored.** Text 2.935, KEO 3.207, length-matched chunks 3.166, summaries 3.202, dedup 2.925, shuffle 3.258, label removal 3.193. In the follow-up section. Not a replacement of the pre-anchor tables.
- [x] **Gemma-4 31B Sonnet, anchored.** Text 2.525, KEO 2.773, length-matched chunks 2.901, summaries 2.860, dedup 2.489, shuffle 2.894, label removal 2.875. In the follow-up section. Not a replacement of the pre-anchor tables.
- [x] **Restored control graph, Haiku and Sonnet.** Haiku: labeled 2.349, labels removed 2.417, seeds 13 / 29 / 47 at 2.282 / 2.342 / 2.342. Sonnet: labeled 2.065, labels removed 2.080, seeds 2.010 / 2.101 / 1.995. In the follow-up text, kept distinct from the fallback-phrase strip (+0.029 / +0.005 / −0.024). Not a replacement of the published tables.

## Not a code run

- [ ] **Annotator 2 and the omission sheet.** Annotator 1 labeled all 100 severity triples. `expert_risk_sheet.csv` is still blank. Annotator 1 finished the 17 E4B pairs on the site: 13 graph, 1 chunk, 3 neither. Of the 14 choices that name a side, 11 match anchored Sonnet and 3 match anchored Haiku. That sentence is in the expert section. It does not change the anchored full-set means (chunks 2.007, KEO 1.961). Annotator 2 has not rated this pack.
- [x] **Put the finished third-judge and official-baseline means in the response, not in the old tables.** E4B GPT, the three shuffle seeds, the Phi-4 Haiku rescore, official GraphRAG, and all four official LightRAG modes are in `papers/REVIEW_RESPONSE.md`.
- [ ] **Release.** Local package is `keo/sensemaking_QA/data_release/`. It includes Gemma-4 31B Sonnet and the restored-graph judge files. The anonymous link is still not uploaded.
