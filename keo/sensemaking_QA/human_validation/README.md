# Human validation (KEO)

Friday 27 Nov 2026. The website is `pref_site/` (`python3 serve.py`, then http://127.0.0.1:8765/). The sign-in page states what is still needed. Passwords are in `pref_site/README.md`.

## Done: answer pairs

Blind pairwise ratings of Phi-4 KEO against length-matched chunks, 40 questions. Sides were randomized. System names were hidden. Both annotators finished, disagreed on 18 items, and set the final labels together: 23 graph, 4 chunk, 13 neither.

Humans chose Prefer A, Prefer B, or Neither. They did not use the five judge criteria. Do not pool these labels into the Haiku or Sonnet tables. The finished 40-pair study does not cover the Gemma-4 E4B disagreement. That pack is a separate page and has no labels yet. Do not give annotators `ratings/answer_calibration_n40_key.json`.

Consensus: `ratings/human_pref_consensus.json`.

## Needed now: severity

Annotator 1 labeled all 100 triples. Annotator 2 has not started. Open **Severity** after signing in as Annotator 2.

Pack: `ratings/severity_expert_n100.json` (the class to assign; the lexicon prior is stripped).
Key, offline only: `ratings/severity_expert_n100_key.json`.
Votes: `severity_votes_annotator{1,2,3}.json`, then `severity_consensus.json`.

Classes: catastrophic, hazardous, major, minor, none. Do not show the prior class.

## Not on the site yet

- Omissions. For each of the 83 questions: the risk the answer must cover, whether the answer covers it, and whether it adds a warning that does not belong. `revision_runs/expert_labeled/expert_risk_sheet.csv` is blank.
- E4B items where Haiku and Sonnet disagree are on the site at `pref_site/e4b.html` (17 pairs). A 24-item Phi-4 sheet also exists and is not that set.

## Legacy sheets

`sample_items.py` and `schema.json` are the older clarity, difficulty, and plausibility sheets. An interim Haiku fill of those sheets is not an independent check of the judge. The answer-pair pack above is the human result in the paper.

## Reporting

Report preference agreement, item-level disagreement, and the reconciled labels. Then report agreement with Haiku and with Sonnet after unblinding. Do not treat the labels as a gold standard for the auto-generated questions, and do not claim the severity arm reduces the omissions experts care about until the omission sheet is filled.
