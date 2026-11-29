# KEO human-validation site

Friday 27 Nov 2026. Serve from this directory:

```bash
cd keo/sensemaking_QA/human_validation/pref_site
python3 serve.py
```

Open http://127.0.0.1:8765/. Passwords stay offline: Annotator 1 `keo`, Annotator 2 `eok`, Adjudicator `adj`.

| Page | URL | Status |
|------|-----|--------|
| Sign in | http://127.0.0.1:8765/ | Says what is still needed |
| Pairs | http://127.0.0.1:8765/rate.html | Done. Both annotators finished 40 blind pairs. Open only to review. |
| Severity | http://127.0.0.1:8765/severity.html | Needed now. Annotator 1 labeled all 100 triples. Annotator 2 has not started. |
| Conflicts | http://127.0.0.1:8765/adjudicate.html | After a second severity pass exists. Answer-pair conflicts are already resolved. |
| Status | http://127.0.0.1:8765/status.html | Counts on disk |

## Still needed

1. Annotator 2 labels the 100 severity triples: catastrophic, hazardous, major, minor, or none. No prior class is shown. The lexicon key `severity_expert_n100_key.json` stays offline.
2. After both severity labels exist, an omission pass: for each question, the risk an answer must cover, whether the answer covers it, and whether it warns about something it should not. That form is not on the site. The sheet `revision_runs/expert_labeled/expert_risk_sheet.csv` is blank.
3. E4B disagreements are ready at http://127.0.0.1:8765/e4b.html. Seventeen blind pairs, KEO versus length-matched chunks, on questions where the anchored Haiku and Sonnet scores prefer opposite arms. Votes are `../ratings/e4b_pref_votes_annotator{1,2}.json`. The key `e4b_disagreement_key.json` stays offline. The Phi-4 disagreement sheet is a different set.

## Answer pairs (finished)

Primaries chose Prefer A, Prefer B, or Neither. Sides were randomized and system names were hidden. The two annotators set the final labels together: 23 graph, 4 chunk, 13 neither. Consensus is `../ratings/human_pref_consensus.json`. Do not give annotators `answer_calibration_n40_key.json`.

## Severity

1. Annotator 2 opens **Severity** and labels each triple.
2. Class disagreements, once a second pass exists, go to the adjudicator queue on that page.
3. Consensus is written to `severity_consensus.json`. Primary votes are also mirrored into `severity_expert_n100.json`.

## Outputs

- Pairs: `../ratings/human_pref_votes_annotator{1,2,3}.json`, `human_pref_labels.csv`, `human_pref_consensus.json`
- Severity: `../ratings/severity_votes_annotator{1,2,3}.json`, `severity_labels.csv`, `severity_consensus.json`
