# KEO human-validation site

Friday 27 Nov 2026. Serve from this directory:

```bash
cd keo/sensemaking_QA/human_validation/pref_site
python3 serve.py
```

Open http://127.0.0.1:8765/. Passwords stay offline: Annotator 1 `keo`, Annotator 2 `eok`, Adjudicator `adj`.

| Page | URL | Status |
|------|-----|--------|
| Sign in | http://127.0.0.1:8765/ | Says what is still needed, then opens the progress page |
| Progress | http://127.0.0.1:8765/home.html | After sign-in. Counts for every pack, for both raters |
| Claims | http://127.0.0.1:8765/sourcecheck.html | Needed now. Two raters mark each claim stated, contradicted, or absent. The arm and the model label stay in the key, off this site. Adjudicator 3 sees only disagreements. |
| Omissions | http://127.0.0.1:8765/omission.html | Needed now. Twenty questions. Both raters see the same record lines and mark whether answer A and answer B say each line. Not in the answer is a real mark. Severity on a miss is optional. The arm key stays offline. |
| Pairs | http://127.0.0.1:8765/rate.html | Done. Both annotators finished 40 blind pairs. Open only to review. |
| Severity | http://127.0.0.1:8765/severity.html | Needed now. Annotator 1 labeled all 100 triples. Annotator 2 has not started. |
| Conflicts | http://127.0.0.1:8765/adjudicate.html | After a second severity pass exists. Answer-pair conflicts are already resolved. |
| Status | http://127.0.0.1:8765/status.html | Counts on disk |

## Still needed

1. Annotator 2 labels the 100 severity triples: catastrophic, hazardous, major, minor, or none. No prior class is shown. The lexicon key `severity_expert_n100_key.json` stays offline.
2. E4B disagreements are ready at http://127.0.0.1:8765/e4b.html. Seventeen blind pairs, KEO versus length-matched chunks, on questions where the anchored Haiku and Sonnet scores prefer opposite arms. Votes are `../ratings/e4b_pref_votes_annotator{1,2}.json`. The key `e4b_disagreement_key.json` stays offline. The Phi-4 disagreement sheet is a different set.
3. Omissions are at http://127.0.0.1:8765/omission.html. Twenty questions, same lines for both raters. A question counts only when every line is marked for A and B and both extra-warning questions are answered. Votes are `../ratings/omission_votes_annotator{1,2,3}.json`. The key `expert_omission_key.json` stays offline. Do not fill a line from general knowledge, and do not copy a mark from the old yes/fix/no file.

## Answer pairs (finished)

Primaries chose Prefer A, Prefer B, or Neither. Sides were randomized and system names were hidden. The two annotators set the final labels together: 23 graph, 4 chunk, 13 neither. Consensus is `../ratings/human_pref_consensus.json`. Do not give annotators `answer_calibration_n40_key.json`.

## Severity

1. Annotator 2 opens **Severity** and labels each triple.
2. Class disagreements, once a second pass exists, go to the adjudicator queue on that page.
3. Consensus is written to `severity_consensus.json`. Primary votes are also mirrored into `severity_expert_n100.json`.

## Outputs

- Pairs: `../ratings/human_pref_votes_annotator{1,2,3}.json`, `human_pref_labels.csv`, `human_pref_consensus.json`
- Severity: `../ratings/severity_votes_annotator{1,2,3}.json`, `severity_labels.csv`, `severity_consensus.json`
