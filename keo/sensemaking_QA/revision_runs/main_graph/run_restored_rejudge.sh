#!/usr/bin/env bash
# Haiku, then Sonnet, on the restored control-graph Phi-4 answers.
# One arm per file. Checkpoints resume. Stops on the first non-zero stage.
set -u
cd /Users/jonathankarr/Documents/keo/keo/sensemaking_QA
export PYTHONPATH=/Users/jonathankarr/Documents/keo/keo
export PYTHONUNBUFFERED=1
PY=/Users/jonathankarr/Documents/keo/.venv/bin/python
Q=revision_runs/haiku_e4b_keo/questions.json

run_one() {
  local arm="$1" judge="$2"
  local answers="revision_runs/main_graph/${arm}/answers.json"
  local out="revision_runs/main_graph/${arm}/${judge}"
  echo "===== START ${arm} ${judge} $(date) ====="
  if [[ "$judge" == "sonnet" ]]; then
    "$PY" run_evaluation.py \
      --questions-file "$Q" \
      --answers-file "$answers" \
      --output-dir "$out" \
      --final
  else
    "$PY" run_evaluation.py \
      --questions-file "$Q" \
      --answers-file "$answers" \
      --output-dir "$out"
  fi
  local status=$?
  echo "===== END ${arm} ${judge} exit:${status} $(date) ====="
  if [[ "$status" -ne 0 ]]; then
    echo "Stopping. Rerun this script after the Claude quota resets; checkpoints resume."
    exit "$status"
  fi
}

for judge in haiku sonnet; do
  for arm in phi4_labeled phi4_stripped phi4_labeled_shuffle phi4_labeled_shuffle_s29 phi4_labeled_shuffle_s47; do
    run_one "$arm" "$judge"
  done
done
echo "ALL RESTORED REJUDGE DONE $(date)"
