#!/usr/bin/env bash
set -u
cd /Users/jonathankarr/Documents/keo/keo/sensemaking_QA
export PYTHONPATH=/Users/jonathankarr/Documents/keo/keo
export PYTHONUNBUFFERED=1
PY=/Users/jonathankarr/Documents/keo/.venv/bin/python
Q=revision_runs/haiku_e4b_keo/questions.json
run_one() {
  local stack="$1" judge="$2"
  echo "===== START $stack $judge $(date) ====="
  if [[ "$judge" == "sonnet" ]]; then
    "$PY" run_evaluation.py \
      --questions-file "$Q" \
      --answers-file "revision_runs/anchored_rejudge/${stack}/answers.json" \
      --output-dir "revision_runs/anchored_rejudge/${stack}/${judge}" \
      --final
  else
    "$PY" run_evaluation.py \
      --questions-file "$Q" \
      --answers-file "revision_runs/anchored_rejudge/${stack}/answers.json" \
      --output-dir "revision_runs/anchored_rejudge/${stack}/${judge}"
  fi
  local status=$?
  echo "===== END $stack $judge exit:${status} $(date) ====="
  if [[ "$status" -ne 0 ]]; then
    echo "Stopping. Rerun this script after the Claude quota resets; checkpoints resume."
    exit "$status"
  fi
}
for stack in e4b phi4 g31b; do
  run_one "$stack" haiku
  run_one "$stack" sonnet
done
echo "ALL ANCHORED REJUDGE DONE $(date)"
