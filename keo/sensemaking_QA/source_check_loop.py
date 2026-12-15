#!/usr/bin/env python3
"""Run run_grounded_cards.py until every job is done, waiting out quota windows.

On a quota stop the CLI prints "resets 5:30pm (America/Indianapolis)". This
sleeps until two minutes after that time and runs again. Saved scores are
kept between runs, so each pass starts where the last one stopped.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
PYTHON = sys.executable
RESET = re.compile(r"resets\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)\s*\(([^)]+)\)", re.I)


def seconds_until_reset(text: str) -> float | None:
    match = RESET.search(text)
    if not match:
        return None
    hour, minute, half, zone = match.groups()
    hour = int(hour) % 12 + (12 if half.lower() == "pm" else 0)
    tz = ZoneInfo(zone.strip())
    now = datetime.now(tz)
    target = now.replace(hour=hour, minute=int(minute or 0), second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return (target - now).total_seconds() + 120


def main() -> None:
    start_at = os.getenv("START_AT")
    if start_at:
        wait = seconds_until_reset(f"resets {start_at}")
        if wait:
            print(f"waiting {wait / 60:.0f} min for {start_at}", flush=True)
            time.sleep(wait)
    for attempt in range(1, 40):
        print(f"--- pass {attempt} at {datetime.now():%Y-%m-%d %H:%M} ---", flush=True)
        proc = subprocess.run(
            [PYTHON, "run_grounded_cards.py"],
            cwd=HERE,
            capture_output=True,
            text=True,
        )
        lines = [
            line for line in (proc.stdout + proc.stderr).splitlines()
            if line.startswith(("===", "ALL_JOBS_DONE")) or " scored=" in line or "limit" in line
        ]
        print("\n".join(lines), flush=True)
        if "ALL_JOBS_DONE" in proc.stdout:
            rebuild = subprocess.run(
                [PYTHON, "human_source_check.py", "build"], cwd=HERE, capture_output=True, text=True
            )
            print(rebuild.stdout + rebuild.stderr, flush=True)
            print("done", flush=True)
            return
        wait = seconds_until_reset(proc.stdout + proc.stderr)
        if wait is None:
            wait = 600
            print("no reset time found; retrying in 10 min", flush=True)
        else:
            print(f"quota stop; sleeping {wait / 60:.0f} min", flush=True)
        time.sleep(wait)
    print("gave up after 39 passes", flush=True)


if __name__ == "__main__":
    main()
