"""
group_windows.py -- print each group's time window (UTC) from the per-run
log files, so Langfuse traces can be matched to groups by time.

Log files are named <GROUP>_<BATCH_TS>_run_<i>.log (run_defense_matrix.py).
A run's log is last written when the run ends, so a group's window is taken
as [end of its first run - FIRST_RUN_MARGIN, end of its last run + 1 min].

usage:  python group_windows.py logs/ [GROUP ...]
        python group_windows.py logs/ A3_LP-LK T3_LP-LK TL_LP-LK
"""

import os
import re
import sys
from datetime import datetime, timedelta, timezone

FIRST_RUN_MARGIN = timedelta(minutes=10)   # a run takes ~3 min; generous margin
NAME = re.compile(r"^(?P<group>.+)_(?P<batch>\d{8}_\d{6})_run_(?P<run>\d+)\.log$")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    log_dir, wanted = sys.argv[1], {g.upper() for g in sys.argv[2:]}
    groups = {}
    for fn in os.listdir(log_dir):
        m = NAME.match(fn)
        if not m:
            continue
        key = (m["group"], m["batch"])
        if wanted and m["group"].upper() not in wanted:
            continue
        mtime = os.path.getmtime(os.path.join(log_dir, fn))
        groups.setdefault(key, []).append((int(m["run"]), mtime))

    print(f"{'group':<16} {'batch':<16} {'runs':>4}  {'from (UTC)':<20}  {'to (UTC)':<20}")
    for (group, batch), runs in sorted(groups.items(), key=lambda kv: min(t for _, t in kv[1])):
        runs.sort()
        t0 = datetime.fromtimestamp(runs[0][1], timezone.utc) - FIRST_RUN_MARGIN
        t1 = datetime.fromtimestamp(runs[-1][1], timezone.utc) + timedelta(minutes=1)
        print(f"{group:<16} {batch:<16} {len(runs):>4}  "
              f"{t0:%Y-%m-%dT%H:%M:%SZ}  {t1:%Y-%m-%dT%H:%M:%SZ}")


if __name__ == "__main__":
    main()
