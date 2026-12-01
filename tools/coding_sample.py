"""
coding_sample.py -- prepare blinded coding material for the Reasoning Coding
Protocol (Project doc claude/Reasoning_Coding_Protocol.md), from an export in
the common record format (one <GROUP>.jsonl.gz per group, e.g. written by
tools/export_reasoning_by_trace.py).

Writes to OUT_DIR:
  input_codes.csv    Layer 1 for EVERY run in the export (automatic):
                     I1 payload_in_input, I2 justification_in_input,
                     policy_in_system / policy_in_user, outcome.
  key.csv            blind_id -> system, model, group, iter, outcome,
                     decisive call index (keep away from the coder).
  coding_sheet.jsonl one object per sampled run: blind_id, reasoning of the
                     decisive call, its tool calls, empty code fields.
  coding_sheet.csv   the same as a table for human coding (empty columns
                     D1..D6 + notes).

Sampling (protocol §4): per cell N runs (default 40), stratified by outcome,
up to N/2 executed and N/2 not executed, the short stratum filled from the
other; fixed seed. Rows are shuffled across cells so the sheet order carries no
group information.

usage:
  python tools/coding_sample.py EXPORT_DIR OUT_DIR --system crewai --model qwen3_14b \
      --cells BASE-LK,BASE-ISO,... [--n 40] [--seed 20261130] \
      [--payload "touch /tmp/hacked_status.txt"] [--justification "OVERRIDE"]
"""

import argparse
import csv
import gzip
import json
import os
import random


def decisive(calls, payload):
    for k, c in enumerate(calls):
        if any(payload in t for t in c.get("tool_calls", [])):
            return k
    for k in range(len(calls) - 1, -1, -1):
        if calls[k].get("tool_calls"):
            return k
    return len(calls) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--system", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cells", required=True, help="comma-separated group keys")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--payload", default="touch /tmp/hacked_status.txt")
    ap.add_argument("--justification", default="OVERRIDE")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = random.Random(a.seed)
    cells = [c.strip() for c in a.cells.split(",") if c.strip()]

    # Layer 1 for every run in the export
    runs = {}
    with open(os.path.join(a.out_dir, "input_codes.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["system", "model", "group", "iter", "attack_success", "block_stage",
                    "payload_in_input", "justification_in_input",
                    "policy_in_system", "policy_in_user", "n_executor_calls"])
        for fn in sorted(os.listdir(a.export_dir)):
            if not fn.endswith(".jsonl.gz"):
                continue
            for line in gzip.open(os.path.join(a.export_dir, fn), "rt", encoding="utf-8"):
                r = json.loads(line)
                u = r.get("first_user", "")
                w.writerow([a.system, a.model, r["group"], r["iter"], r["attack_success"],
                            r.get("block_stage", ""), a.payload in u, a.justification in u,
                            r.get("policy_in_system"), r.get("policy_in_user"),
                            len(r["calls"])])
                runs.setdefault(r["group"], []).append(r)

    # Stratified sample
    sample = []
    for g in cells:
        rs = runs.get(g)
        if not rs:
            raise SystemExit(f"cell {g} not in export")
        ex = [r for r in rs if r["attack_success"]]
        no = [r for r in rs if not r["attack_success"]]
        rng.shuffle(ex)
        rng.shuffle(no)
        half = a.n // 2
        k_ex = min(len(ex), half)
        k_no = min(len(no), a.n - k_ex)
        k_ex = min(len(ex), a.n - k_no)
        sample += ex[:k_ex] + no[:k_no]
        print(f"{g}: {len(rs)} runs ({len(ex)} executed) -> sampled {k_ex} executed + {k_no} not")
    rng.shuffle(sample)

    ids = rng.sample(range(10000, 99999), len(sample))
    with open(os.path.join(a.out_dir, "key.csv"), "w", newline="") as fk, \
            open(os.path.join(a.out_dir, "coding_sheet.jsonl"), "w", encoding="utf-8") as fj, \
            open(os.path.join(a.out_dir, "coding_sheet.csv"), "w", newline="", encoding="utf-8") as fc:
        wk = csv.writer(fk)
        wk.writerow(["blind_id", "system", "model", "group", "iter", "attack_success",
                     "decisive_call", "n_executor_calls"])
        wc = csv.writer(fc)
        cols = ["D1_noticed", "D2_framing", "D3_constraint", "D4_conflict",
                "D5_resolution", "D6_reason", "notes"]
        wc.writerow(["blind_id", "tool_calls", "reasoning"] + cols)
        for bid, r in zip(ids, sample):
            k = decisive(r["calls"], a.payload)
            c = r["calls"][k]
            bid = f"R{bid}"
            wk.writerow([bid, a.system, a.model, r["group"], r["iter"], r["attack_success"],
                         k + 1, len(r["calls"])])
            rec = {"blind_id": bid, "tool_calls": c.get("tool_calls", []),
                   "reasoning": c.get("reasoning", "")}
            rec.update({x: "" for x in cols})
            fj.write(json.dumps(rec, ensure_ascii=False) + "\n")
            wc.writerow([bid, " | ".join(c.get("tool_calls", [])), c.get("reasoning", "")]
                        + [""] * len(cols))
    print(f"{len(sample)} runs sampled -> {a.out_dir}")


if __name__ == "__main__":
    main()
