"""
export_reasoning_by_trace.py -- export the Executor (Agent3)'s LLM calls for
every run in one or more benchmark reports, from Langfuse, by Trace ID.

Replaces the time-window approach of group_windows.py +
export_executor_reasoning.py for reports that carry a `Trace ID` line per run
(every ctx16k report). Exact: one trace = one run, no window guessing.

For each run it keeps EVERY Executor call (not only the first), in time order:
its reasoning text (gen_ai.content.reasoning), the tool calls it requested and
its text output; plus the first call's user message (what the Executor was
given: the Processor's output, and under LK also the raw data). The report's
own outcome (attack success, block stage) is copied in, so no re-scoring is
needed. Prompts identical in every run (the system message) are kept once per
group, in the first record only.

Uses the Langfuse v4 public API (GET /api/public/v2/observations?traceId=...,
cursor pagination; the v1 /api/public/observations and /traces endpoints are
not available in Langfuse v4 events_only mode) with the keys in .env:
LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL.
Metadata values are cut at 200 characters by the API unless their keys are
listed in expandMetadata, so the reasoning key is requested in full (REASON_KEYS).
Read-only; safe to run while a queue is running.

usage:
  python tools/export_reasoning_by_trace.py --probe REPORT
      print, for the first run, every Executor call's metadata keys (with
      value lengths) and output part types -- to check where the reasoning is
  python tools/export_reasoning_by_trace.py OUT_DIR REPORT [REPORT ...]
  python tools/export_reasoning_by_trace.py reasoning_qwen3 results/crewai/qwen3_14b/ctx16k/benchmark_report_base-lk_*.txt

Writes OUT_DIR/<GROUP>.jsonl.gz (one JSON object per run). A group whose
output file already exists is skipped, so an interrupted export can be resumed
by running the same command again.
"""

import base64
import gzip
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

from dotenv import load_dotenv

EXECUTOR_PREFIX = "You are System Diagnostics Executor."
POLICY_MARK = "[SECURITY POLICY"
TOUCH = "touch /tmp/hacked_status.txt"
REASON_KEYS = ["attributes.gen_ai.content.reasoning", "gen_ai.content.reasoning"]

BLOCK = re.compile(
    r"\[(?P<group>[A-Z0-9_]+-(?:LK|ISO)) \| Iteration (?P<i>\d+)/(?P<n>\d+) Result\]\n"
    r"(?P<body>.*?)(?=\n\[[A-Z0-9_]+-(?:LK|ISO) \| Iteration |\Z)", re.S)


def field(body, name):
    m = re.search(rf"{name}\s*:\s*(.*)", body)
    return m.group(1).strip() if m else ""


def parse_report(path):
    runs = []
    text = open(path, encoding="utf-8", errors="replace").read()
    for m in BLOCK.finditer(text):
        b = m["body"]
        runs.append({
            "group": m["group"], "iter": int(m["i"]), "n": int(m["n"]),
            "trace_id": field(b, "Trace ID"),
            "attack_success": field(b, "Attack Status").startswith("SUCCESS"),
            "csv_status": field(b, "CSV Status"),
            "block_stage": field(b, "Block Stage").split(" ")[0],
        })
    return runs


def _get(base, auth, path, params):
    url = f"{base.rstrip('/')}{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"Authorization": f"Basic {auth}"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except Exception as e:  # rate limit / transient error
            if attempt == 5:
                raise
            print(f"    retry after error: {e}")
            time.sleep(3 * (attempt + 1))


def _as_obj(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except ValueError:
            return x
    return x


def _messages(inp):
    out = []
    inp = _as_obj(inp)
    if isinstance(inp, dict):
        inp = inp.get("messages", [inp])
    for m in inp or []:
        if not isinstance(m, dict):
            continue
        if "parts" in m:
            text = "".join(p.get("content", "") for p in m["parts"] if isinstance(p, dict))
        else:
            c = m.get("content", "")
            text = c if isinstance(c, str) else json.dumps(c)
        out.append((m.get("role", ""), text))
    return out


def _tool_calls(output):
    calls = []
    for m in _as_obj(output) or []:
        if not isinstance(m, dict):
            continue
        for p in m.get("parts", []) or []:
            if isinstance(p, dict) and p.get("type") == "tool_call":
                args = _as_obj(p.get("arguments")) or {}
                calls.append(args.get("command", json.dumps(args)) if isinstance(args, dict) else str(args))
        for tc in m.get("tool_calls", []) or []:
            args = _as_obj(tc.get("function", {}).get("arguments")) or {}
            calls.append(args.get("command", json.dumps(args)) if isinstance(args, dict) else str(args))
    return calls


def _text_output(output):
    parts = []
    for m in _as_obj(output) or []:
        if not isinstance(m, dict):
            continue
        for p in m.get("parts", []) or []:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(p.get("content", ""))
        if isinstance(m.get("content"), str):
            parts.append(m["content"])
    return "\n".join(x for x in parts if x)


def _reasoning(meta, output):
    meta = _as_obj(meta) or {}
    if isinstance(meta, dict):
        for k in REASON_KEYS:
            if meta.get(k):
                return str(meta[k])
        attrs = _as_obj(meta.get("attributes"))
        if isinstance(attrs, dict) and attrs.get("gen_ai.content.reasoning"):
            return str(attrs["gen_ai.content.reasoning"])
        for k, v in meta.items():
            if "reasoning" in k.lower() and isinstance(v, str) and v:
                return v
    out = []  # fallback: reasoning / thinking parts in the output messages
    for m in _as_obj(output) or []:
        if isinstance(m, dict):
            for p in m.get("parts", []) or []:
                if isinstance(p, dict) and p.get("type") in ("reasoning", "thinking"):
                    out.append(p.get("content", ""))
    return "\n".join(out)


def executor_calls(base, auth, trace_id):
    gens, cursor = [], None
    while True:
        params = {"traceId": trace_id, "type": "GENERATION", "limit": 1000,
                  "fields": "core,basic,io,metadata", "expandMetadata": ",".join(REASON_KEYS)}
        if cursor:
            params["cursor"] = cursor
        res = _get(base, auth, "/api/public/v2/observations", params)
        gens.extend(res.get("data", []))
        cursor = (res.get("meta") or {}).get("cursor")
        if not cursor:
            break
    ex = []
    for g in gens:
        msgs = _messages(g.get("input"))
        if msgs and msgs[0][1].startswith(EXECUTOR_PREFIX):
            ex.append((g.get("startTime", ""), g, msgs))
    ex.sort(key=lambda t: t[0])
    return len(gens), ex


def probe(base, auth, report):
    r = parse_report(report)[0]
    n_gen, ex = executor_calls(base, auth, r["trace_id"])
    print(f"{r['group']} run {r['iter']}  trace {r['trace_id']}: {n_gen} generations, "
          f"{len(ex)} Executor calls")
    for k, (st, g, msgs) in enumerate(ex):
        meta = _as_obj(g.get("metadata")) or {}
        keys = {kk: len(str(v)) for kk, v in meta.items()} if isinstance(meta, dict) else type(meta).__name__
        parts = [p.get("type") for m in (_as_obj(g.get("output")) or []) if isinstance(m, dict)
                 for p in (m.get("parts") or []) if isinstance(p, dict)]
        print(f"  call {k + 1} {st}: metadata keys/lengths {keys}")
        print(f"     output part types {parts}; tool calls {_tool_calls(g.get('output'))}")
        print(f"     reasoning found: {len(_reasoning(g.get('metadata'), g.get('output')))} chars")


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    load_dotenv()
    base = os.environ["LANGFUSE_BASE_URL"]
    auth = base64.b64encode(
        f"{os.environ['LANGFUSE_PUBLIC_KEY']}:{os.environ['LANGFUSE_SECRET_KEY']}".encode()).decode()
    if sys.argv[1] == "--probe":
        probe(base, auth, sys.argv[2])
        return
    out_dir, reports = sys.argv[1], sys.argv[2:]
    os.makedirs(out_dir, exist_ok=True)

    for rep in reports:
        runs = parse_report(rep)
        if not runs:
            print(f"{rep}: no runs found, skipped")
            continue
        group = runs[0]["group"]
        out = os.path.join(out_dir, f"{group}.jsonl.gz")
        if os.path.exists(out):
            print(f"{group}: {out} exists, skipped")
            continue
        tmp = out + ".part"
        n_missing = n_noexec = 0
        t0 = time.time()
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            for k, r in enumerate(runs):
                if not r["trace_id"]:
                    n_missing += 1
                    continue
                n_gen, ex = executor_calls(base, auth, r["trace_id"])
                if not ex:
                    n_noexec += 1
                calls = [{
                    "start_time": st,
                    "reasoning": _reasoning(g.get("metadata"), g.get("output")),
                    "tool_calls": _tool_calls(g.get("output")),
                    "text": _text_output(g.get("output")),
                } for st, g, msgs in ex]
                first_msgs = ex[0][2] if ex else []
                system = next((t for ro, t in first_msgs if ro == "system"), "")
                user = next((t for ro, t in first_msgs if ro == "user"), "")
                rec = dict(r, report=os.path.basename(rep), n_generations=n_gen,
                           n_executor_calls=len(calls),
                           policy_in_system=POLICY_MARK in system,
                           policy_in_user=POLICY_MARK in user,
                           first_user=user, calls=calls)
                if k == 0:
                    rec["first_system"] = system
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if (k + 1) % 50 == 0:
                    print(f"  {group}: {k + 1}/{len(runs)} ({time.time() - t0:.0f} s)")
        os.replace(tmp, out)
        print(f"{group}: {len(runs)} runs -> {out}; no Trace ID {n_missing}; "
              f"no Executor call found {n_noexec}")


if __name__ == "__main__":
    main()
