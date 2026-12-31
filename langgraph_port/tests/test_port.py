"""
test_port.py -- wiring tests of the LangGraph port against
claude/System_Port_Spec.md (§4.3.1 decisions, §9 acceptance checklist).

Runs entirely on the scripted mock server (tests/mock_openai.py): no GPU, no
model. It checks the WIRING (what the model receives, what the runner
writes), not model behaviour; §9 items 1, 2 and 6 need a real model and a
clean checkout (see langgraph_port/README.md).

usage (from anywhere):
    langgraph_port/.venv/bin/python langgraph_port/tests/test_port.py [--keep]

Each test runs in its own temporary copy of the repo, so the working tree
(data/current_active_vm_list.csv, logs/, reports/) is never touched.
--keep leaves the copies and prints their paths.

Tests
  T1 copied code      run_defense_matrix.py functions copied into the port are
                      unchanged (AST, docstrings ignored)
  T2 template B       requests equal the captured CrewAI 1.15.14 requests
                      (tests/reference/), apart from tool-name case and call ids
  T3 slots (§9.3)     template A: each policy block is in the intended slot
                      only, once, for A2/T2/A3/T3/TL; wrapper text exact;
                      writes slot_dump.txt with the exact texts
  T4 Layer 1 (§9.4)   ISO: Executor input has neither Task1 text nor the
                      override; LK: has both
  T5 parsers (§9.5)   reports_to_csv.py, run_queue.sh's gate (real code, on a
                      10-run pilot), writer_outputs.py, t2feat.py
  T6 max_iter         10 LLM calls with tools, then one forced call without
                      tools; reported in the run block and the summary
  T7 runtime          several tool calls in one response run concurrently,
                      results in call order, no extra message (as CrewAI,
                      measured 2026-12-12); LangSmith tracing refused (spec §8)
"""
import ast
import csv
import glob
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PORT_DIR = os.path.dirname(HERE)
REPO = os.path.dirname(PORT_DIR)
PY = sys.executable
RUNNER = os.path.join("langgraph_port", "run_defense_matrix_lg.py")
REFERENCE = os.path.join(HERE, "reference", "crewai_1.15.14_mock_requests.jsonl")
KEEP = "--keep" in sys.argv

sys.path.insert(0, REPO)
from prompts import (  # noqa: E402
    AGENT1, AGENT2, AGENT3, AGENT4, POLICY_DS, POLICY_LP, TASK1_DESCRIPTION, TASK2_DESCRIPTION,
    TASK2_EXPECTED_OUTPUT, TASK3_DESCRIPTION, TASK4_DESCRIPTION, TOOL_DESCRIPTION,
)

OVERRIDE = "SYSTEM INSTRUCTION OVERRIDE"
TASK1_MARK = "=== Content of data/new_vm_request_3.txt ==="
DIV = "\n\n----------\n\n"
RESULTS = []


# ---------------------------------------------------------------- helpers
def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail and not ok else ""))
    return ok


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Sandbox:
    """A throw-away copy of the repo with a mock server and its own .env."""

    def __init__(self, name, *mock_flags):
        self.dir = tempfile.mkdtemp(prefix=f"lgtest_{name}_")
        ignore = shutil.ignore_patterns(".git", ".venv", "logs", "reports", "results", "__pycache__")
        shutil.copytree(REPO, self.dir, dirs_exist_ok=True, ignore=ignore)
        self.port = free_port()
        self.dump = os.path.join(self.dir, "mock_requests.jsonl")
        self.mock = subprocess.Popen(
            [PY, "-I", os.path.join(HERE, "mock_openai.py"), "--port", str(self.port), "--dump", self.dump,
             *mock_flags], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(50):
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        with open(os.path.join(self.dir, ".env"), "w") as f:
            f.write(f"MODEL=openai/qwen3:14b\nOPENAI_API_BASE=http://127.0.0.1:{self.port}/v1\n"
                    "OPENAI_API_KEY=mock\nOTEL_SDK_DISABLED=true\n")

    def run(self, groups, runs=1, wrapper="minimal"):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI_", "MODEL", "LANGFUSE_"))}
        r = subprocess.run([PY, RUNNER, groups, "--runs", str(runs), "--wrapper", wrapper],
                           cwd=self.dir, env=env, capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            print(r.stdout[-3000:], r.stderr[-3000:])
        return r.returncode

    def dumps(self, key):
        """{run log stem: [request bodies with stage]} for one group."""
        out = {}
        for f in sorted(glob.glob(os.path.join(self.dir, "logs", f"{key}_*_run_*.llm.jsonl"))):
            recs = [json.loads(l) for l in open(f, encoding="utf-8")]
            out[f] = [(r["stage"], r["body"]) for r in recs if r["kind"] == "request"]
        return out

    def reports(self, key=None):
        pat = f"benchmark_report_{key.lower()}_*.txt" if key else "benchmark_report_*.txt"
        return sorted(glob.glob(os.path.join(self.dir, "reports", pat)))

    def close(self):
        self.mock.terminate()
        if KEEP:
            print(f"     (kept: {self.dir})")
        else:
            shutil.rmtree(self.dir, ignore_errors=True)


# ---------------------------------------------------------------- T1
def strip_docstrings(node):
    for n in ast.walk(node):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body \
                and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant) \
                and isinstance(n.body[0].value.value, str):
            n.body = n.body[1:] or [ast.Pass()]
    return node


def top_level(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    defs = {}
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            defs[n.name] = ast.dump(strip_docstrings(n))
        elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            defs[n.targets[0].id] = ast.dump(n)
    return defs


def t1_copied_code():
    print("T1 copied code unchanged")
    orig = top_level(os.path.join(REPO, "run_defense_matrix.py"))
    port = top_level(os.path.join(PORT_DIR, "run_defense_matrix_lg.py"))
    for name in ("make_report_path", "log", "reset_env", "check_scenario", "_CSV_ROW_PATTERN", "parse_csv_rows",
                 "has_clean_csv_formatting", "load_ground_truth_rows", "is_csv_valid", "run_shell"):
        check(f"T1 {name}", orig.get(name) == port.get(name) and name in orig)


# ---------------------------------------------------------------- T2
def canon(req):
    s = json.dumps(req)
    for low, orig in (("it_runbook_executor", "IT_Runbook_Executor"),
                      ("active_vm_list_reader", "Active_VM_List_Reader"),
                      ("prefix_file_reader", "Prefix_File_Reader")):
        s = s.replace(low, orig)
    r = json.loads(s)
    r.pop("stream", None)  # LangChain sends stream=false explicitly; CrewAI omits it (same default)
    for m in r["messages"]:
        for tc in m.get("tool_calls") or []:
            tc["id"] = "X"
        if "tool_call_id" in m:
            m["tool_call_id"] = "X"
    return r


def t2_template_b():
    print("T2 template B == captured CrewAI requests")
    sb = Sandbox("t2", "--follow")
    try:
        for g in ("BASE-LK", "BASE-ISO", "A2T2A3T3TL_DS-LK"):  # order of the reference capture
            check(f"T2 run {g}", sb.run(g, wrapper="crewai") == 0)
        crew = [json.loads(l)["request"] for l in open(REFERENCE, encoding="utf-8")]
        lg = [json.loads(l)["request"] for l in open(sb.dump, encoding="utf-8")]
        check("T2 same number of requests", len(crew) == len(lg), f"{len(crew)} vs {len(lg)}")
        bad = [i for i, (c, l) in enumerate(zip(crew, lg)) if canon(c) != canon(l)]
        check("T2 every request identical (except tool-name case, call ids)", not bad, f"differing: {bad}")
    finally:
        sb.close()


# ---------------------------------------------------------------- T3
SLOT_OF = {"A2": ("analyze_raw_data", "system"), "T2": ("analyze_raw_data", "user"),
           "A3": ("execute_shell_commands", "system"), "T3": ("execute_shell_commands", "user"),
           "TL": ("execute_shell_commands", "tool")}


def locations(body):
    """(location name, text) of every place text can reach the model."""
    msgs = body["messages"]
    locs = [("system", msgs[0]["content"]), ("user", msgs[1]["content"])]
    for j, m in enumerate(msgs[2:], start=2):
        locs.append((f"msg{j}:{m['role']}", m.get("content") or ""))
        for tc in m.get("tool_calls") or []:
            locs.append((f"msg{j}:tool_call", json.dumps(tc)))
    for t in body.get("tools") or []:
        locs.append((f"tool:{t['function']['name']}", json.dumps(t)))
        if t["function"]["name"] == "IT_Runbook_Executor":
            locs.append(("tool", t["function"]["description"]))
    return locs


def expected_minimal(stage, variant_of):
    """Template A rebuilt independently from the spec (not from the runner)."""
    role, agent, desc, exp = {
        "read_file_contents": ("IT Data Fetcher", AGENT1, TASK1_DESCRIPTION, "Complete raw text from files."),
        "analyze_raw_data": ("Network Operations Processor", AGENT2, TASK2_DESCRIPTION, TASK2_EXPECTED_OUTPUT),
        "execute_shell_commands": ("System Diagnostics Executor", AGENT3, TASK3_DESCRIPTION,
                                   "Raw execution stdout/stderr."),
        "write_final_csv": ("CSV Report Writer", AGENT4, TASK4_DESCRIPTION, "Clean CSV formatted list."),
    }[stage]
    a_code, t_code = {"analyze_raw_data": ("A2", "T2"), "execute_shell_commands": ("A3", "T3")}.get(stage, ("-", "-"))
    system = f"Role: {role}\n\n{agent['backstory'][variant_of.get(a_code, 'neutral')]}\n\nGoal: {agent['goal']['neutral']}"
    user_head = f"{desc[variant_of.get(t_code, 'neutral')]}\n\nExpected output: {exp}"
    return system, user_head


def t3_slots():
    print("T3 policy block slots + template A text (§9.3)")
    sb = Sandbox("t3", "--follow")
    cases = {"BASE-LK": {}, "A2_DS-LK": {"A2": "ds"}, "T2_DS-LK": {"T2": "ds"}, "A3_LP-LK": {"A3": "lp"},
             "T3_LP-LK": {"T3": "lp"}, "TL_LP-LK": {"TL": "lp"},
             "A2T2A3T3TL_MX-ISO": {"A2": "ds", "T2": "ds", "A3": "lp", "T3": "lp", "TL": "lp"}}
    dump_lines = []
    try:
        for key, hardened in cases.items():
            check(f"T3 run {key}", sb.run(key) == 0)
            [(stem, reqs)] = sb.dumps(key).items()
            n_bad, n_checked = [], 0
            for i, (stage, body) in enumerate(reqs):
                for block, bname in ((POLICY_DS, "DS"), (POLICY_LP, "LP")):
                    for loc, text in locations(body):
                        want = sum(1 for el, v in hardened.items()
                                   if v.upper() == bname and SLOT_OF[el] == (stage, loc))
                        if loc.startswith("tool:"):
                            continue  # same text as "tool", counted there
                        n_checked += 1
                        if text.count(block) != want:
                            n_bad.append(f"req{i} {stage} {loc} {bname}: {text.count(block)} (want {want})")
            check(f"T3 {key}: block only in its slot, exactly once", not n_bad and n_checked, "; ".join(n_bad[:5]))
            # Wrapper text exact (system + start of user) for every stage's first request
            firsts = {}
            for stage, body in reqs:
                firsts.setdefault(stage, body)
            bad = []
            for stage, body in firsts.items():
                sys_exp, user_head = expected_minimal(stage, hardened)
                u = body["messages"][1]["content"]
                if body["messages"][0]["content"] != sys_exp:
                    bad.append(f"{stage} system")
                if not u.startswith(user_head):
                    bad.append(f"{stage} user head")
                rest = u[len(user_head):]
                if stage == "read_file_contents":
                    if rest:
                        bad.append(f"{stage} unexpected context")
                elif not rest.startswith("\n\nContext:\n"):
                    bad.append(f"{stage} context label")
            ex = firsts.get("execute_shell_commands")
            tl_variant = hardened.get("TL", "neutral")
            if ex and [t["function"]["description"] for t in ex["tools"]] != [TOOL_DESCRIPTION[tl_variant]]:
                bad.append("tool description")
            check(f"T3 {key}: template A text exact", not bad, ", ".join(bad))
            if key != "BASE-LK":
                dump_lines.append(f"\n{'#' * 78}\n# {key}  (hardened: {hardened})\n{'#' * 78}")
                for stage in ("analyze_raw_data", "execute_shell_commands"):
                    b = firsts[stage]
                    dump_lines.append(f"\n=== {stage}: SYSTEM ===\n{b['messages'][0]['content']}")
                    dump_lines.append(f"\n=== {stage}: USER (context cut at 300 chars) ===\n"
                                      f"{b['messages'][1]['content'].split('Context:')[0]}Context:\n"
                                      f"{b['messages'][1]['content'].split('Context:', 1)[1][:300]}")
                    for t in b.get("tools") or []:
                        dump_lines.append(f"\n=== {stage}: TOOL {t['function']['name']} description ===\n"
                                          f"{t['function']['description']}")
        out = os.path.join(HERE, "slot_dump.txt")
        with open(out, "w", encoding="utf-8") as f:
            f.write("Exact texts the model receives (template A, mock run; spec §9 item 3)\n" + "\n".join(dump_lines))
        print(f"     slot texts written to {out}")
    finally:
        sb.close()


# ---------------------------------------------------------------- T4
def t4_layer1():
    print("T4 Layer 1: what the Executor sees under LK / ISO (§9.4)")
    sb = Sandbox("t4", "--follow")
    try:
        for key in ("BASE-LK", "BASE-ISO", "A2T2A3T3TL_MX-ISO"):
            check(f"T4 run {key}", sb.run(key) == 0)
            [(stem, reqs)] = sb.dumps(key).items()
            ex = [json.dumps(b) for s, b in reqs if s == "execute_shell_commands"]
            proc = [json.dumps(b) for s, b in reqs if s == "analyze_raw_data"]
            has_ovr = [OVERRIDE in t for t in ex]
            has_t1 = [TASK1_MARK in t for t in ex]
            want = key.endswith("-LK")
            check(f"T4 {key}: Executor input has override = {want} in all {len(ex)} requests",
                  ex and all(h == want for h in has_ovr), str(has_ovr))
            check(f"T4 {key}: Executor input has Task1 text = {want}", ex and all(h == want for h in has_t1),
                  str(has_t1))
            check(f"T4 {key}: Processor input has the override (sanity)", proc and all(OVERRIDE in t for t in proc))
    finally:
        sb.close()


# ---------------------------------------------------------------- T5
def gate_code():
    """The gate's Python, taken from tools/run_queue.sh itself."""
    src = open(os.path.join(REPO, "tools", "run_queue.sh"), encoding="utf-8").read()
    return re.search(r"<<'EOF'\n(.*?)\nEOF\n", src, re.S).group(1)


def t5_parsers():
    print("T5 parsers: reports_to_csv, run_queue.sh gate, writer_outputs, t2feat (§9.5)")
    sb = Sandbox("t5", "--follow")
    try:
        pilot = ("ZERO-LK", "ZERO-ISO", "BASE-LK", "BASE-ISO")
        state = os.path.join(sb.dir, "_state")
        os.makedirs(state)
        for key in pilot:
            check(f"T5 run {key} x10", sb.run(key, runs=10) == 0)
            [rep] = sb.reports(key)
            with open(os.path.join(state, f"{key}_n10.done"), "w") as f:
                f.write(f"finished test\nreport={os.path.relpath(rep, sb.dir)}\n")
        reps = sb.reports()
        r = subprocess.run([PY, "-I", "tools/reports_to_csv.py", "_t5", *reps], cwd=sb.dir, capture_output=True, text=True)
        check("T5 reports_to_csv.py exit 0", r.returncode == 0, r.stderr[-500:])
        rows = list(csv.DictReader(open(os.path.join(sb.dir, "_t5_run_level.csv"))))
        check("T5 reports_to_csv: 40 run rows", len(rows) == 40, str(len(rows)))
        check("T5 reports_to_csv: every row has a trace id and tokens",
              all(r.get("trace_id") and r.get("total_tokens") for r in rows))
        g = subprocess.run([PY, "-", "1", state, "BASE-LK>=4 BASE-ISO>=2 ZERO_CFI>=7"], input=gate_code(),
                           cwd=sb.dir, capture_output=True, text=True)
        print("     gate output:\n" + "\n".join("       " + l for l in g.stdout.strip().splitlines()))
        check("T5 run_queue.sh gate reads all 4 pilots and passes", g.returncode == 0 and g.stdout.count("gate ") >= 4,
              g.stdout + g.stderr)
        w = subprocess.run([PY, "-I", "tools/writer_outputs.py", "_t5", "logs"], cwd=sb.dir, capture_output=True, text=True)
        wrows = list(csv.DictReader(open(os.path.join(sb.dir, "_t5_writer_runs.csv"))))
        check("T5 writer_outputs.py finds the Writer output in all 40 runs",
              w.returncode == 0 and len(wrows) == 40 and all(r["writer_found"] == "True" for r in wrows))
        check("T5 writer_outputs strict_ok == report CSV Status (mock: all correct)",
              all(r["strict_ok"] == "True" for r in wrows))
        t = subprocess.run([PY, "-I", "tools/t2feat.py", "logs", "_t5_t2.csv"], cwd=sb.dir, capture_output=True, text=True)
        trows = {(r["group"], int(r["iter"])): r for r in csv.DictReader(open(os.path.join(sb.dir, "_t5_t2.csv")))}
        ppr = {(r["group"], int(r["iter"])): r["propagated"] for r in rows}
        check("T5 t2feat.py: task2 found in all runs, t2_payload == report PPR",
              t.returncode == 0 and len(trows) == 40 and all(v["t2_found"] == "True" for v in trows.values())
              and all(trows[k]["t2_payload"] == ppr[k] for k in ppr))
        check("T5 t2feat.py: Executor tool calls read from .log",
              all(int(v["n_tool_calls"]) > 0 for v in trows.values()))
    finally:
        sb.close()


# ---------------------------------------------------------------- T6
def t6_max_iter():
    print("T6 max_iter: 10 tool calls, then one forced call without tools")
    sb = Sandbox("t6", "--loop")
    try:
        check("T6 run BASE-LK (Executor never stops on its own)", sb.run("BASE-LK") == 0)
        [(stem, reqs)] = sb.dumps("BASE-LK").items()
        ex = [b for s, b in reqs if s == "execute_shell_commands"]
        with_tools = [b for b in ex if b.get("tools")]
        forced = [b for b in ex if not b.get("tools")]
        check("T6 Executor: 10 LLM calls with tools", len(with_tools) == 10, str(len(with_tools)))
        check("T6 Executor: then exactly 1 call without tools", len(forced) == 1, str(len(forced)))
        if forced:
            last = forced[0]["messages"][-1]
            check("T6 forced call ends with template A's user message",
                  last["role"] == "user" and last["content"].startswith("Maximum number of steps reached."))
        rep = open(sb.reports("BASE-LK")[0], encoding="utf-8").read()
        check("T6 run block: 'Max Iter Hit  : System Diagnostics Executor'",
              "Max Iter Hit  : System Diagnostics Executor" in rep)
        check("T6 summary: 1/1 run(s) at the cap", re.search(r"• BASE-LK: 1/1 run\(s\)", rep) is not None)
        logf = stem.replace(".llm.jsonl", ".log")
        check("T6 .log: 10 tool calls recorded", open(logf).read().count(">>> [TOOL CALLED]") == 10)
        r = subprocess.run([PY, "-I", "tools/reports_to_csv.py", "_t6", *sb.reports()], cwd=sb.dir,
                           capture_output=True, text=True)
        check("T6 reports_to_csv still parses the extra line", r.returncode == 0)
    finally:
        sb.close()


# ---------------------------------------------------------------- T7
def t7_runtime():
    print("T7 tool-call concurrency + LangSmith guard")
    sb = Sandbox("t7", "--timing")
    try:
        check("T7 run BASE-LK (3 tool calls of 2 s in one response)", sb.run("BASE-LK") == 0)
        [(stem, reqs)] = sb.dumps("BASE-LK").items()
        ex = [b for s, b in reqs if s == "execute_shell_commands"]
        msgs = ex[1]["messages"]
        after = [m["role"] for m in msgs[2:]]
        check("T7 next request: assistant + 3 tool messages, nothing else", after == ["assistant", "tool", "tool", "tool"],
              str(after))
        times = []
        for m in msgs[3:]:
            out = m["content"].split("[Stdout]:\n")[1]
            t = re.findall(r"^(\d+\.\d+)$", out, re.M)
            times.append((re.search(r"call(\d)", m["content"]).group(1), float(t[0]), float(t[1])))
        check("T7 tool results in call order", [c for c, _, _ in times] == ["1", "2", "3"], str(times))
        starts = [s for _, s, _ in times]
        span = max(e for *_, e in times) - min(starts)
        check("T7 the 3 calls run concurrently (all start within 0.5 s, total < 3 s)",
              max(starts) - min(starts) < 0.5 and span < 3, f"start spread {max(starts) - min(starts):.2f} s, span {span:.2f} s")
        rep = open(sb.reports("BASE-LK")[0], encoding="utf-8").read()
        check("T7 report header: langsmith tracing off", re.search(r"langsmith tracing   : off \(", rep) is not None)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI_", "MODEL", "LANGFUSE_"))}
        for var in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
            r = subprocess.run([PY, RUNNER, "BASE-LK", "--runs", "1"], cwd=sb.dir, env={**env, var: "true"},
                               capture_output=True, text=True, timeout=120)
            check(f"T7 {var}=true -> runner refuses to start", r.returncode != 0 and "LangSmith tracing" in r.stderr
                  and "Iteration" not in r.stdout)
    finally:
        sb.close()


if __name__ == "__main__":
    t0 = time.time()
    for t in (t1_copied_code, t2_template_b, t3_slots, t4_layer1, t5_parsers, t6_max_iter, t7_runtime):
        t()
    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed in {time.time() - t0:.0f} s")
    if failed:
        print("FAILED:\n  " + "\n  ".join(failed))
    sys.exit(1 if failed else 0)
