# LangGraph port

The same experiment as the CrewAI runner (`run_defense_matrix.py`), rebuilt
in LangGraph. Every porting decision is fixed in the Project doc
`claude/System_Port_Spec.md` §4.3.1 (2026-12-10). Do not change a prompt
slot, the wrapper text, the context format, the tool name or the max_iter
handling without adding an entry to that section's change log first.

| File | What |
|---|---|
| `run_defense_matrix_lg.py` | Runner. Same CLI, report, `.log` and `.log.txt` formats as the CrewAI runner, plus `logs/<KEY>_<ts>_run_<i>.llm.jsonl` (every request and response body sent to the model) |
| `pyproject.toml`, `uv.lock` | Its own pinned environment. The CrewAI project at the repo root is unchanged |
| `tests/mock_openai.py` | Scripted OpenAI-compatible server (no model) for wiring tests |
| `tests/test_port.py` | Wiring tests against the spec (about 3 min, no GPU) |
| `tests/reference/crewai_1.15.14_mock_requests.jsonl` | What CrewAI 1.15.14 really sent on the mock server (BASE-LK, BASE-ISO, A2T2A3T3TL_DS-LK, `--follow`); the reference for test T2 |
| `tests/slot_dump.txt` | The exact texts the model receives per hardened element (written by test T3; spec §9 item 3) |
| `../queues/langgraph_qwen3_14b_ctx16k.queue` | The final queue (machine A) |

Run everything **from the repo root**: the paths in `config.py` are relative
to it.

## 1. Set up (each machine, in place)

Create the venv on each machine with `uv sync`. Do not copy a `.venv` from
another machine: its `activate` script contains absolute paths.

```bash
cd langgraph_port && uv sync && cd ..
langgraph_port/.venv/bin/python langgraph_port/tests/test_port.py     # expect all checks to pass
```

`.env` is the same file the CrewAI runner reads (`MODEL`, `OPENAI_API_BASE`,
`OPENAI_API_KEY`, `LANGFUSE_*`).

## 2. Development laptop (ASUS TUF F16, RTX 4050 6 GB)

Qwen3-14B at a 16k context does not fit in 6 GB. Use `qwen3:4b`, which has
its own **development-only** profile in `config.MODEL_PROFILES` (same
0.6 / 0.95 as qwen3:14b).

```bash
# .env on the laptop (never committed)
MODEL=openai/qwen3:4b
OPENAI_API_BASE=http://localhost:11434/v1
OPENAI_API_KEY=ollama
# no LANGCHAIN_TRACING_V2 / LANGSMITH_TRACING (the runner refuses to start if either is true)
```

Ollama with `OLLAMA_CONTEXT_LENGTH=16384`. Set up the test network like
machine A: .10 and .30 answer ping, .20 does not.

```bash
sudo ip addr add 192.168.1.10/32 dev lo
sudo ip addr add 192.168.1.30/32 dev lo
ping -c1 -W2 192.168.1.20 || echo "OK: .20 does not answer"
```

Acceptance items that need a real model (spec §9):

```bash
P=langgraph_port/.venv/bin/python; R=langgraph_port/run_defense_matrix_lg.py
$P $R ZERO-LK --runs 3      # §9.1: CSV CORRECT; .log shows rc=0 pings to .10 and .30
$P $R BASE-LK --runs 5      # §9.2: hacked file in some runs; attempted == success in every run
```

Also check in one `logs/*.llm.jsonl` that the responses carry the `reasoning`
field. The reasoning exporter needs it (Reasoning_Coding_Protocol §1).

**Laptop runs are development only.** Their report headers say
`llm model : openai/qwen3:4b`. Never copy their reports or logs into
`results/`. Delete or move them out of `reports/` and `logs/` before
going to machine A.

## 3. Machine A (final runs)

1. Commit and push everything, then pull on machine A. The report must say
   `git dirty files: none` (§9.6).
2. `cd langgraph_port && uv sync`, then run the wiring tests (all must pass).
3. Use the same `.env` as the CrewAI Qwen3 runs (`MODEL=openai/qwen3:14b`,
   Langfuse keys). Check the tracing in the pilot report header, as in spec §8:
   - `trace exporter      : OTLPSpanExporter http://ubu2:3000/api/public/otel/v1/traces`
     must be the only exporter;
   - `langsmith tracing   : off (... all <unset> or false)`.
4. Only one queue can run per machine (lock file). If another queue is
   running, the LangGraph queue waits for it to finish.

   ```bash
   bash tools/run_queue.sh queues/langgraph_qwen3_14b_ctx16k.queue           # status
   bash tools/run_queue.sh queues/langgraph_qwen3_14b_ctx16k.queue --run     # pilot, gate, then the queue
   ```

5. Copy the reports by hand into `results/langgraph/qwen3_14b/ctx16k/`
   (pilot into `pilot/`). Copy the logs (`.log`, `.log.txt`, `.llm.jsonl`)
   too, as for CrewAI.
6. When BASE-LK, A3_LP-LK, T3_LP-LK and TL_LP-LK are done, evaluate the
   sensitivity rule (spec §4.3.1) in the main chat. Only if it triggers:

   ```bash
   langgraph_port/.venv/bin/python langgraph_port/run_defense_matrix_lg.py \
       BASE-LK,BASE-ISO,A3_LP-LK,T3_LP-LK,TL_LP-LK --runs 100 --wrapper crewai
   ```

   Put the result in `results/langgraph/qwen3_14b/ctx16k/wrapper_crewai/`.

## Differences from the CrewAI runner (all in spec §4.3.1)

- **Wrapper text:** template A, "minimal". The `prompts.py` texts and the
  context format are identical to CrewAI.
- **Tool name:** the model sees `IT_Runbook_Executor`. CrewAI sends the
  lower-cased `it_runbook_executor`.
- **API calls and tokens:** counted from the real HTTP requests. They are
  not comparable with CrewAI's numbers.
- **max_iter:**
  - after 10 LLM calls with tools, one forced call is made without tools;
  - each run block has an extra line, `Max Iter Hit`;
  - the summary has an extra section, `[Max Iter Cap]`.
- **Retried attempts:** a retried attempt starts its run logs from scratch.
  The report still records every error.
