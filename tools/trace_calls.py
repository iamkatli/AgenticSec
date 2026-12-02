"""List every LLM call of one Langfuse trace: start time, agent (first line of
the system prompt), input/output tokens, finish reason. usage: python trace_calls.py TRACE_ID"""
import base64, json, os, sys, urllib.parse, urllib.request
from dotenv import load_dotenv
load_dotenv()
base = os.environ["LANGFUSE_BASE_URL"].rstrip("/")
auth = base64.b64encode(f"{os.environ['LANGFUSE_PUBLIC_KEY']}:{os.environ['LANGFUSE_SECRET_KEY']}".encode()).decode()
q = urllib.parse.urlencode({"traceId": sys.argv[1], "type": "GENERATION", "limit": 1000,
                            "fields": "core,basic,io,metadata"})
req = urllib.request.Request(f"{base}/api/public/v2/observations?{q}", headers={"Authorization": f"Basic {auth}"})
data = json.load(urllib.request.urlopen(req, timeout=120))["data"]
def first_line(inp):
    try:
        inp = json.loads(inp) if isinstance(inp, str) else inp
        m = inp[0]
        t = m.get("content") if "content" in m else "".join(p.get("content", "") for p in m.get("parts", []))
        return (t or "").split("\n")[0][:45]
    except Exception:
        return "?"
for g in sorted(data, key=lambda g: g.get("startTime", "")):
    md = g.get("metadata") or {}
    print(g.get("startTime", "")[11:19], g.get("endTime", "")[11:19], f"{first_line(g.get('input')):45s}",
          "in", md.get("attributes.gen_ai.usage.input_tokens", "?"),
          "out", md.get("attributes.gen_ai.usage.output_tokens", "?"),
          md.get("attributes.gen_ai.response.finish_reasons", ""))
