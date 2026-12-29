"""Send claims to the hosted agent: python ask.py ["a claim" ...], or no claim to type them one by one. Reads APP_API_KEY from .env."""
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

from claims_auditor.groq import load_env

sys.stdout.reconfigure(errors="replace")  # Windows consoles cannot print every character
load_env(Path(__file__).resolve().parent / ".env")
URL = os.environ.get("AGENT_URL", "https://claims-auditor.onrender.com") + "/verify"
key = os.environ.get("APP_API_KEY", "")
if not key:
    raise SystemExit("Add a line APP_API_KEY=... to .env, using the value from Render > Environment.")
if key.startswith("lsv2_"):
    raise SystemExit("That is a LangSmith key. APP_API_KEY must be the value shown in Render > Environment.")



def typed():
    print("Type a claim and press Enter. An empty line quits.")
    while claim := input("\nClaim> ").strip():
        yield claim


for claim in sys.argv[1:] or typed():
    print(f"\nClaim: {claim}\nWaiting (this can take a minute or more)...", flush=True)
    request = urllib.request.Request(URL, json.dumps({"claim": claim}).encode(),
                                     {"X-Api-Key": key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        raise SystemExit(f"HTTP {error.code}: {error.read().decode(errors='replace')}")
    except OSError as error:
        raise SystemExit(f"Could not reach the agent: {error}")
    print(f"Verdict: {result['verdict']}\nReasoning: {result['reasoning']}")
