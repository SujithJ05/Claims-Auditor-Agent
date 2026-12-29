"""Talk with the hosted agent: python chat.py. Reads APP_API_KEY from .env."""
import json
import os
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from claims_auditor.groq import load_env

load_env(Path(__file__).resolve().parent / ".env")
sys.stdout.reconfigure(errors="replace")  # Windows consoles cannot print every character
URL = os.environ.get("AGENT_URL", "https://claims-auditor.onrender.com") + "/chat"
key = os.environ.get("APP_API_KEY", "")
if not key:
    raise SystemExit("Add a line APP_API_KEY=... to .env, using the value from Render > Environment.")

session, history = str(uuid.uuid4()), []
print("Say something and press Enter. An empty line quits.")
while text := input("\nYou> ").strip():
    messages = [*history, {"role": "user", "content": text}]
    request = urllib.request.Request(URL, json.dumps({"session_id": session, "messages": messages}).encode(),
                                     {"X-Api-Key": key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            answer = json.load(response)["reply"]
    except urllib.error.HTTPError as error:
        print(f"HTTP {error.code}: {error.read().decode(errors='replace')}")
        continue
    except OSError as error:
        print(f"Could not reach the agent: {error}")
        continue
    print(f"\nAgent> {answer}")
    # The server keeps nothing between turns, so the last few turns are sent each time.
    history = [*messages, {"role": "assistant", "content": answer[:4000]}][-8:]
