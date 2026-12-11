"""
test_ollama.py

Stage 5b setup check: confirm the local Ollama server is running, that
Mistral is installed, and that it answers. Uses only the standard
library. Also times the answer, so we know what speed to expect.

Run (Ollama must be running):
    python3 scripts/test_ollama.py
"""

import json
import time
import urllib.error
import urllib.request

OLLAMA_URL = "http://localhost:11434"
MODEL = "mistral"


def post(path, payload, timeout=300):
    req = urllib.request.Request(
        OLLAMA_URL + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def main():
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=5) as resp:
            models = [m["name"] for m in json.loads(resp.read())["models"]]
    except (urllib.error.URLError, OSError):
        print("Cannot reach Ollama at", OLLAMA_URL)
        print("Open the Ollama app, or run 'ollama serve' in another terminal tab.")
        return
    print("Ollama is running. Installed models:", models)
    if not any(m.startswith(MODEL) for m in models):
        print(f"'{MODEL}' is not installed. Run: ollama pull {MODEL}")
        return

    prompt = "In one sentence, what is a 10-K filing?"
    print(f"\nAsking {MODEL}: {prompt}")
    start = time.time()
    out = post("/api/generate", {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
    })
    print(f"\nAnswer ({time.time() - start:.1f}s): {out['response'].strip()}")
    print(f"Prompt tokens: {out.get('prompt_eval_count')}   generated tokens: {out.get('eval_count')}")


if __name__ == "__main__":
    main()
