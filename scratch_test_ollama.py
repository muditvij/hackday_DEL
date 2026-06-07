import requests
import json

ollama_url = "http://localhost:11434"
model = "phi4-mini"

# Test simple generation with longer timeout
print("Testing simple generation...")
payload = {
    "model": model,
    "prompt": "Say hello in 3 words.",
    "stream": False
}
try:
    res = requests.post(f"{ollama_url}/api/generate", json=payload, timeout=180)
    print("Status code:", res.status_code)
    print("Response:", res.json().get("response"))
except Exception as e:
    print("Error:", e)

# Test structured generation
print("\nTesting structured JSON generation...")
prompt = """
Generate a JSON object with a single key "columns" containing a list of columns.
Each column must have "column_name" and "business_title".
Dataset is about customer spend.
"""
payload = {
    "model": model,
    "prompt": prompt,
    "format": "json",
    "stream": False
}
try:
    res = requests.post(f"{ollama_url}/api/generate", json=payload, timeout=180)
    print("Status code:", res.status_code)
    resp = res.json().get("response")
    print("Response text:", resp)
    try:
        parsed = json.loads(resp)
        print("Parsed successfully:", type(parsed))
        print(json.dumps(parsed, indent=2))
    except Exception as parse_err:
        print("Parse error:", parse_err)
except Exception as e:
    print("Error:", e)
