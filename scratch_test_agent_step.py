import requests
import json

ollama_url = "http://localhost:11434"
model = "phi4-mini"

system_instruction = (
    "You are Lexi, the intelligent AI Agent for LexiData AI.\n"
    "Your goal is to answer the user's question by thinking step-by-step and executing actions using the tools provided.\n"
    "You MUST respond ONLY with a JSON object matching the AgentStep schema.\n"
    "AgentStep schema fields:\n"
    "- thought: Internal thought process explaining what you need to do next and why.\n"
    "- action: The action to take. Must be one of: 'search_dictionary', 'execute_pandas_query', 'get_dataset_schema', 'save_dataset_changes', 'respond'.\n"
    "- action_input: The input string to feed into the tool. For search_dictionary, a search query. For execute_pandas_query, python pandas code. For get_dataset_schema or save_dataset_changes, keep empty. For respond, the final conversational response to the user."
)

prompt = """
=== USER CONVERSATION HISTORY ===
=== USER QUESTION ===
What is the average monthly spend?

=== AVAILABLE TOOLS ===
You have access to the following tools to assist you:
1. `search_dictionary`: Use this to search the data dictionary schema for specific columns. Input: A natural language search query.
2. `execute_pandas_query`: Use this to run python/pandas operations on the dataframe named 'df'. Input: A Python expression or code snippet.
3. `get_dataset_schema`: Use this to retrieve general structure. Input: None (leave input empty).
4. `save_dataset_changes`: Use this to save changes. Input: None.
5. `respond`: Use this when you have collected enough info. Input: The complete final response string.

=== PREVIOUS AGENT STEPS IN THIS TURN ===
No steps taken yet.

Provide your next step. If you have the answer, use the 'respond' action.
"""

payload = {
    "model": model,
    "prompt": f"{system_instruction}\n\n{prompt}",
    "format": "json",
    "stream": False
}

try:
    res = requests.post(f"{ollama_url}/api/generate", json=payload, timeout=60)
    print("Status code:", res.status_code)
    resp = res.json().get("response")
    print("Response text:\n", resp)
    try:
        parsed = json.loads(resp)
        print("\nParsed JSON successfully:")
        print(json.dumps(parsed, indent=2))
    except Exception as parse_err:
        print("\nParse error:", parse_err)
except Exception as e:
    print("Error:", e)
