import sys
import os
from pydantic import BaseModel
from typing import List, Optional

# Ensure current directory is on python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from router import clean_and_parse_json, GeminiRouter

# Test Schemas
class ColumnMetadata(BaseModel):
    column_name: str
    business_title: str
    description: str
    logical_type: str
    is_pii: bool
    pii_category: Optional[str] = None
    data_quality_warning: Optional[str] = None

class DataDictionarySchema(BaseModel):
    columns: List[ColumnMetadata]

class AgentStep(BaseModel):
    thought: str
    action: str
    action_input: str

def test_json_cleaner():
    print("Testing clean_and_parse_json...")
    # Markdown wrapped
    raw_md = "```json\n{\"test\": \"value\"}\n```"
    parsed = clean_and_parse_json(raw_md)
    assert parsed["test"] == "value"
    
    # Text surrounding JSON
    raw_surrounded = "Here is the response: {\"test\": \"value2\"} Hope this helps!"
    parsed_surrounded = clean_and_parse_json(raw_surrounded)
    assert parsed_surrounded["test"] == "value2"
    
    # List instead of dict
    raw_list = "[{\"test\": \"value3\"}]"
    parsed_list = clean_and_parse_json(raw_list)
    assert isinstance(parsed_list, list)
    assert parsed_list[0]["test"] == "value3"
    print("[PASSED] JSON Cleaner works perfectly!")

def test_schema_normalization():
    print("\nTesting schema normalization...")
    router = GeminiRouter()
    
    # 1. Normalizing DataDictionarySchema with list input
    raw_list = [
        {"column_name": "cust_id", "business_title": "Customer ID", "logical_type": "Primary Key", "is_pii": False}
    ]
    norm_dict = router._normalize_json_for_schema(raw_list, DataDictionarySchema)
    assert "columns" in norm_dict
    assert len(norm_dict["columns"]) == 1
    assert norm_dict["columns"][0]["column_name"] == "cust_id"
    assert norm_dict["columns"][0]["logical_type"] == "Primary Key"
    
    # 2. Normalizing AgentStep with alternate keys
    raw_agent_step = {
        "thought_process": "Thinking about calculating mean",
        "tool": "run_pandas",
        "input": "df['monthly_spend'].mean()"
    }
    norm_step = router._normalize_json_for_schema(raw_agent_step, AgentStep)
    assert norm_step["thought"] == "Thinking about calculating mean"
    assert norm_step["action"] == "execute_pandas_query"
    assert norm_step["action_input"] == "df['monthly_spend'].mean()"
    
    # 3. Normalizing AgentStep with direct response mapping
    raw_agent_resp = {
        "thought": "I can respond directly",
        "action": "respond",
        "response": "Hello World!"
    }
    norm_resp = router._normalize_json_for_schema(raw_agent_resp, AgentStep)
    assert norm_resp["action_input"] == "Hello World!"
    
    print("[PASSED] Schema normalization works perfectly!")

if __name__ == "__main__":
    print("[START] Running Ollama Robustness & Normalization Test Suite...\n")
    test_json_cleaner()
    test_schema_normalization()
    print("\n[SUCCESS] ALL OLLAMA ROBUSTNESS AND NORMALIZATION TESTS PASSED!")
