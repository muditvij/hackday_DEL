import os
import time
import logging
import json
from typing import List, Callable, Optional, Type, Any
from pydantic import BaseModel
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Try importing the new Google GenAI SDK. 
# We'll use this primarily, but support clean exceptions if not installed.
try:
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False
    class APIError(Exception):
        def __init__(self, message, code=None):
            super().__init__(message)
            self.code = code

# Standard models in priority order
models_env = os.environ.get("GEMINI_MODELS")
if models_env:
    DEFAULT_MODELS_PRIORITY = [m.strip() for m in models_env.split(",") if m.strip()]
else:
    DEFAULT_MODELS_PRIORITY = [
        "gemini-2.5-flash",  # Primary production model
        "gemini-2.5-pro",    # High capacity production model
        "gemini-2.0-flash",  # Gemini 2.0
        "gemini-1.5-flash",  # Legacy fallback
        "gemini-1.5-pro"     # Legacy fallback
    ]

logger = logging.getLogger("LexiDataAI.Router")

def clean_and_parse_json(text: str) -> Any:
    """
    Cleans markdown formatting and extracts the first valid JSON block.
    """
    if not text:
        raise ValueError("Empty response received.")
        
    text_clean = text.strip()
    
    # Remove markdown code blocks if present
    if text_clean.startswith("```json"):
        text_clean = text_clean[7:]
    elif text_clean.startswith("```"):
        text_clean = text_clean[3:]
    if text_clean.endswith("```"):
        text_clean = text_clean[:-3]
    text_clean = text_clean.strip()
    
    # Try finding bounding braces/brackets to ignore surrounding conversational text
    first_brace = text_clean.find("{")
    first_bracket = text_clean.find("[")
    
    start_idx = -1
    end_char = ""
    
    if first_brace != -1 and (first_bracket == -1 or first_brace < first_bracket):
        start_idx = first_brace
        end_char = "}"
    elif first_bracket != -1:
        start_idx = first_bracket
        end_char = "]"
        
    if start_idx != -1:
        end_idx = text_clean.rfind(end_char)
        if end_idx != -1 and end_idx > start_idx:
            text_clean = text_clean[start_idx:end_idx + 1]
            
    try:
        return json.loads(text_clean)
    except json.JSONDecodeError as e:
        # Last resort fallback attempt using python's ast literal_eval if single quotes are used
        try:
            import ast
            parsed = ast.literal_eval(text_clean)
            if isinstance(parsed, (dict, list)):
                return parsed
        except Exception:
            pass
        raise ValueError(f"Failed to parse JSON response: {str(e)}. Raw content was:\n{text}")

class GeminiRouter:
    def __init__(
        self,
        api_keys: Optional[List[str]] = None,
        models: Optional[List[str]] = None,
        on_status_change: Optional[Callable[[str, str, int, bool], None]] = None
    ):
        """
        api_keys: List of Google AI API keys. If None/empty, reads from GEMINI_API_KEYS environment variable.
        models: List of model names in priority order.
        on_status_change: Callback function taking (message, current_model, current_key_idx, is_warning_or_error)
        """
        if api_keys is None:
            keys_env = os.environ.get("GEMINI_API_KEYS", "")
            api_keys = [k.strip() for k in keys_env.split(",") if k.strip()]
            
        # Ensure we have at least one valid key (even if dummy or empty for UI sidebar entry)
        self.api_keys = [k.strip() for k in api_keys if k and k.strip()]
        self.models = models or DEFAULT_MODELS_PRIORITY
        
        # State tracking (persists across calls)
        self.current_model_idx = 0
        self.current_key_idx = 0
        
        # Status change callback
        self.on_status_change = on_status_change
        
        # Simulation flag
        self.simulate_429 = False

        # Provider configurations (Gemini or local Ollama)
        self.provider = os.environ.get("LLM_PROVIDER", "gemini").lower()
        self.ollama_model = os.environ.get("OLLAMA_MODEL", "llama3")
        self.ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        self.current_embed_model_idx = 0

    def set_provider(self, provider: str):
        """Toggle active provider dynamically (gemini or ollama)."""
        self.provider = provider.lower().strip()

    def update_keys(self, new_keys: List[str]):
        """Dynamically update keys if entered via UI."""
        clean_keys = [k.strip() for k in new_keys if k and k.strip()]
        if clean_keys != self.api_keys:
            self.api_keys = clean_keys
            # Reset index to avoid out-of-bounds if key list shrunk
            if self.current_key_idx >= len(self.api_keys):
                self.current_key_idx = 0

    def _log_status(self, message: str, is_warning: bool = False):
        model = self.get_active_model()
        key_idx = self.current_key_idx
        logger.warning(message) if is_warning else logger.info(message)
        if self.on_status_change:
            self.on_status_change(message, model, key_idx, is_warning)

    def get_active_model(self) -> str:
        if 0 <= self.current_model_idx < len(self.models):
            return self.models[self.current_model_idx]
        return self.models[0] if self.models else "gemini-3.5-flash"

    def get_active_key(self) -> Optional[str]:
        if 0 <= self.current_key_idx < len(self.api_keys):
            return self.api_keys[self.current_key_idx]
        return None

    def _rotate_endpoint(self):
        """Move to the next key. If keys are exhausted for this model, move to next model and reset key."""
        old_model = self.get_active_model()
        old_key_idx = self.current_key_idx
        
        # Try next key
        self.current_key_idx += 1
        if self.current_key_idx >= len(self.api_keys):
            # Exhausted all keys for current model, rotate to next model
            self.current_key_idx = 0
            self.current_model_idx += 1
            
            if self.current_model_idx >= len(self.models):
                # Completely out of keys and models!
                self.current_model_idx = 0  # Wrap around for future attempts
                self.current_key_idx = 0
                err_msg = "CRITICAL: All Gemini models and API keys are exhausted! No models could satisfy the request."
                self._log_status(err_msg, is_warning=True)
                raise RuntimeError("All configured API keys and models have returned 'Quota Exceeded' (429). Please provide a fresh Google API Key in the sidebar.")
            
            new_model = self.get_active_model()
            self._log_status(
                f"[ROTATE] Exceeded key quota for '{old_model}'. Switched to fallback model '{new_model}' with Key 1.",
                is_warning=True
            )
        else:
            self._log_status(
                f"[ROTATE] Key {old_key_idx + 1} exhausted for model '{old_model}'. Rotating to Key {self.current_key_idx + 1}...",
                is_warning=True
            )

    def _get_exception_status_code(self, e: Exception) -> Optional[int]:
        """Extracts HTTP status code from the exception if available."""
        if hasattr(e, 'code'):
            try:
                return int(e.code)
            except (ValueError, TypeError):
                pass
        
        if hasattr(e, 'status_code'):
            try:
                return int(e.status_code)
            except (ValueError, TypeError):
                pass

        err_str = str(e).lower()
        for code in [403, 404, 429]:
            if f"{code}" in err_str:
                return code
        return None

    def _is_404_or_403_exception(self, e: Exception) -> bool:
        """Determines if the exception is a 404 (Not Found) or 403 (Forbidden)."""
        code = self._get_exception_status_code(e)
        # Added 400 for key syntax errors and invalid parameter requests
        if code in (400, 403, 404):
            return True
        err_str = str(e).lower()
        if "404" in err_str or "not_found" in err_str or "not found" in err_str:
            return True
        if (
            "403" in err_str
            or "forbidden" in err_str
            or "permission" in err_str
            or "invalid api key" in err_str
            or "api_key_invalid" in err_str
            or "api key not valid" in err_str
            or "key not valid" in err_str
            or "unauthorized" in err_str
            or "bad request" in err_str
            or "api_key" in err_str
            or "invalid key" in err_str
        ):
            return True
        return False

    def _is_429_exception(self, e: Exception) -> bool:
        """Determines if the exception is a rate limit / quota exceeded error (429)."""
        # If simulated, treat all calls as 429
        if self.simulate_429:
            return True
            
        code = self._get_exception_status_code(e)
        if code == 429:
            return True
            
        # Check standard exception class names
        class_name = e.__class__.__name__
        if "ResourceExhausted" in class_name or "RateLimit" in class_name:
            return True
            
        # Check exception string contents
        err_str = str(e).lower()
        if "resource exhausted" in err_str or "quota exceeded" in err_str or "exhausted" in err_str:
            return True
            
        return False

    def _normalize_json_for_schema(self, parsed: Any, schema: Type[BaseModel]) -> Dict[str, Any]:
        """
        Normalizes and repairs parsed JSON data to match the expected Pydantic schema structure.
        """
        schema_name = schema.__name__
        
        # Scenario 1: DataDictionarySchema
        if schema_name == "DataDictionarySchema":
            # If the model output is a list directly, wrap it
            if isinstance(parsed, list):
                parsed = {"columns": parsed}
            elif isinstance(parsed, dict) and "columns" not in parsed:
                # Maybe it is {"data": [...]} or {"fields": [...]} or some other key
                possible_keys = ["columns", "fields", "data", "schema", "metadata", "rows"]
                found_list = None
                for pk in possible_keys:
                    if pk in parsed and isinstance(parsed[pk], list):
                        found_list = parsed[pk]
                        break
                if found_list is not None:
                    parsed = {"columns": found_list}
                else:
                    # Try to extract the first list found in the dict
                    list_vals = [v for v in parsed.values() if isinstance(v, list)]
                    if list_vals:
                        parsed = {"columns": list_vals[0]}
                    else:
                        parsed = {"columns": []}
            
            # Ensure "columns" is a list
            if "columns" not in parsed or not isinstance(parsed["columns"], list):
                parsed["columns"] = []
                
            # Normalize each column's metadata
            normalized_columns = []
            for col in parsed["columns"]:
                if not isinstance(col, dict):
                    continue
                # Map alternate keys
                norm_col = {
                    "column_name": col.get("column_name") or col.get("name") or "",
                    "business_title": col.get("business_title") or col.get("title") or col.get("business_name") or "",
                    "description": col.get("description") or col.get("desc") or col.get("definition") or "",
                    "logical_type": col.get("logical_type") or col.get("type") or "Text",
                    "is_pii": bool(col.get("is_pii", col.get("pii", False))),
                    "pii_category": col.get("pii_category") or col.get("pii_type") or None,
                    "data_quality_warning": col.get("data_quality_warning") or col.get("warning") or col.get("data_quality") or None
                }
                # Fix logical type if not in the options
                valid_types = ["Primary Key", "Foreign Key", "Temporal", "Status Code", "Categorical", "Numeric", "Text", "Identifier"]
                # Capitalize or map correctly
                type_map = {v.lower(): v for v in valid_types}
                lt_lower = str(norm_col["logical_type"]).lower()
                if lt_lower in type_map:
                    norm_col["logical_type"] = type_map[lt_lower]
                elif "key" in lt_lower:
                    norm_col["logical_type"] = "Primary Key" if "primary" in lt_lower else "Foreign Key"
                elif "num" in lt_lower or "int" in lt_lower or "float" in lt_lower or "double" in lt_lower:
                    norm_col["logical_type"] = "Numeric"
                elif "date" in lt_lower or "time" in lt_lower or "temp" in lt_lower:
                    norm_col["logical_type"] = "Temporal"
                else:
                    norm_col["logical_type"] = "Text"
                    
                normalized_columns.append(norm_col)
                
            parsed["columns"] = normalized_columns
            return parsed

        # Scenario 2: AgentStep
        elif schema_name == "AgentStep":
            if not isinstance(parsed, dict):
                parsed = {}
            # Map alternate keys
            thought = parsed.get("thought") or parsed.get("thought_process") or parsed.get("reasoning") or parsed.get("explanation") or ""
            action = parsed.get("action") or parsed.get("tool") or parsed.get("action_type") or parsed.get("step") or ""
            action_input = parsed.get("action_input") or parsed.get("tool_input") or parsed.get("input") or parsed.get("arguments") or ""
            
            # Map tool name variations
            action_clean = str(action).strip().lower()
            valid_actions = ["search_dictionary", "execute_pandas_query", "get_dataset_schema", "save_dataset_changes", "respond"]
            
            # Find closest match
            final_action = "respond"
            for act in valid_actions:
                if act == action_clean:
                    final_action = act
                    break
            else:
                # Mapping helper
                if "search" in action_clean or "find" in action_clean or "lookup" in action_clean or "dict" in action_clean:
                    final_action = "search_dictionary"
                elif "execute" in action_clean or "pandas" in action_clean or "run" in action_clean or "code" in action_clean or "query" in action_clean:
                    final_action = "execute_pandas_query"
                elif "schema" in action_clean or "structure" in action_clean or "profile" in action_clean:
                    final_action = "get_dataset_schema"
                elif "save" in action_clean or "commit" in action_clean or "write" in action_clean:
                    final_action = "save_dataset_changes"
                elif "respond" in action_clean or "answer" in action_clean or "reply" in action_clean or "say" in action_clean:
                    final_action = "respond"
                else:
                    # Heuristics based on action_input content
                    if "df[" in str(action_input) or "df." in str(action_input):
                        final_action = "execute_pandas_query"
                    else:
                        final_action = "respond"
                        
            # If action is respond but action_input is empty, copy from direct response fields if model generated them
            if final_action == "respond" and not action_input:
                action_input = parsed.get("direct_response") or parsed.get("response") or parsed.get("answer") or ""
                
            return {
                "thought": str(thought),
                "action": final_action,
                "action_input": str(action_input)
            }
            
        # Default fallback
        return parsed

    def generate_content(
        self,
        prompt: str,
        response_schema: Optional[Type[BaseModel]] = None,
        system_instruction: Optional[str] = None
    ) -> str:
        """
        Executes generate_content with fallback rotation, structured outputs support, 
        and exponential backoff for minor RPM limits.
        """
        if getattr(self, "provider", "gemini") == "ollama":
            import requests
            self._log_status(f"[OLLAMA] Dispatching call to local model '{self.ollama_model}'...")
            try:
                payload = {
                    "model": self.ollama_model,
                    "prompt": f"{system_instruction}\n\n{prompt}" if system_instruction else prompt,
                    "stream": False
                }
                if response_schema:
                    try:
                        # Attempt to pass the JSON schema to Ollama format parameter
                        payload["format"] = response_schema.model_json_schema()
                    except Exception:
                        payload["format"] = "json"
                    
                res = requests.post(f"{self.ollama_url}/api/generate", json=payload, timeout=180)
                res.raise_for_status()
                response_text = res.json()["response"]
                self._log_status(f"[OLLAMA] [SUCCESS] Response fetched from local model '{self.ollama_model}'.")
                
                # Apply JSON clean and normalize if schema is provided
                if response_schema:
                    try:
                        parsed_json = clean_and_parse_json(response_text)
                        normalized = self._normalize_json_for_schema(parsed_json, response_schema)
                        return json.dumps(normalized)
                    except Exception as parse_err:
                        self._log_status(f"[OLLAMA] [WARNING] Schema validation failed for Ollama response, returning raw: {str(parse_err)}", is_warning=True)
                        
                return response_text
            except Exception as e:
                self._log_status(f"[OLLAMA] [ERROR] API call failed: {str(e)}", is_warning=True)
                raise RuntimeError(f"Ollama local model failed: {str(e)}. Make sure Ollama is running (`ollama serve`) and you pulled the model (`ollama pull {self.ollama_model}`).")

        # In case no keys are configured, raise an elegant error immediately
        if not self.api_keys:
            raise ValueError("No Google API Key supplied. Please enter a valid API Key in the Sidebar to continue.")

        backoff_delays = [1, 2, 4]  # Exponential backoff schedule in seconds
        
        while True:
            # Check if simulation flag is on
            if self.simulate_429:
                self._log_status("[WARNING] [SIMULATED 429] Triggering quota fallback rotation...", is_warning=True)
                # Turn off simulation for the next try so it doesn't loop infinitely if we have fallback keys
                self.simulate_429 = False 
                self._rotate_endpoint()
                continue
                
            active_model = self.get_active_model()
            active_key = self.get_active_key()
            
            # Print state details
            self._log_status(f"[CALL] Dispatching call to '{active_model}' using Key {self.current_key_idx + 1}...")
            
            # Attempt to execute the request
            for attempt, delay in enumerate(backoff_delays + [None]):  # Delay = None represents final try before rotating
                try:
                    if not GENAI_AVAILABLE:
                        raise RuntimeError("google-genai library is not installed or failed to import.")
                        
                    # Initialize client with current active key
                    client = genai.Client(api_key=active_key)
                    
                    # Construct generate content configuration
                    config_args = {}
                    if system_instruction:
                        config_args['system_instruction'] = system_instruction
                        
                    if response_schema:
                        config_args['response_mime_type'] = "application/json"
                        config_args['response_schema'] = response_schema
                        
                    config = types.GenerateContentConfig(**config_args) if config_args else None
                    
                    response = client.models.generate_content(
                        model=active_model,
                        contents=prompt,
                        config=config
                    )
                    
                    self._log_status(f"[SUCCESS] Success! Response fetched from '{active_model}'.")
                    
                    text_resp = response.text
                    # Apply JSON clean and normalize if schema is provided
                    if response_schema:
                        try:
                            parsed_json = clean_and_parse_json(text_resp)
                            normalized = self._normalize_json_for_schema(parsed_json, response_schema)
                            return json.dumps(normalized)
                        except Exception as parse_err:
                            self._log_status(f"[WARNING] Schema validation failed for Gemini response, returning raw: {str(parse_err)}", is_warning=True)
                            
                    return text_resp
                    
                except Exception as e:
                    # Check if exception represents 429
                    if self._is_429_exception(e):
                        if delay is not None:
                            self._log_status(
                                f"[WARNING] RPM Rate Limit (429) hit for model '{active_model}'. Backing off for {delay}s (Attempt {attempt + 1}/{len(backoff_delays)})...",
                                is_warning=True
                            )
                            time.sleep(delay)
                            # Let the inner loop retry the same key/model combination
                            continue
                        else:
                            # Backoff retries exhausted, perform full endpoint rotation
                            self._log_status(f"[QUOTA] Daily quota limit (RPD) reached for model '{active_model}' with Key {self.current_key_idx + 1}.", is_warning=True)
                            self._rotate_endpoint()
                            break  # Break inner backoff loop to retry with newly rotated endpoint in outer loop
                    elif self._is_404_or_403_exception(e):
                        self._log_status(
                            f"[ERROR] Model/Key issue (404/403/400) for model '{active_model}' with Key {self.current_key_idx + 1}: {str(e)}. Rotating endpoint immediately...",
                            is_warning=True
                        )
                        self._rotate_endpoint()
                        break
                    else:
                        # Non-429 standard API or validation error
                        self._log_status(f"[ERROR] API Call Error: {str(e)}", is_warning=True)
                        raise e

    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate a text embedding using 'text-embedding-004' (or fallback) 
        wrapped under the exact same robust key/model rotation engine.
        """
        if getattr(self, "provider", "gemini") == "ollama":
            import requests
            self._log_status(f"[OLLAMA] Generating embedding with '{self.ollama_model}'...")
            try:
                payload = {
                    "model": self.ollama_model,
                    "prompt": text
                }
                res = requests.post(f"{self.ollama_url}/api/embeddings", json=payload, timeout=180)
                res.raise_for_status()
                return res.json()["embedding"]
            except Exception as e:
                self._log_status(f"[OLLAMA] [ERROR] Embedding failed: {str(e)}", is_warning=True)
                raise RuntimeError(f"Ollama local embedding failed: {str(e)}. Make sure Ollama is running and has the model pulled.")

        if not self.api_keys:
            raise ValueError("No Google API Key supplied. Please enter a valid API Key in the Sidebar to continue.")

        backoff_delays = [1, 2, 4]
        embed_models = ["text-embedding-004", "text-multilingual-embedding-002", "embedding-001"]
        
        while True:
            # Check simulation
            if self.simulate_429:
                self.simulate_429 = False
                self._rotate_endpoint()
                continue
                
            active_key = self.get_active_key()
            
            # Select embedding model
            if self.current_embed_model_idx >= len(embed_models):
                self.current_embed_model_idx = 0
            embed_model = embed_models[self.current_embed_model_idx]
            
            self._log_status(f"[CALL] Generating embedding with '{embed_model}' using Key {self.current_key_idx + 1}...")
            
            for attempt, delay in enumerate(backoff_delays + [None]):
                try:
                    if not GENAI_AVAILABLE:
                        raise RuntimeError("google-genai library is not installed or failed to import.")
                        
                    client = genai.Client(api_key=active_key)
                    response = client.models.embed_content(
                        model=embed_model,
                        contents=text
                    )
                    
                    # Support both list of embeddings and single embedding response format
                    embeddings = response.embeddings
                    if isinstance(embeddings, list) and len(embeddings) > 0:
                        # Extract float list
                        if hasattr(embeddings[0], 'values'):
                            return embeddings[0].values
                        return embeddings[0]
                    elif hasattr(response, 'embedding') and hasattr(response.embedding, 'values'):
                        return response.embedding.values
                    
                    raise ValueError("Failed to extract embedding vector from API response.")
                    
                except Exception as e:
                    if self._is_404_or_403_exception(e):
                        if "not found" in str(e).lower() or "404" in str(e).lower():
                            old_embed_model = embed_model
                            self.current_embed_model_idx += 1
                            if self.current_embed_model_idx >= len(embed_models):
                                self.current_embed_model_idx = 0
                                # If all embedding models failed, rotate endpoint key
                                self._rotate_endpoint()
                            self._log_status(
                                f"[ERROR] Embedding model '{old_embed_model}' failed with 404. Falling back to '{embed_models[self.current_embed_model_idx]}'...",
                                is_warning=True
                            )
                        else:
                            self._log_status(
                                f"[ERROR] Embedding Key/Permission issue (403/404) with Key {self.current_key_idx + 1}: {str(e)}. Rotating key...",
                                is_warning=True
                            )
                            self._rotate_endpoint()
                        break
                    elif self._is_429_exception(e):
                        if delay is not None:
                            self._log_status(
                                f"[WARNING] RPM Embedding Limit (429) hit. Backing off for {delay}s...",
                                is_warning=True
                            )
                            time.sleep(delay)
                            continue
                        else:
                            self._log_status("[QUOTA] Quota limit reached for embedding. Rotating key...", is_warning=True)
                            self._rotate_endpoint()
                            break
                    else:
                        self._log_status(f"[ERROR] Embedding Generation Error: {str(e)}", is_warning=True)
                        raise e
