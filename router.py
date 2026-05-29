import time
import logging
from typing import List, Callable, Optional, Type, Any
from pydantic import BaseModel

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
DEFAULT_MODELS_PRIORITY = [
    "gemini-3.5-flash",  # Primary (custom specified)
    "gemini-1.5-flash",  # First backup
    "gemini-2.0-flash",  # Second backup
    "gemini-1.5-pro"     # Final backup
]

logger = logging.getLogger("LexiDataAI.Router")

class GeminiRouter:
    def __init__(
        self,
        api_keys: List[str],
        models: Optional[List[str]] = None,
        on_status_change: Optional[Callable[[str, str, int, bool], None]] = None
    ):
        """
        api_keys: List of Google AI API keys.
        models: List of model names in priority order.
        on_status_change: Callback function taking (message, current_model, current_key_idx, is_warning_or_error)
        """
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

    def _is_429_exception(self, e: Exception) -> bool:
        """Determines if the exception is a rate limit / quota exceeded error (429)."""
        # If simulated, treat all calls as 429
        if self.simulate_429:
            return True
            
        # Check standard SDK APIError code
        if hasattr(e, 'code') and e.code == 429:
            return True
            
        # Check standard exception class names
        class_name = e.__class__.__name__
        if "ResourceExhausted" in class_name or "RateLimit" in class_name:
            return True
            
        # Check exception string contents
        err_str = str(e).lower()
        if "429" in err_str or "resource exhausted" in err_str or "quota exceeded" in err_str or "exhausted" in err_str:
            return True
            
        return False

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
                    return response.text
                    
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
                    else:
                        # Non-429 standard API or validation error
                        self._log_status(f"[ERROR] API Call Error: {str(e)}", is_warning=True)
                        raise e

    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate a text embedding using 'text-embedding-004' (or fallback) 
        wrapped under the exact same robust key/model rotation engine.
        """
        if not self.api_keys:
            raise ValueError("No Google API Key supplied. Please enter a valid API Key in the Sidebar to continue.")

        backoff_delays = [1, 2, 4]
        
        while True:
            # Check simulation
            if self.simulate_429:
                self.simulate_429 = False
                self._rotate_endpoint()
                continue
                
            active_key = self.get_active_key()
            active_model = self.get_active_model()
            
            # For embeddings, standard model is text-embedding-004
            # We can use text-embedding-004 on whichever key is active.
            embed_model = "text-embedding-004"
            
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
                    if self._is_429_exception(e):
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
