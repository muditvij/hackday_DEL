import sys
import os
import time

# Ensure current directory is on python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from router import GeminiRouter

def test_router_key_parsing():
    print("--------------------------------------------------")
    print("[TEST 1] API Key Parsing & Extraction")
    print("--------------------------------------------------")
    # Test multiple keys comma separated
    keys_str = "key_alpha, key_beta ,  key_gamma "
    keys_list = [k.strip() for k in keys_str.split(",") if k.strip()]
    
    router = GeminiRouter(api_keys=keys_list)
    print(f"Parsed keys: {router.api_keys}")
    assert len(router.api_keys) == 3
    assert router.api_keys[0] == "key_alpha"
    assert router.api_keys[1] == "key_beta"
    assert router.api_keys[2] == "key_gamma"
    print("[PASSED] TEST 1: Comma separated keys parsed correctly!")


def test_router_rotation():
    print("\n--------------------------------------------------")
    print("[TEST 2] Fallback Rotation & Sequence Logic")
    print("--------------------------------------------------")
    keys = ["key1", "key2", "key3"]
    models = ["model-primary", "model-first-backup", "model-second-backup"]
    
    events = []
    def log_callback(message, model, key_idx, is_warning):
        events.append((message, model, key_idx, is_warning))
        # Strip or convert any emojis that might be generated in messages
        msg_clean = message.replace("🔄", "[ROTATE]").replace("⚡", "[CALL]").replace("✅", "[SUCCESS]").replace("⚠️", "[WARNING]").replace("🚨", "[QUOTA]").replace("❌", "[ERROR]")
        print(f"   [CALLBACK LOG] Model: {model} | Key Index: {key_idx} | {msg_clean}")

    router = GeminiRouter(api_keys=keys, models=models, on_status_change=log_callback)
    
    # Check initial active states
    print(f"Initial Model: {router.get_active_model()} (Expected: 'model-primary')")
    print(f"Initial Key Slot: Key {router.current_key_idx + 1} (Expected: Key 1)")
    
    assert router.get_active_model() == "model-primary"
    assert router.current_key_idx == 0
    
    # 1. Trigger rotation (key 1 -> key 2)
    print("\n[INFO] Triggering Key 1 Rotation...")
    router._rotate_endpoint()
    print(f"New Active Key Slot: Key {router.current_key_idx + 1} (Expected: Key 2)")
    assert router.get_active_model() == "model-primary"
    assert router.current_key_idx == 1
    
    # 2. Trigger rotation (key 2 -> key 3)
    print("\n[INFO] Triggering Key 2 Rotation...")
    router._rotate_endpoint()
    print(f"New Active Key Slot: Key {router.current_key_idx + 1} (Expected: Key 3)")
    assert router.get_active_model() == "model-primary"
    assert router.current_key_idx == 2
    
    # 3. Trigger rotation (key 3 exhausted -> rotates to backup-1 with key 1)
    print("\n[INFO] Triggering Key 3 Rotation (Expect model switch & key reset)...")
    router._rotate_endpoint()
    print(f"New Model: {router.get_active_model()} (Expected: 'model-first-backup')")
    print(f"New Active Key Slot: Key {router.current_key_idx + 1} (Expected: Key 1)")
    assert router.get_active_model() == "model-first-backup"
    assert router.current_key_idx == 0
    
    print("[PASSED] TEST 2: Key rotation and Model fallback sequence working perfectly!")


def test_exhaustion_exception():
    print("\n--------------------------------------------------")
    print("[TEST 3] All Combos Exhausted Error Handling")
    print("--------------------------------------------------")
    keys = ["key1", "key2"]
    models = ["modelA", "modelB"]
    
    router = GeminiRouter(api_keys=keys, models=models)
    
    # We have 2 keys and 2 models = 4 total combinations.
    # Let's rotate 3 times (exhausting combination 1, 2, 3)
    router._rotate_endpoint() # modelA, key2
    router._rotate_endpoint() # modelB, key1
    router._rotate_endpoint() # modelB, key2
    
    # The next rotation should exhaust the final model-key combination and raise standard exhaustion RuntimeError
    print("[INFO] Triggering final rotation to check exhaustion exception...")
    try:
        router._rotate_endpoint()
        print("[FAILED] Test failed: Rotation did not raise exception when completely exhausted!")
        assert False
    except RuntimeError as e:
        print(f"[SUCCESS] Exception successfully caught: {str(e)}")
        assert "All configured API keys and models have returned" in str(e)
        
    print("[PASSED] TEST 3: System raises clean, elegant user-facing exception when everything is exhausted!")


if __name__ == "__main__":
    print("[START] Running Gemini Fallback Router Test Suite...\n")
    try:
        test_router_key_parsing()
        test_router_rotation()
        test_exhaustion_exception()
        print("\n[SUCCESS] ALL ROUTER TESTS PASSED SUCCESSFULLY! The architecture is resilient and robust under quota pressures.")
    except AssertionError:
        print("\n[FAILED] TEST FAILURE! Check assert statements and logic.")
        sys.exit(1)
    except Exception as e:
        print(f"\n[FAILED] UNEXPECTED ERROR: {str(e)}")
        sys.exit(1)
