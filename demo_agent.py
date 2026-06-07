import os
import sys
import json
import pandas as pd
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Ensure current directory is on python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from router import GeminiRouter
from profiler import profile_dataset
from rag import DictionaryRAGIndex, calculate_fuzzy_score
from executor import execute_pandas_query

def main():
    print("==================================================")
    print("  LEXIDATA AI - COMMAND LINE AGENT DEMO RUN")
    print("==================================================")
    
    # 1. Load CSV Complete File
    csv_path = "sample_customers.csv"
    if not os.path.exists(csv_path):
        print(f"[ERROR] Sample file {csv_path} not found.")
        sys.exit(1)
        
    print(f"\n[STEP 1] Loading Complete Dataset File: '{csv_path}'")
    df = pd.read_csv(csv_path)
    print(f"Loaded successfully. Total Rows: {len(df)} | Total Columns: {len(df.columns)}")
    print("Dataset Preview:")
    print(df.head(3).to_string())
    
    # 2. Local Token-Efficient Data Ingest & Profiling
    print("\n[STEP 2] Running Local Data Ingest & Profiling (Schema Digest)")
    with open(csv_path, "rb") as f:
        file_bytes = f.read()
        
    digest = profile_dataset(file_bytes, csv_path)
    print("Generated Schema Digest:")
    print(json.dumps(digest, indent=2))
    
    # 3. Initialize Fallback Router & Mock Dictionary
    print("\n[STEP 3] Initializing Resilient Fallback Router")
    env_keys = os.environ.get("GEMINI_API_KEYS")
    if env_keys:
        api_keys = [k.strip() for k in env_keys.split(",") if k.strip()]
        print("Loaded Google API Key(s) from environment variables.")
    else:
        api_keys = ["mock_key_1", "mock_key_2"]
        print("No Google API Key found in environment. Using mock key slots.")
    router = GeminiRouter(api_keys=api_keys)
    print(f"Active Model: {router.get_active_model()}")
    
    # Create the Enriched Data Dictionary (represented here with simulated success values for offline demo run)
    mock_dictionary = [
        {
            "column_name": "customer_id",
            "business_title": "Customer Identifier",
            "description": "Unique primary key identifying each customer account.",
            "logical_type": "Primary Key",
            "is_pii": False,
            "pii_category": None,
            "data_quality_warning": None
        },
        {
            "column_name": "first_name",
            "business_title": "First Name",
            "description": "The first name or given name of the customer.",
            "logical_type": "Text",
            "is_pii": True,
            "pii_category": "Identity",
            "data_quality_warning": None
        },
        {
            "column_name": "email",
            "business_title": "Email Address",
            "description": "Primary electronic contact email for the customer.",
            "logical_type": "Text",
            "is_pii": True,
            "pii_category": "Contact Info",
            "data_quality_warning": "Contains Nulls (20.0%)"
        },
        {
            "column_name": "signup_date",
            "business_title": "Signup Date",
            "description": "Calendar date when the customer registered their account.",
            "logical_type": "Temporal",
            "is_pii": False,
            "pii_category": None,
            "data_quality_warning": None
        },
        {
            "column_name": "account_status",
            "business_title": "Account Status",
            "description": "Current status indicator for account state (Active, Pending, Suspended).",
            "logical_type": "Status Code",
            "is_pii": False,
            "pii_category": None,
            "data_quality_warning": None
        },
        {
            "column_name": "monthly_spend",
            "business_title": "Monthly Spend",
            "description": "Current monthly recurring spend amount in USD.",
            "logical_type": "Numeric",
            "is_pii": False,
            "pii_category": None,
            "data_quality_warning": "Contains Nulls (20.0%)"
        }
    ]
    print(f"\nCompiled AI Enriched Data Dictionary for {len(mock_dictionary)} columns.")
    
    # 4. Typo-Tolerant Fuzzy Match Search Verification
    print("\n[STEP 4] Testing Typo-Tolerant Fuzzy Logic Engine")
    rag_index = DictionaryRAGIndex(mock_dictionary)
    
    # Let's search for "monthlyspnd" (typo)
    search_query = "monthlyspnd"
    print(f"User Search Query: '{search_query}'")
    search_results = rag_index.search(search_query, router, k=2)
    
    for idx, (col, score) in enumerate(search_results):
        print(f"  Match {idx+1}: Column '{col['column_name']}' ({col['business_title']}) | Score: {score:.4f}")
    assert search_results[0][0]['column_name'] == "monthly_spend"
    print("[SUCCESS] Typo successfully matched to 'monthly_spend' column using difflib SequenceMatcher!")

    # 5. checking Complete File Data Queries (Pandas Sandbox)
    print("\n[STEP 5] Testing Checking the Complete File (Local Pandas Sandbox)")
    
    # Query A: Who has the highest monthly spend?
    query_a = "Who has the highest monthly spend?"
    pandas_code_a = "df.loc[df['monthly_spend'].idxmax()]"
    print(f"User Query: '{query_a}'")
    print(f"Generated Pandas Code: `{pandas_code_a}`")
    
    exec_res_a = execute_pandas_query(pandas_code_a, df)
    print("Execution Output Result:")
    print(exec_res_a)
    assert "Jack" in exec_res_a
    assert "200" in exec_res_a
    
    # Query B: How many Suspended accounts are there?
    query_b = "How many Suspended accounts?"
    pandas_code_b = "len(df[df['account_status'] == 'Suspended'])"
    print(f"\nUser Query: '{query_b}'")
    print(f"Generated Pandas Code: `{pandas_code_b}`")
    
    exec_res_b = execute_pandas_query(pandas_code_b, df)
    print("Execution Output Result:")
    print(exec_res_b)
    assert "2" in exec_res_b
    
    # Query C: Average spend
    query_c = "What is the average monthly spend?"
    pandas_code_c = "df['monthly_spend'].mean()"
    print(f"\nUser Query: '{query_c}'")
    print(f"Generated Pandas Code: `{pandas_code_c}`")
    
    exec_res_c = execute_pandas_query(pandas_code_c, df)
    print("Execution Output Result:")
    print(exec_res_c)
    assert "110.65625" in exec_res_c

    print("\n==================================================")
    print("[SUCCESS] ALL DEMO STEPS INGESTED, MATCHED, AND EXECUTED!")
    print("==================================================")

if __name__ == "__main__":
    main()
