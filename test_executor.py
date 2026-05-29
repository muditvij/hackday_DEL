import sys
import os
import pandas as pd
import numpy as np

# Ensure current directory is on python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rag import calculate_fuzzy_score
from executor import execute_pandas_query

# Setup mock data for tests
MOCK_COLUMNS = [
    {"column_name": "customer_id", "business_title": "Customer Identifier", "logical_type": "Primary Key"},
    {"column_name": "first_name", "business_title": "First Name", "logical_type": "Text"},
    {"column_name": "email", "business_title": "Email Address", "logical_type": "Text"},
    {"column_name": "monthly_spend", "business_title": "Monthly Spend", "logical_type": "Numeric"},
    {"column_name": "account_status", "business_title": "Account Status", "logical_type": "Categorical"}
]

MOCK_DF = pd.DataFrame([
    {"customer_id": 1001, "first_name": "Alice", "email": "alice@gmail.com", "monthly_spend": 89.50, "account_status": "Active"},
    {"customer_id": 1002, "first_name": "Bob", "email": "bob@yahoo.com", "monthly_spend": 120.00, "account_status": "Active"},
    {"customer_id": 1003, "first_name": "Charlie", "email": "charlie@outlook.com", "monthly_spend": 45.00, "account_status": "Pending"},
    {"customer_id": 1004, "first_name": "David", "email": None, "monthly_spend": None, "account_status": "Active"},
    {"customer_id": 1005, "first_name": "Eve", "email": "eve@gmail.com", "monthly_spend": 150.00, "account_status": "Suspended"}
])


def test_fuzzy_matching():
    print("--------------------------------------------------")
    print("[TEST 1] difflib Fuzzy Typo Matching Score")
    print("--------------------------------------------------")
    
    # 1. Exact match
    score_exact = calculate_fuzzy_score("customer_id", MOCK_COLUMNS[0])
    print(f"Exact match score ('customer_id' -> 'customer_id'): {score_exact:.4f}")
    assert score_exact >= 0.95
    
    # 2. Typos & abbreviations
    score_typo1 = calculate_fuzzy_score("monthlyspnd", MOCK_COLUMNS[3]) # target: monthly_spend
    score_typo2 = calculate_fuzzy_score("cust_id", MOCK_COLUMNS[0]) # target: customer_id
    score_typo3 = calculate_fuzzy_score("firstnam", MOCK_COLUMNS[1]) # target: first_name
    
    print(f"Typo match score ('monthlyspnd' -> 'monthly_spend'): {score_typo1:.4f}")
    print(f"Abbreviation score ('cust_id' -> 'customer_id'): {score_typo2:.4f}")
    print(f"Typo match score ('firstnam' -> 'first_name'): {score_typo3:.4f}")
    
    assert score_typo1 > 0.70
    assert score_typo2 > 0.70
    assert score_typo3 > 0.70
    
    # 3. Unrelated term score should be low
    score_unrelated = calculate_fuzzy_score("unrelated", MOCK_COLUMNS[3])
    print(f"Unrelated score ('unrelated' -> 'monthly_spend'): {score_unrelated:.4f}")
    assert score_unrelated < 0.40
    
    print("[PASSED] TEST 1: Fuzzy keyword matching scoring works perfectly!")


def test_query_executor():
    print("\n--------------------------------------------------")
    print("[TEST 2] Local Python/Pandas Query Execution Sandbox")
    print("--------------------------------------------------")
    
    # 1. Expression evaluation (Calculate mean)
    code_mean = "df['monthly_spend'].mean()"
    res_mean = execute_pandas_query(code_mean, MOCK_DF)
    print(f"Expression calculation result: {res_mean}")
    # Alice (89.5), Bob (120), Charlie (45), Eve (150). Mean = 404.5 / 4 = 101.125
    assert "101.125" in res_mean
    
    # 2. Row lookup (Max spend)
    code_max = "df.loc[df['monthly_spend'].idxmax()]"
    res_max = execute_pandas_query(code_max, MOCK_DF)
    print(f"Max record lookup:\n{res_max}")
    assert "150" in res_max
    assert "Eve" in res_max
    
    # 3. Filtering
    code_filter = "df[df['account_status'] == 'Suspended']"
    res_filter = execute_pandas_query(code_filter, MOCK_DF)
    print(f"Filter records query:\n{res_filter}")
    assert "Eve" in res_filter
    assert "Suspended" in res_filter
    
    # 4. Standard Exception handling
    code_invalid = "df['nonexistent_col'].sum()"
    res_invalid = execute_pandas_query(code_invalid, MOCK_DF)
    print(f"Graceful exception catch:\n{res_invalid}")
    assert "Execution Error" in res_invalid
    assert "nonexistent_col" in res_invalid
    
    print("[PASSED] TEST 2: Local Pandas executor runs and captures correctly!")


if __name__ == "__main__":
    print("[START] Running Advanced Query & Fuzzy Match Test Suite...\n")
    try:
        test_fuzzy_matching()
        test_query_executor()
        print("\n[SUCCESS] ALL ADVANCED RETRIEVAL AND QUERY TESTS PASSED SUCCESSFULLY!")
    except AssertionError:
        print("\n[FAILED] TEST ASSERTION FAILURE! Check logic ratios.")
        sys.exit(1)
    except Exception as e:
        print(f"\n[FAILED] UNEXPECTED EXCEPTION: {str(e)}")
        sys.exit(1)
