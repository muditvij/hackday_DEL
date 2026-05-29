import io
import sys
import traceback
import pandas as pd
import numpy as np
from typing import Any

def execute_pandas_query(code: str, df: pd.DataFrame) -> str:
    """
    Safely executes generated Pandas Python code against the active DataFrame 'df'.
    Captures expressions, Series, DataFrames, and print outputs, formatting them cleanly.
    """
    if df is None:
        return "Error: No dataset has been loaded in memory."
    if not isinstance(df, pd.DataFrame):
        return "Error: Cached dataset is not a valid Pandas DataFrame."
        
    code_clean = code.strip()
    if not code_clean:
        return "Error: No query code was generated."

    # Intercept print statements
    stdout_capture = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = stdout_capture
    
    # Context definition
    context = {
        "df": df,
        "pd": pd,
        "np": np
    }
    
    try:
        # Scenario A: Try evaluating as a single expression (e.g. df.mean(), df[df.spend > 100])
        try:
            val = eval(code_clean, context, {})
            if val is not None:
                sys.stdout = old_stdout
                if isinstance(val, pd.DataFrame):
                    # For dataframes, return top 15 rows if large, formatted cleanly
                    if len(val) > 15:
                        return f"Showing top 15 of {len(val)} rows:\n" + val.head(15).to_string()
                    return val.to_string()
                elif isinstance(val, pd.Series):
                    return val.to_string()
                else:
                    return str(val)
        except Exception:
            # Scenario B: If eval fails (statement, assignment, loop, or print), execute as full script
            pass
            
        # Fallback to exec
        exec(code_clean, context, {})
        sys.stdout = old_stdout
        
        output = stdout_capture.getvalue().strip()
        if not output:
            return "Query completed successfully (no text output was returned)."
        return output
        
    except Exception as e:
        sys.stdout = old_stdout
        # Extract a clean, single-line error message
        err_msg = "".join(traceback.format_exception_only(type(e), e)).strip()
        return f"Execution Error: {err_msg}"
