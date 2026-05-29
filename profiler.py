import pandas as pd
import numpy as np
import io
import json
from typing import Dict, Any, List

def profile_dataset(file_content: bytes, file_name: str) -> Dict[str, Any]:
    """
    Profiles a CSV or JSON file content and generates a compact, token-efficient 'Schema Digest'.
    
    Parameters:
      file_content: The raw bytes of the uploaded file.
      file_name: The name of the file (to determine type CSV or JSON).
      
    Returns:
      A dictionary representing the Schema Digest.
    """
    # Load into DataFrame based on file type
    file_lower = file_name.lower()
    
    try:
        if file_lower.endswith('.csv'):
            df = pd.read_csv(io.BytesIO(file_content))
        elif file_lower.endswith('.json'):
            df = pd.read_json(io.BytesIO(file_content))
        else:
            # Try CSV as a fallback
            df = pd.read_csv(io.BytesIO(file_content))
    except Exception as e:
        raise ValueError(f"Failed to parse dataset '{file_name}': {str(e)}")

    total_rows = len(df)
    total_cols = len(df.columns)
    
    columns_digest = []
    
    for col in df.columns:
        # Get count of nulls
        null_count = int(df[col].isnull().sum())
        null_pct = round((null_count / total_rows) * 100, 2) if total_rows > 0 else 0.0
        
        # Get unique values count
        unique_count = int(df[col].nunique())
        
        # Get sample values (non-null, top 3 distinct)
        try:
            non_null_series = df[col].dropna()
            # Find value counts to select top 3 most common distinct samples, or just select first 3
            sample_series = non_null_series.value_counts().index[:3]
            if len(sample_series) == 0:
                sample_series = non_null_series.unique()[:3]
                
            samples = [str(x) for x in sample_series]
        except Exception:
            # Fallback for weird data structures inside columns
            samples = [str(x) for x in df[col].dropna().iloc[:3]]
            
        columns_digest.append({
            "column_name": str(col),
            "native_type": str(df[col].dtype),
            "null_percentage": null_pct,
            "unique_count": unique_count,
            "sample_values": samples
        })
        
    digest = {
        "file_name": file_name,
        "total_rows": total_rows,
        "total_columns": total_cols,
        "columns": columns_digest
    }
    
    return digest

def get_df_preview(file_content: bytes, file_name: str, nrows: int = 10) -> pd.DataFrame:
    """Helper to return a preview of the dataset as a pandas DataFrame."""
    file_lower = file_name.lower()
    if file_lower.endswith('.csv'):
        return pd.read_csv(io.BytesIO(file_content), nrows=nrows)
    elif file_lower.endswith('.json'):
        # JSON preview can be done on full load, then head
        df = pd.read_json(io.BytesIO(file_content))
        return df.head(nrows)
    else:
        return pd.read_csv(io.BytesIO(file_content), nrows=nrows)
