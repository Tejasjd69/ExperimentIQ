import pandas as pd
import numpy as np

def load_data(filepath: str) -> pd.DataFrame:
    """
    Loads the A/B testing dataset from a CSV file.
    """
    try:
        df = pd.read_csv(filepath)
        print(f"Dataset loaded successfully with shape: {df.shape}")
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return pd.DataFrame()

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the datasets by:
    - Converting 'converted' from boolean to integer (1/0)
    - Handling missing values if necessary
    - Ensuring correct data types
    """
    df_cleaned = df.copy()
    
    # Check for missing values
    missing = df_cleaned.isnull().sum().sum()
    if missing > 0:
        print(f"Warning: Found {missing} missing values. Dropping rows with missing values.")
        df_cleaned = df_cleaned.dropna()
    else:
        print("No missing values found.")

    # Convert 'converted' column to 1 (True) and 0 (False)
    if 'converted' in df_cleaned.columns:
        df_cleaned['converted'] = df_cleaned['converted'].astype(int)
        print("'converted' column converted to integer (1/0).")
    else:
        print("Error: 'converted' column not found.")

    return df_cleaned

def get_data_overview(df: pd.DataFrame) -> dict:
    """
    Returns an overview of the dataset.
    """
    return {
        "head": df.head(),
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.to_dict(),
        "describe": df.describe(include='all').to_dict()
    }
