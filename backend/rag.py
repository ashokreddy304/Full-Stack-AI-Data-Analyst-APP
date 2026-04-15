import pandas as pd
import io

def build_csv_context(file_bytes: bytes) -> str:
    """
    Transforms raw csv bytes into a structured context string for injection into LLM Prompt.
    This is the retriveral part of rag. for csv fils we do npt need embeddings or a vectore database we read the file and compute statistics and format everything into block the model can reason over directly.

    strategy:
    - Report total shape (rows x columns)
    - Show schema: column names, dtypes, null counts
    - Compute summary statistics for numerical columns
    - Show top 5 values for categorical columns
    - include first 20 rows as a representative sample
    """
    df = pd.read_csv(io.BytesIO(file_bytes))

    lines = []

    #1. Basic shape
    lines.append(f"Dataset: {df.shape[0]} rows x {df.shape[1]} columns")
    lines.append(' ')

    #2. column schema
    lines.append('columns(name | dtypr | null count):')
    for col in df.columns:
        dtype = str(df[col].dtype)
        nulls = int(df[col].isnull().sum())
        lines.append(f" -{col!r}: {dtype}, {nulls} nulls")
    lines.append('')

    #3. Numeric summary statistics
    numeric_cols = df.select_dtypes(include='number')
    if not numeric_cols.empty:
        lines.append('Summary statistics (numeric columns):')
        stats = numeric_cols.describe().round(2)
        lines.append(stats.to_string())
        lines.append('')
    
    #4. Categorical column top values (top 5 per column)
    categotical_cols = df.select_dtypes(include=['object','category'])
    if not categotical_cols.empty:
        lines.append('Categorical columns (top 5 most frquent values each:)')

        for col in categotical_cols.columns:
            counts = df[col].value_counts().head(5).to_dict()
            lines.append(f" {col!r}: {counts}")
        lines.append('')
    
    #5. sample rows give the model a feel for the actul data format
    lines.append('Sample data (first 20 rows):')
    lines.append(df.head(20).to_string(index=False))

    return '\n'.join(lines)