import sys
import os
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def load_data(filepath=None):
    """Load CSV or generate sample data for testing."""
    if filepath and os.path.exists(filepath):
        print(f"Loading: {filepath}")
        return pd.read_csv(filepath)

    print("No CSV provided - using sample sales data for demo.")
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=365, freq="D")
    df = pd.DataFrame({
        "date": dates,
        "revenue": np.random.normal(10000, 2000, 365).clip(2000),
        "units_sold": np.random.poisson(150, 365),
        "region": np.random.choice(
            ["North", "South", "East", "West"], 365
        ),
        "product": np.random.choice(
            ["Widget A", "Widget B", "Gadget X"], 365
        ),
    })
    return df


def analyze_data(df):
    """Run pandas analysis and return results as a string."""
    sections = []

    sections.append("DATASET OVERVIEW")
    sections.append(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    sections.append(f"Columns: {', '.join(df.columns.tolist())}")

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if numeric_cols:
        sections.append("\nSUMMARY STATISTICS")
        sections.append(df[numeric_cols].describe().round(2).to_string())

    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in cat_cols:
        sections.append(f"\nVALUE COUNTS: {col}")
        sections.append(df[col].value_counts().to_string())

    for col in df.select_dtypes(include="object").columns:
        try:
            df[col] = pd.to_datetime(df[col])
        except (ValueError, TypeError):
            pass

    date_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()
    if date_cols and numeric_cols:
        date_col = date_cols[0]
        sections.append(f"\nMONTHLY TRENDS (grouped by {date_col})")
        monthly = df.set_index(date_col).resample("M")[numeric_cols].mean()
        sections.append(monthly.round(2).to_string())

        for col in numeric_cols:
            first_half = df[col].iloc[:len(df) // 2].mean()
            second_half = df[col].iloc[len(df) // 2:].mean()
            pct_change = ((second_half - first_half) / first_half) * 100
            direction = "increased" if pct_change > 0 else "decreased"
            sections.append(
                f"Trend: {col} {direction} by {abs(pct_change):.1f}%"
            )

    if len(numeric_cols) >= 2:
        sections.append("\nCORRELATION MATRIX")
        sections.append(df[numeric_cols].corr().round(3).to_string())

    return "\n".join(sections)


def generate_report(analysis_text):
    """Send pandas analysis to OpenAI for a natural language report."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.3,
        max_tokens=1000,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a senior data analyst writing a summary report "
                    "for a non-technical stakeholder. Based on the data "
                    "analysis provided, write a clear report that: "
                    "1) Highlights the most important findings, "
                    "2) Points out notable trends, "
                    "3) Suggests 2-3 areas for further investigation. "
                    "Use plain English. Reference specific numbers. "
                    "Keep it under 300 words."
                )
            },
            {
                "role": "user",
                "content": (
                    "Here are the results of our data analysis. "
                    "Please write a summary report:\n\n"
                    f"{analysis_text}"
                )
            }
        ]
    )
    return response.choices[0].message.content


def main():
    filepath = sys.argv[1] if len(sys.argv) > 1 else None

    df = load_data(filepath)
    print(f"Loaded {len(df)} rows.\n")

    print("Running analysis...")
    analysis = analyze_data(df)
    print(analysis)

    print("\n" + "=" * 60)
    print("AI-GENERATED REPORT:")
    print("=" * 60 + "\n")
    report = generate_report(analysis)
    print(report)

    with open("report_output.md", "w") as f:
        f.write(f"# Data Analysis Report\n\n{report}\n")
    print("\nReport saved to report_output.md")


if __name__ == "__main__":
    main()
