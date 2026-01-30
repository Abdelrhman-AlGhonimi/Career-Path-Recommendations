# ============================================================
# data_analysis_pipeline.py
# Complete Reusable Data Analysis Pipeline
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set(style="whitegrid")

# ============================================================
# 1. Load Data
# ============================================================
def load_data(file_path: str) -> pd.DataFrame:
    """
    Load dataset from CSV or Excel
    """
    if file_path.endswith(".xlsx"):
        df = pd.read_excel(file_path)
    elif file_path.endswith(".csv"):
        df = pd.read_csv(file_path)
    else:
        raise ValueError("Unsupported file format")

    return df


# ============================================================
# 2. Data Cleaning
# ============================================================
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and preprocess the dataset
    """

    # Standardize column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("/", "_")
    )

    # Drop duplicates
    df = df.drop_duplicates()

    # Handle missing values
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = (
                df[col]
                .fillna("unknown")
                .astype(str)
                .str.strip()
                .str.lower()
            )
        else:
            df[col] = df[col].fillna(df[col].median())

    # Ensure CGPA column is numeric
    df["cgpa_percentage"] = pd.to_numeric(
        df["cgpa_percentage"], errors="coerce"
    )
    df["cgpa_percentage"].fillna(
        df["cgpa_percentage"].median(), inplace=True
    )

    return df


# ============================================================
# 3. Feature Engineering
# ============================================================
def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features
    """

    df["num_skills"] = df["skills"].apply(
        lambda x: len(str(x).split(","))
    )

    df["num_certifications"] = df["certifications"].apply(
        lambda x: len(str(x).split(","))
    )

    return df


# ============================================================
# 4. Exploratory Data Analysis (EDA)
# ============================================================
def run_eda(df: pd.DataFrame) -> dict:
    """
    Generate insights from dataset
    """

    insights = {
        "total_rows": df.shape[0],
        "total_columns": df.shape[1],
        "avg_cgpa": round(df["cgpa_percentage"].mean(), 2),
        "min_cgpa": df["cgpa_percentage"].min(),
        "max_cgpa": df["cgpa_percentage"].max(),
        "top_careers": df["recommended_career"]
            .value_counts()
            .head(10)
            .to_dict(),
        "education_distribution": df["education_level"]
            .value_counts()
            .to_dict(),
    }

    return insights


# ============================================================
# 5. Visualization
# ============================================================
def generate_visualizations(
    df: pd.DataFrame,
    output_dir: str = "outputs/figures"
):
    """
    Generate and save all visualizations
    """

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Education Level Distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(y=df["education_level"])
    plt.title("Education Level Distribution")
    plt.savefig(f"{output_dir}/education_distribution.png")
    plt.close()

    # Top Careers
    plt.figure(figsize=(10, 6))
    df["recommended_career"].value_counts().head(10).plot(kind="bar")
    plt.title("Top 10 Recommended Careers")
    plt.ylabel("Count")
    plt.savefig(f"{output_dir}/top_careers.png")
    plt.close()

    # CGPA Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df["cgpa_percentage"], bins=20, kde=True)
    plt.title("CGPA Distribution")
    plt.savefig(f"{output_dir}/cgpa_distribution.png")
    plt.close()

    # CGPA vs Career
    plt.figure(figsize=(12, 6))
    sns.boxplot(
        x="recommended_career",
        y="cgpa_percentage",
        data=df
    )
    plt.xticks(rotation=45)
    plt.title("CGPA vs Recommended Career")
    plt.savefig(f"{output_dir}/cgpa_vs_career.png")
    plt.close()


# ============================================================
# 6. Generate TXT Report
# ============================================================
def generate_text_report(
    insights: dict,
    output_dir: str = "outputs/reports"
):
    """
    Generate EDA text report
    """

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    report_path = f"{output_dir}/eda_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("Career Path Dataset - EDA Report\n")
        file.write("=" * 45 + "\n\n")

        file.write(f"Total Rows: {insights['total_rows']}\n")
        file.write(f"Total Columns: {insights['total_columns']}\n")
        file.write(f"Average CGPA: {insights['avg_cgpa']}\n")
        file.write(f"Min CGPA: {insights['min_cgpa']}\n")
        file.write(f"Max CGPA: {insights['max_cgpa']}\n\n")

        file.write("Top Recommended Careers:\n")
        for career, count in insights["top_careers"].items():
            file.write(f"- {career}: {count}\n")

        file.write("\nEducation Level Distribution:\n")
        for level, count in insights["education_distribution"].items():
            file.write(f"- {level}: {count}\n")

    return report_path


# ============================================================
# 7. Generate HTML Report
# ============================================================
def generate_html_report(
    insights: dict,
    output_dir: str = "outputs/reports"
):
    """
    Generate EDA HTML report
    """

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    report_path = f"{output_dir}/eda_report.html"

    html_content = f"""
    <html>
    <head>
        <title>EDA Report</title>
        <style>
            body {{ font-family: Arial; margin: 40px; }}
            h1 {{ color: #2c3e50; }}
            h2 {{ color: #34495e; }}
        </style>
    </head>
    <body>

        <h1>Career Path Dataset – EDA Report</h1>

        <h2>Dataset Overview</h2>
        <ul>
            <li>Total Rows: {insights['total_rows']}</li>
            <li>Total Columns: {insights['total_columns']}</li>
            <li>Average CGPA: {insights['avg_cgpa']}</li>
            <li>Min CGPA: {insights['min_cgpa']}</li>
            <li>Max CGPA: {insights['max_cgpa']}</li>
        </ul>

        <h2>Top Recommended Careers</h2>
        <ul>
            {''.join(f"<li>{k}: {v}</li>" for k, v in insights['top_careers'].items())}
        </ul>

        <h2>Education Level Distribution</h2>
        <ul>
            {''.join(f"<li>{k}: {v}</li>" for k, v in insights['education_distribution'].items())}
        </ul>

        <h2>Generated Visualizations</h2>
        <ul>
            <li>Education Distribution</li>
            <li>Top Careers</li>
            <li>CGPA Distribution</li>
            <li>CGPA vs Career</li>
        </ul>

    </body>
    </html>
    """

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(html_content)

    return report_path


# ============================================================
# 8. Full Pipeline
# ============================================================
def run_pipeline(file_path: str) -> dict:
    """
    Execute full reusable pipeline
    """

    df = load_data(file_path)
    df = clean_data(df)
    df = feature_engineering(df)

    insights = run_eda(df)

    generate_visualizations(df)
    text_report = generate_text_report(insights)
    html_report = generate_html_report(insights)

    insights["text_report_path"] = text_report
    insights["html_report_path"] = html_report

    return insights
