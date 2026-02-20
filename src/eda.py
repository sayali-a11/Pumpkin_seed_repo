import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

PROCESSED_DATA_PATH = "data/processed/cleaned_data.csv"


# --------------------------------------------------
# 1️⃣ BASIC EDA
# --------------------------------------------------
def perform_eda():
    print("Loading cleaned dataset...")
    df = pd.read_csv(PROCESSED_DATA_PATH)

    print("\nDataset Loaded Successfully!")
    print("Shape of dataset:", df.shape)

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nStatistical Summary:")
    print(df.describe())

    if "Class" in df.columns:
        print("\nClass Distribution:")
        print(df["Class"].value_counts())

    os.makedirs("reports/figures", exist_ok=True)

    print("\nGenerating Correlation Heatmap...")
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), cmap="coolwarm")
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.savefig("reports/figures/correlation_heatmap.png")
    plt.close()

    print("Basic EDA Completed!")


# --------------------------------------------------
# 2️⃣ UNIVARIATE ANALYSIS
# --------------------------------------------------
def univariate_analysis():
    print("\nStarting Univariate Analysis...")
    df = pd.read_csv(PROCESSED_DATA_PATH)

    os.makedirs("reports/figures/univariate", exist_ok=True)

    for column in df.columns:
        # Distribution Plot
        plt.figure()
        sns.histplot(df[column], kde=True)
        plt.title(f"Distribution of {column}")
        plt.savefig(f"reports/figures/univariate/{column}_distribution.png")
        plt.close()

        # Boxplot
        plt.figure()
        sns.boxplot(x=df[column])
        plt.title(f"Boxplot of {column}")
        plt.savefig(f"reports/figures/univariate/{column}_boxplot.png")
        plt.close()

    print("Univariate Analysis Completed!")


# --------------------------------------------------
# 3️⃣ BIVARIATE ANALYSIS
# --------------------------------------------------
def bivariate_analysis():
    print("\nStarting Bivariate Analysis...")
    df = pd.read_csv(PROCESSED_DATA_PATH)

    os.makedirs("reports/figures/bivariate", exist_ok=True)

    # Pairplot (may take some time)
    sns.pairplot(df, hue="Class")
    plt.savefig("reports/figures/bivariate/pairplot.png")
    plt.close()

    # Feature vs Target
    for column in df.columns:
        if column != "Class":
            plt.figure()
            sns.boxplot(x="Class", y=column, data=df)
            plt.title(f"{column} vs Class")
            plt.savefig(f"reports/figures/bivariate/{column}_vs_class.png")
            plt.close()

    print("Bivariate Analysis Completed!")


# --------------------------------------------------
# 4️⃣ MULTIVARIATE ANALYSIS
# --------------------------------------------------
def multivariate_analysis():
    print("\nStarting Multivariate Analysis...")
    df = pd.read_csv(PROCESSED_DATA_PATH)

    os.makedirs("reports/figures/multivariate", exist_ok=True)

    # Correlation Heatmap with annotation
    plt.figure(figsize=(12, 10))
    sns.heatmap(df.corr(), annot=True, cmap="viridis")
    plt.title("Detailed Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("reports/figures/multivariate/detailed_correlation_heatmap.png")
    plt.close()

    # Scatterplot matrix alternative (subset for clarity)
    sample_df = df.sample(min(500, len(df)), random_state=42)
    sns.pairplot(sample_df, hue="Class")
    plt.savefig("reports/figures/multivariate/sample_pairplot.png")
    plt.close()

    print("Multivariate Analysis Completed!")


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------
if __name__ == "__main__":
    perform_eda()
    univariate_analysis()
    bivariate_analysis()
    multivariate_analysis()

    print("\nAll EDA Steps Completed Successfully!")
