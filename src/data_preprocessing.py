import pandas as pd
import os

# File paths
RAW_DATA_PATH = "data/raw/pumpkin_seed.csv"   # make sure name matches exactly
PROCESSED_DATA_PATH = "data/processed/cleaned_data.csv"


def preprocess_data():
    print("Loading raw dataset...")

    # Load dataset
    df = pd.read_csv(RAW_DATA_PATH)

    print("Dataset loaded successfully!")
    print("Original Shape:", df.shape)

    # -----------------------------
    # 1. Remove Duplicates
    # -----------------------------
    df.drop_duplicates(inplace=True)

    # -----------------------------
    # 2. Handle Missing Values
    # -----------------------------
    print("\nMissing values before cleaning:")
    print(df.isnull().sum())

    df.dropna(inplace=True)

    print("\nMissing values after cleaning:")
    print(df.isnull().sum())

    # -----------------------------
    # 3. Encode Target Column
    # -----------------------------
    if "Class" in df.columns:
        df["Class"] = df["Class"].astype("category").cat.codes
        print("\nTarget column encoded successfully!")

    # -----------------------------
    # 4. Save Cleaned Data
    # -----------------------------
    os.makedirs("data/processed", exist_ok=True)

    df.to_csv(PROCESSED_DATA_PATH, index=False)

    print("\nPreprocessing Completed Successfully!")
    print("Cleaned file saved at:", PROCESSED_DATA_PATH)


if __name__ == "__main__":
    preprocess_data()
