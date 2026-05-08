import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PAIRPLOT_SAMPLE_SIZE = 3000
CSV_PATH = "medical_students_dataset.csv"
BINARY_COLS = ["Gender", "Diabetes", "Smoking"]


def merge_paired_halves(df):
    if len(df) % 2 != 0:
        raise ValueError("Datasaettet skal have et lige antal raekker for parvis halvdel-merge.")

    half = len(df) // 2
    first_half = df.iloc[:half].reset_index(drop=True)
    second_half = df.iloc[half:].reset_index(drop=True)

    merged_rows = []
    compatible_pairs = 0
    conflicting_pairs = 0

    for row_index in range(half):
        first_row = first_half.iloc[row_index]
        second_row = second_half.iloc[row_index]

        has_conflict = False
        for col in df.columns:
            first_value = first_row[col]
            second_value = second_row[col]
            if pd.notna(first_value) and pd.notna(second_value) and first_value != second_value:
                has_conflict = True
                break

        if has_conflict:
            conflicting_pairs += 1
            if first_row.notna().sum() >= second_row.notna().sum():
                merged_rows.append(first_row.to_dict())
            else:
                merged_rows.append(second_row.to_dict())
            continue

        compatible_pairs += 1
        merged_row = first_row.copy()
        for col in df.columns:
            if pd.isna(merged_row[col]) and pd.notna(second_row[col]):
                merged_row[col] = second_row[col]
        merged_rows.append(merged_row.to_dict())

    merged_df = pd.DataFrame(merged_rows, columns=df.columns)

    print("Parvis halvdel-merge faerdig for merged datasaettet.")
    print(f"Raekker foer: {len(df)}")
    print(f"Raekker efter: {len(merged_df)}")
    print(f"Konfliktfrie par merged: {compatible_pairs}")
    print(f"Par med konflikt: {conflicting_pairs}")

    return merged_df


def plot_dataset(df, label):
    numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col not in BINARY_COLS]

    count = (df["BMI"] < 15).sum()
    print(f"{label}: antal personer med BMI under 15 = {count}")
    print(f"{label}: antal raekker = {len(df)}")

    plt.figure(figsize=(12, 4))
    for i, col in enumerate(BINARY_COLS, 1):
        plt.subplot(1, len(BINARY_COLS), i)
        sns.countplot(x=col, data=df)
        plt.title(col)
    plt.suptitle(f"Binaere features ({label})")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(6, 4))
    sns.countplot(x="Blood Type", data=df, order=df["Blood Type"].value_counts().index)
    plt.title(f"Blood Type fordeling ({label})")
    plt.tight_layout()
    plt.show()

    n_cols = 3
    n_rows = int(np.ceil(len(numeric_cols) / n_cols))

    plt.figure(figsize=(15, 4 * n_rows))
    for i, col in enumerate(numeric_cols, 1):
        plt.subplot(n_rows, n_cols, i)
        sns.histplot(df[col], kde=True)
    plt.suptitle(f"Histogrammer af numeriske features ({label})")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(15, 4 * n_rows))
    for i, col in enumerate(numeric_cols, 1):
        plt.subplot(n_rows, n_cols, i)
        sns.boxplot(x=df[col])
        plt.title(col)
    plt.suptitle(f"Boxplots af numeriske features ({label})")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(12, 6))
    sns.heatmap(df.isnull(), cbar=False)
    plt.title(f"Missing data heatmap ({label})")
    plt.show()

    missing_percent = df.isnull().mean() * 100
    plt.figure(figsize=(8, 6))
    missing_percent.sort_values().plot(kind="barh")
    plt.title(f"Procent manglende data pr. feature ({label})")
    plt.xlabel("Procent (%)")
    plt.show()

    plt.figure(figsize=(10, 8))
    sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm")
    plt.title(f"Korrelation mellem numeriske features ({label})")
    plt.show()

    pairplot_df = df[numeric_cols].dropna()
    pairplot_n = min(PAIRPLOT_SAMPLE_SIZE, len(pairplot_df))
    if pairplot_n > 1:
        pairplot_df = pairplot_df.sample(n=pairplot_n, random_state=42)
        sns.pairplot(pairplot_df, corner=True, plot_kws={"s": 12, "alpha": 0.35})
        plt.suptitle(f"Pairplot ({label})", y=1.02)
        plt.show()


raw_df = pd.read_csv(CSV_PATH).reset_index(drop=True)
merged_df = merge_paired_halves(raw_df.copy())

plot_dataset(raw_df, "raat datasaet")
plot_dataset(merged_df, "merged datasaet")
