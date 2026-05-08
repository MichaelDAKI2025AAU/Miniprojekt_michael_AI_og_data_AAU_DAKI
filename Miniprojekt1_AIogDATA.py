import os
from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
TARGET_COL = "Diabetes"
SAMPLE_SIZE = 200000


def print_duplicate_examples(df, max_examples=5):
    duplicate_mask = df["Student ID"].notna() & df["Student ID"].duplicated(keep=False)
    duplicate_df = df.loc[duplicate_mask].copy()

    if duplicate_df.empty:
        print("Ingen dubletter fundet for Student ID.")
        return

    id_counts = duplicate_df["Student ID"].value_counts()
    duplicated_ids = id_counts[id_counts >= 2].index

    print("\nDubletkontrol for Student ID")
    print(f"Unikke dublerede Student ID'er: {len(duplicated_ids)}")
    print("Viser eksempler, hvor overlappende ikke-manglende vaerdier er ens:\n")

    shown = 0
    for student_id in duplicated_ids:
        group = duplicate_df.loc[duplicate_df["Student ID"] == student_id]
        if len(group) < 2:
            continue

        first_row = group.iloc[0]
        second_row = group.iloc[1]
        overlapping_equal = True

        for col in df.columns:
            first_value = first_row[col]
            second_value = second_row[col]
            if pd.notna(first_value) and pd.notna(second_value) and first_value != second_value:
                overlapping_equal = False
                break

        if not overlapping_equal:
            continue

        print(f"Eksempel {shown + 1}: Student ID = {student_id}")
        print(group.head(2).to_string(index=False))
        print()

        shown += 1
        if shown >= max_examples:
            break

    if shown == 0:
        print("Ingen dubletpar med ens overlappende vaerdier blev fundet.")


def print_missing_student_id_examples(df, max_examples=5):
    non_id_columns = [col for col in df.columns if col != "Student ID"]
    exact_duplicate_mask = df.duplicated(subset=non_id_columns, keep=False)
    exact_duplicates = df.loc[exact_duplicate_mask].copy()

    if exact_duplicates.empty:
        print("\nIngen eksakte dubletter fundet uden brug af Student ID.")
        return

    normalized = exact_duplicates[non_id_columns].astype(object).where(
        exact_duplicates[non_id_columns].notna(),
        "__MISSING__",
    )
    exact_duplicates["_row_signature"] = pd.util.hash_pandas_object(
        normalized,
        index=False,
    )

    print("\nEksakte dubletter uden brug af Student ID")

    shown_one_missing = 0
    print("\nEksempler hvor Student ID mangler i den ene raekke:\n")
    for _, group in exact_duplicates.groupby("_row_signature", sort=False):
        has_missing_id = group["Student ID"].isna().any()
        has_present_id = group["Student ID"].notna().any()
        if not (has_missing_id and has_present_id):
            continue

        example_group = pd.concat(
            [
                group.loc[group["Student ID"].notna()].head(1),
                group.loc[group["Student ID"].isna()].head(1),
            ]
        )
        print(f"Eksempel {shown_one_missing + 1}:")
        print(example_group.drop(columns="_row_signature").to_string(index=False))
        print()

        shown_one_missing += 1
        if shown_one_missing >= max_examples:
            break

    if shown_one_missing == 0:
        print("Ingen eksempler fundet.")

    shown_both_missing = 0
    print("Eksempler hvor Student ID mangler i begge raekker:\n")
    for _, group in exact_duplicates.groupby("_row_signature", sort=False):
        if not (group["Student ID"].isna().all() and len(group) >= 2):
            continue

        print(f"Eksempel {shown_both_missing + 1}:")
        print(group.head(2).drop(columns="_row_signature").to_string(index=False))
        print()

        shown_both_missing += 1
        if shown_both_missing >= max_examples:
            break

    if shown_both_missing == 0:
        print("Ingen eksempler fundet.")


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

        conflict_columns = []
        for col in df.columns:
            first_value = first_row[col]
            second_value = second_row[col]
            if pd.notna(first_value) and pd.notna(second_value) and first_value != second_value:
                conflict_columns.append(col)

        if conflict_columns:
            conflicting_pairs += 1
            first_non_missing = first_row.notna().sum()
            second_non_missing = second_row.notna().sum()
            if first_non_missing >= second_non_missing:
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

    print("\nParvis halvdel-merge faerdig.")
    print(f"Raekker foer: {len(df)}")
    print(f"Raekker efter: {len(merged_df)}")
    print(f"Konfliktfrie par merged: {compatible_pairs}")
    print(f"Par med konflikt, reduceret ved flest observerede vaerdier: {conflicting_pairs}")

    return merged_df


def evaluate_model(model, X_train_data, X_test_data, y_train_data, y_test_data, name):
    start = perf_counter()
    try:
        model.fit(X_train_data, y_train_data)
    except PermissionError:
        if hasattr(model, "n_jobs"):
            model.set_params(n_jobs=1)
            print(f"Parallel fit blev blokeret for {name}; skifter midlertidigt til n_jobs=1.")
            model.fit(X_train_data, y_train_data)
        else:
            raise
    fit_seconds = perf_counter() - start

    y_pred = model.predict(X_test_data)
    y_proba = model.predict_proba(X_test_data)[:, 1] if hasattr(model, "predict_proba") else None

    results = {
        "method": name,
        "accuracy": accuracy_score(y_test_data, y_pred),
        "precision": precision_score(y_test_data, y_pred, pos_label="Yes", zero_division=0),
        "recall": recall_score(y_test_data, y_pred, pos_label="Yes", zero_division=0),
        "f1": f1_score(y_test_data, y_pred, pos_label="Yes", zero_division=0),
        "fit_seconds": round(fit_seconds, 2),
    }
    if y_proba is not None:
        results["roc_auc"] = roc_auc_score((y_test_data == "Yes").astype(int), y_proba)
    return results


def plot_metric_results(results_df, simple_preprocess_seconds, knn_preprocess_seconds):
    metric_columns = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    ax = results_df.plot(
        x="method",
        y=metric_columns,
        kind="bar",
        figsize=(12, 6),
    )
    ax.set_title("Modelmetrikker for imputationsmetoder")
    ax.set_xlabel("Metode")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.show()

    timing_df = pd.DataFrame(
        {
            "Metode": [
                "Simple preprocess",
                "KNN preprocess",
                "SimpleImputer + LogReg",
                "KNNImputer + LogReg",
                "SimpleImputer + RF",
                "KNNImputer + RF",
            ],
            "Sekunder": [
                simple_preprocess_seconds,
                knn_preprocess_seconds,
                results_df.loc[results_df["method"] == "SimpleImputer + LogReg", "fit_seconds"].iloc[0],
                results_df.loc[results_df["method"] == "KNNImputer + LogReg", "fit_seconds"].iloc[0],
                results_df.loc[results_df["method"] == "SimpleImputer + RF", "fit_seconds"].iloc[0],
                results_df.loc[results_df["method"] == "KNNImputer + RF", "fit_seconds"].iloc[0],
            ],
        }
    )

    ax = timing_df.plot(
        x="Metode",
        y="Sekunder",
        kind="bar",
        legend=False,
        figsize=(12, 6),
        color="steelblue",
    )
    ax.set_title("Tidsforbrug for preprocess og modeltraening")
    ax.set_xlabel("Metode")
    ax.set_ylabel("Sekunder")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.show()


print(f"Bruger op til {os.cpu_count()} CPU-traade, hvor bibliotekerne understotter det.")

df = pd.read_csv("medical_students_dataset.csv")
if len(df) > SAMPLE_SIZE:
    df = df.iloc[:SAMPLE_SIZE].copy()
else:
    df = df.copy()
df = df.reset_index(drop=True)
print(df.head(10))
print_duplicate_examples(df)
print_missing_student_id_examples(df)
df = merge_paired_halves(df)

missing_count = df.isna().sum().sort_values(ascending=False)
missing_pct = (df.isna().mean() * 100).sort_values(ascending=False)

missing_summary = pd.DataFrame({
    "missing_count": missing_count,
    "missing_pct": missing_pct,
})

print(missing_summary)

df["Cholesterol_missing"] = df["Cholesterol"].isna().astype(int)
table = pd.crosstab(df["Gender"], df["Cholesterol_missing"])
chi2, p, dof, expected = chi2_contingency(table)
print("Chi2 p-value:", p)

group1 = df[df["Cholesterol_missing"] == 0]["BMI"].dropna()
group2 = df[df["Cholesterol_missing"] == 1]["BMI"].dropna()
stat, p = ttest_ind(group1, group2, equal_var=False)
print("Welch t-test p-value:", p)

X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]

# Drop raekker hvor target mangler
mask = y.notna()
X = X.loc[mask].copy()
y = y.loc[mask].copy()

categorical_features = ["Gender", "Blood Type", "Smoking"]
categorical_features = [col for col in categorical_features if col in X.columns]
numeric_features = [col for col in X.columns if col not in categorical_features]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

numeric_transformer_simple = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler()),
])

categorical_transformer_simple = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocess_simple = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer_simple, numeric_features),
        ("cat", categorical_transformer_simple, categorical_features),
    ],
    remainder="drop",
)

categorical_transformer_knn = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

numeric_transformer_knn = Pipeline(steps=[
    ("imputer", KNNImputer(n_neighbors=5)),
    ("scaler", StandardScaler()),
])

preprocess_knn = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer_knn, numeric_features),
        ("cat", categorical_transformer_knn, categorical_features),
    ],
    remainder="drop",
)

# Fit hver imputering kun en gang, saa vi ikke laver samme tunge arbejde flere gange.
simple_start = perf_counter()
X_train_simple = preprocess_simple.fit_transform(X_train, y_train)
X_test_simple = preprocess_simple.transform(X_test)
simple_preprocess_seconds = perf_counter() - simple_start

knn_start = perf_counter()
X_train_knn = preprocess_knn.fit_transform(X_train, y_train)
X_test_knn = preprocess_knn.transform(X_test)
knn_preprocess_seconds = perf_counter() - knn_start

results = []
results.append(evaluate_model(
    LogisticRegression(max_iter=1000),
    X_train_simple,
    X_test_simple,
    y_train,
    y_test,
    "SimpleImputer + LogReg",
))
results.append(evaluate_model(
    LogisticRegression(max_iter=1000),
    X_train_knn,
    X_test_knn,
    y_train,
    y_test,
    "KNNImputer + LogReg",
))
results.append(evaluate_model(
    RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    X_train_simple,
    X_test_simple,
    y_train,
    y_test,
    "SimpleImputer + RF",
))
results.append(evaluate_model(
    RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    X_train_knn,
    X_test_knn,
    y_train,
    y_test,
    "KNNImputer + RF",
))

results_df = pd.DataFrame(results)
print(results_df)
print(f"Preprocess tid, SimpleImputer: {simple_preprocess_seconds:.2f} sek.")
print(f"Preprocess tid, KNNImputer: {knn_preprocess_seconds:.2f} sek.")
plot_metric_results(results_df, simple_preprocess_seconds, knn_preprocess_seconds)

print(y.value_counts())
print(y.value_counts(normalize=True))
print(df.groupby("Diabetes")["Cholesterol"].mean())
print(df.groupby("Diabetes")["BMI"].mean())
