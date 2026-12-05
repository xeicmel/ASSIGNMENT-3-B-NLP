
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("dataset_detecting_politeness (1).csv")

data = df[["Original TikTok Comment", "Label"]].copy()

X = data["Original TikTok Comment"]
y = data["Label"]

print("Dataset Shape:", data.shape)

# ==========================================
# 2. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", len(X_train))
print("Testing Data:", len(X_test))

# ==========================================
# 3. TF-IDF FEATURE EXTRACTION
# ==========================================

vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\nTraining TF-IDF Shape:", X_train_tfidf.shape)
print("Testing TF-IDF Shape:", X_test_tfidf.shape)

# ==========================================
# 4. DEFINE MACHINE LEARNING MODELS
# ==========================================

models = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000)
}

results = []

# ==========================================
# 5. EVALUATE MACHINE LEARNING MODELS
# ==========================================

for model_name, model in models.items():

    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_test_tfidf)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, average="weighted"
        ),
        "Recall": recall_score(
            y_test, predictions, average="weighted"
        ),
        "F1-score": f1_score(
            y_test, predictions, average="weighted"
        )
    })

    print(f"\n{model_name}")
    print("Confusion Matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=["Impolite", "Polite"]
    ))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

# ==========================================
# 6. EVALUATE OLLAMA LLM MODELS
# ==========================================

llm_files = {
    "Qwen 2.5 1.5B": "ollama_predictions.csv",
    "Qwen 2.5 3B": "ollama_predictions_3b.csv"
}

for model_name, filename in llm_files.items():

    llm_df = pd.read_csv(filename)

    actual = llm_df["Actual Label"]
    predicted = llm_df["LLM Prediction"]

    # Validate predictions
    valid_labels = {"Polite", "Impolite"}

    if len(llm_df) != 110:
        raise ValueError(
            f"{filename} must contain 110 predictions."
        )

    if not set(predicted).issubset(valid_labels):
        raise ValueError(
            f"Invalid or error predictions found in {filename}."
        )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(
            actual, predicted, average="weighted"
        ),
        "Recall": recall_score(
            actual, predicted, average="weighted"
        ),
        "F1-score": f1_score(
            actual, predicted, average="weighted"
        )
    })

    print(f"\n{model_name}")
    print("Confusion Matrix:")
    print(confusion_matrix(
        actual,
        predicted,
        labels=["Impolite", "Polite"]
    ))

    print("\nClassification Report:")
    print(classification_report(actual, predicted))

# ==========================================
# 7. FINAL MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

print("\n==========================================")
print("FINAL MODEL EVALUATION")
print("==========================================")

print(results_df.round(4).to_string(index=False))

# ==========================================
# 8. SAVE FINAL RESULTS
# ==========================================

results_df.to_csv(
    "final_model_comparison.csv",
    index=False
)

print("\nFinal results saved to:")
print("final_model_comparison.csv")

print("\nEvaluation Completed Successfully!")
