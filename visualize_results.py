
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix

# Load final comparison results
df = pd.read_csv("final_model_comparison.csv")

# ==================================
# 1. ACCURACY COMPARISON
# ==================================

plt.figure(figsize=(10, 6))

plt.bar(df["Model"], df["Accuracy"] * 100)

plt.title("Accuracy Comparison of Four Models")
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig("accuracy_comparison.png")
plt.show()

# ==================================
# 2. METRICS COMPARISON
# ==================================

metrics = ["Precision", "Recall", "F1-score"]

df.plot(
    x="Model",
    y=metrics,
    kind="bar",
    figsize=(11, 6)
)

plt.title("Performance Metrics Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig("metrics_comparison.png")
plt.show()

# ==================================
# 3. CONFUSION MATRICES
# ==================================

llm_files = {
    "Qwen 2.5 1.5B": "ollama_predictions.csv",
    "Qwen 2.5 3B": "ollama_predictions_3b.csv"
}

confusion_data = {
    "Multinomial Naive Bayes": (
        [[41, 8], [4, 57]]
    ),
    "Logistic Regression": (
        [[34, 15], [1, 60]]
    )
}

for model_name, filename in llm_files.items():

    data = pd.read_csv(filename)

    cm = confusion_matrix(
        data["Actual Label"],
        data["LLM Prediction"],
        labels=["Impolite", "Polite"]
    )

    confusion_data[model_name] = cm

for model_name, cm in confusion_data.items():

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Impolite", "Polite"],
        yticklabels=["Impolite", "Polite"]
    )

    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    filename = (
        model_name.lower()
        .replace(" ", "_")
        .replace(".", "")
        + "_confusion_matrix.png"
    )

    plt.savefig(filename)
    plt.show()

print("\nAll visualizations generated successfully!")
