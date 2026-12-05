
import pandas as pd
import requests
import re
import time

from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("dataset_detecting_politeness (1).csv")

# Select required columns
data = df[["Original TikTok Comment", "Label"]].copy()

# Separate input and target
X = data["Original TikTok Comment"]
y = data["Label"]

# Split dataset (same setup as ML experiments)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Ollama API configuration
url = "http://localhost:11434/api/chat"
model_name = "qwen2.5:1.5b"

# Store predictions
results = []

print("Starting Ollama LLM Evaluation...")
print("Total testing comments:", len(X_test))

# Process each testing comment
for i, (comment, actual_label) in enumerate(
    zip(X_test, y_test), start=1
):

    prompt = f"""
You are a politeness classification system
for Malaysian TikTok comments.

Classify the comment into exactly one category:
Polite or Impolite.

Consider Malay, English, slang, informal language
and mixed-language comments.

Comment: {comment}

Return only one label: Polite or Impolite.
"""

    try:
        response = requests.post(
            url,
            json={
                "model": model_name,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "stream": False,
                "options": {
                    "temperature": 0
                }
            },
            timeout=180
        )

        response.raise_for_status()

        prediction_text = response.json()[
            "message"
        ]["content"].strip()

        # Extract the predicted label
        match = re.search(
            r"\b(Polite|Impolite)\b",
            prediction_text,
            re.IGNORECASE
        )

        if match:
            prediction = match.group(1).capitalize()
        else:
            prediction = "Invalid"

        results.append({
            "Original TikTok Comment": comment,
            "Actual Label": actual_label,
            "LLM Prediction": prediction
        })

        print(f"Comment {i}/110: {prediction}")

    except Exception as e:
        print(f"Error on comment {i}: {e}")

        results.append({
            "Original TikTok Comment": comment,
            "Actual Label": actual_label,
            "LLM Prediction": "Error"
        })

    # Save progress after every comment
    pd.DataFrame(results).to_csv(
        "ollama_predictions.csv",
        index=False
    )

    time.sleep(0.2)

print("\nLLM Evaluation Completed!")
print("Results saved to ollama_predictions.csv")

print("\nPrediction Distribution:")
print(pd.DataFrame(results)["LLM Prediction"].value_counts())
