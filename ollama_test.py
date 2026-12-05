
import requests

# Ollama API URL
url = "http://localhost:11434/api/chat"

# Test comment
comment = "terima kasih banyak sebab sudi membantu"

# Prompt
prompt = f"""
You are a politeness classification system for Malaysian TikTok comments.

Classify the following comment into exactly one category:
- Polite
- Impolite

Consider Malay, English, slang, informal language and mixed-language comments.

Comment: {comment}

Return only one label: Polite or Impolite.
"""

# Send request to Ollama
response = requests.post(
    url,
    json={
        "model": "qwen2.5:1.5b",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "stream": False,
        "options": {
            "temperature": 0
        }
    }
)

# Display prediction
result = response.json()
prediction = result["message"]["content"].strip()

print("Original Comment:", comment)
print("LLM Prediction:", prediction)
