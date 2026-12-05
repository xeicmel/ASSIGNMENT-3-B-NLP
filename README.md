# EVALUATING LLMS IN DETECTING POLITENESS IN MALAYSIA TIKTOK COMMENTS

## Project Overview

This project focuses on evaluating and comparing Traditional Machine Learning models and Large Language Models (LLMs) for detecting politeness in Malaysian TikTok comments.

The classification task categorises comments into two classes:
- Polite
- Impolite

## Dataset

The dataset consists of 549 Malaysian TikTok comments.

| Label | Number of Comments |
|---|---:|
| Polite | 305 |
| Impolite | 244 |
| **Total** | **549** |

The dataset was divided into training and testing sets using an 80:20 stratified split.

- Training set: 439 comments
- Testing set: 110 comments

## Methodology

1. Dataset inspection and preparation
2. Data cleaning and label selection
3. Train-test splitting (80:20)
4. TF-IDF feature extraction
5. Machine Learning model training
6. LLM implementation using Ollama
7. Model evaluation and comparison
8. Prototype development

## Models Evaluated

### Traditional Machine Learning
- Multinomial Naive Bayes
- Logistic Regression

### Large Language Models (LLMs)
- Qwen 2.5 1.5B
- Qwen 2.5 3B

Both Qwen models were executed locally using Ollama.

## Feature Extraction

TF-IDF (Term Frequency–Inverse Document Frequency) was used to convert text comments into numerical features for traditional Machine Learning models.

The LLMs received the original TikTok comments directly through a classification prompt without TF-IDF feature extraction.

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Experimental Results

| Model | Accuracy | Weighted F1-score |
|---|---:|---:|
| Multinomial Naive Bayes | 89.09% | 0.8903 |
| Logistic Regression | 85.45% | 0.8499 |
| Qwen 2.5 1.5B | 77.27% | 0.7665 |
| Qwen 2.5 3B | 80.91% | 0.8061 |

### Results and Findings

Multinomial Naive Bayes achieved the highest accuracy of 89.09%, making it the best-performing model in this experiment.

Qwen 2.5 3B performed better than Qwen 2.5 1.5B, with an accuracy improvement of 3.64 percentage points.

Overall, traditional Machine Learning models achieved higher accuracy than the two tested LLMs on this dataset.

## Technologies Used

- Python 3.12.6
- Pandas
- Scikit-learn
- TF-IDF
- Ollama
- Qwen 2.5
- Python Requests
- Visual Studio Code
- GitHub

## Prototype

A prototype named **TikTok Politeness Detector** was developed to classify Malaysian TikTok comments into Polite or Impolite categories.

The prototype uses Multinomial Naive Bayes, the best-performing model in this experiment.

## Project Scope and Limitations

This project evaluates two traditional Machine Learning models and two locally deployed LLMs using a dataset of 549 Malaysian TikTok comments.

The evaluation was conducted using a single stratified 80:20 train-test split. The findings are limited to the dataset, testing split, prompts, and model configurations used in this experiment.

Further experiments using larger datasets, different prompts, and additional LLMs could provide a broader understanding of LLM performance in politeness detection.
