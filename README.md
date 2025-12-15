# Fake-News-Detection-in-Urdu-Language-Using-BERT-Based-Deep-Learning-Models
## Project Overview

This project focuses on detecting fake news using a BERT-based deep learning model. The system classifies news articles as Fake or Real by leveraging contextual embeddings from transformer architecture. The goal is to build an accurate and interpretable fake news detection system with an F1-score of at least 85%.

## Objectives

Detect fake news using transformer-based language models

Fine-tune BERT for binary text classification

Evaluate performance using standard NLP metrics

Analyze model errors and interpret predictions

## Datasets

The project uses publicly available dataset:

Ax-to-Grind (Urdu)

Data Format: CSV / JSON
Labels: Fake, Real
Dataset Size: Approximately 10,083 samples.

## Methodology

Data Collection – Gather news articles from multiple datasets

Data Preprocessing – Text cleaning, tokenization, padding, stopword removal

Data Augmentation – Handle class imbalance using oversampling / SMOTE

Feature Extraction – Contextual embeddings using BERT

Model Training – Fine-tuning BERT with a classification head

Validation & Evaluation – Performance measurement using standard metrics

Error Analysis & Interpretability – LIME, SHAP, and attention analysis

## Model Architecture

Input: Tokenized text (max length = 256)

Encoder: BERT-base

Classification Head: Dense layer + Softmax

Output: Binary classification (Fake / Real)

## Training Details

Loss Function: Cross-Entropy Loss

Optimizer: AdamW

Learning Rate: 2e-5

Batch Size: 16

Epochs: 5

Regularization: Dropout (0.1–0.3)

## Evaluation Metrics

Accuracy

Precision

Recall

F1-score

Confusion Matrix

Target performance: F1-score ≥ 0.85

## Libraries Used

Pandas, NumPy, NLTK, re, scikit-learn, PyTorch, HuggingFace Transformers, Matplotlib, Seaborn, TensorBoard

## Tools & Environment

Python 3.x

PyTorch

HuggingFace Transformers

Kaggle GPU(NVIDIA T4) / VS Code

## Results

The proposed BERT-based model effectively captures contextual information from news articles and demonstrates strong performance in detecting fake news across multilingual datasets, including Urdu.
