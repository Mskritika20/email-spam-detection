# Trained Model Artifacts

This directory stores the trained machine learning model and its corresponding TF-IDF vectorizer.

### Model Files

- `spam_classifier.pkl` – Serialized Linear Support Vector Machine (SVM) classifier trained to distinguish between legitimate (ham) and spam emails.
- `tfidf_vectorizer.pkl` – Serialized TF-IDF vectorizer containing the fitted vocabulary and inverse document frequency values used during model training.

### Usage

During prediction:
1. Load the saved TF-IDF vectorizer.
2. Preprocess the incoming email using the same cleaning procedure used during training.
3. Transform the email into numerical TF-IDF features.
4. Load the trained SVM classifier.
5. Generate the classification result.

**Important:** The model and vectorizer must be used together because the classifier expects features generated using the same fitted vectorizer.

These artifacts allow predictions without retraining the model every time.
