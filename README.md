# Email Spam Detection System

A Machine Learning-based email classification system using Natural Language Processing (NLP), TF-IDF feature extraction, and supervised learning algorithms.

The project explores how machine learning can identify unwanted emails by analysing textual patterns in email subjects and bodies. It includes data preprocessing, feature engineering, model development, comparative evaluation, and model serialization.

> **Project status:** Baseline machine learning system implemented. API development and application integration are planned.

---

## 1. Project Overview

Email communication remains vulnerable to unwanted and deceptive messages. Manually identifying spam can be inefficient, making automated text classification a useful approach.

This project develops a binary email classification system that categorises incoming emails into:

- **Ham:** Legitimate emails.
- **Spam:** Unwanted or suspicious emails.

The system uses email subject and body text as input and applies NLP techniques to convert textual information into numerical features that machine learning algorithms can process.

The current implementation establishes a baseline for email classification. It does not yet provide dedicated phishing detection or a three-class classification system.

## 2. Objectives

- Develop an end-to-end machine learning workflow for email classification.
- Apply NLP techniques to process unstructured email text.
- Extract meaningful textual features using TF-IDF.
- Implement and compare multiple supervised learning algorithms.
- Evaluate model performance using classification metrics.
- Serialize the trained model and vectorizer for reuse.
- Establish a foundation for future API and application development.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and evaluation |
| TF-IDF | Text feature extraction |
| Regular Expressions | Text cleaning |
| Matplotlib | Data visualization |
| Joblib | Model serialization |
| Google Colab | Development environment |
| Git & GitHub | Version control and project hosting |

## 4. System Architecture

The project follows two primary workflows.

### Model
