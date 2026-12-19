
import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from preprocessing import preprocess_text


# --------------------------------
# 1. Load Dataset
# --------------------------------

print("\nLoading Resume Dataset...")

data = pd.read_csv("dataset/resumes.csv")

data = data.dropna(subset=["Resume_Text", "Category"])

X = data["Resume_Text"].apply(preprocess_text)
y = data["Category"]

print("Total Resumes:", len(data))
print("Categories:", y.unique())


# --------------------------------
# 2. Check Dataset
# --------------------------------

if y.nunique() < 2:
    raise ValueError("At least two categories are required.")

if y.value_counts().min() < 2:
    raise ValueError(
        "Each category needs at least two resumes."
    )


# --------------------------------
# 3. Split Dataset
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.5,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# --------------------------------
# 4. Define ML Models
# --------------------------------

models = {

    "Naive Bayes": MultinomialNB(),

    "SVM": SVC(
        kernel="linear",
        probability=True,
        random_state=42
    ),

    "MLP": MLPClassifier(
    hidden_layer_sizes=(50,),
    max_iter=1000,
    random_state=42,
    early_stopping=False
)
}


# --------------------------------
# 5. Train and Evaluate
# --------------------------------

results = {}

best_score = -1
best_model = None
best_name = ""

os.makedirs("models", exist_ok=True)

for name, classifier in models.items():

    print("\n================================")
    print("Training:", name)
    print("================================")

    pipeline = Pipeline([

        (
            "tfidf",
            TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2)
            )
        ),

        (
            "classifier",
            classifier
        )

    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    results[name] = {

        "accuracy": round(float(accuracy), 4),

        "precision": round(float(precision), 4),

        "recall": round(float(recall), 4),

        "f1_score": round(float(f1), 4)

    }

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # Select best model
    if f1 > best_score:

        best_score = f1
        best_model = pipeline
        best_name = name


# --------------------------------
# 6. Save Best Model
# --------------------------------

joblib.dump(
    best_model,
    "models/best_model.pkl"
)


# --------------------------------
# 7. Save Model Results
# --------------------------------

with open(
    "models/model_metrics.json",
    "w"
) as file:

    json.dump(
        {
            "best_model": best_name,
            "results": results
        },
        file,
        indent=4
    )


# --------------------------------
# 8. Final Output
# --------------------------------

print("\n================================")
print("MODEL TRAINING COMPLETED")
print("================================")

print("Best Model:", best_name)

print("Best F1 Score:", best_score)

print("Model Saved Successfully!")
