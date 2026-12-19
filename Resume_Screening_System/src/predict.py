
import joblib

from preprocessing import preprocess_text


# Load the trained model
def load_model():

    model = joblib.load("models/best_model.pkl")

    return model


# Predict resume category
def predict_resume(text):

    model = load_model()

    # Preprocess resume text
    cleaned_text = preprocess_text(text)

    # Predict job category
    prediction = model.predict([cleaned_text])[0]

    # Calculate probabilities
    probabilities = model.predict_proba(
        [cleaned_text]
    )[0]

    # Get all categories
    categories = model.classes_

    # Calculate confidence
    confidence = max(probabilities) * 100

    # Store category scores
    scores = {}

    for category, probability in zip(
        categories,
        probabilities
    ):

        scores[category] = round(
            probability * 100, 2
        )

    return prediction, confidence, scores


# Test prediction
if __name__ == "__main__":

    sample_resume = """
    Experienced Python developer.
    Knowledge of machine learning,
    artificial intelligence, pandas,
    numpy and data science.
    """

    category, confidence, scores = predict_resume(
        sample_resume
    )

    print("\n================================")
    print("RESUME SCREENING RESULT")
    print("================================")

    print("Predicted Category:", category)

    print("Confidence:", round(confidence, 2), "%")

    print("\nCategory Scores:")

    for name, score in scores.items():

        print(name, ":", score, "%")
