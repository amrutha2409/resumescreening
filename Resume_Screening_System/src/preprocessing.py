
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
nltk.download("stopwords")
nltk.download("wordnet")

# Initialize NLP tools
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def preprocess_text(text):

    # Convert text to lowercase
    text = str(text).lower()

    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Split text into words
    words = text.split()

    # Remove stopwords and perform lemmatization
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    # Return cleaned text
    return " ".join(words)


# Test the preprocessing function
if __name__ == "__main__":

    sample = "Experienced Python Developer with Machine Learning Skills!"

    result = preprocess_text(sample)

    print("Original Text:")
    print(sample)

    print("\nProcessed Text:")
    print(result)
