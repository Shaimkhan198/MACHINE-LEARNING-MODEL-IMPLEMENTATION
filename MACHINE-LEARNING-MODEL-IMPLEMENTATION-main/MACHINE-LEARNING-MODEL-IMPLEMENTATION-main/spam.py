# Importing necessary libraries
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os

# Path to the dataset
data_path = r"D:\1\programing languages\codetech\task 4\spam_dataset.csv"

# Debugging: Check if the file exists
if not os.path.exists(data_path):
    print(f"Error: Dataset not found at: {os.path.abspath(data_path)}")
    print("Please ensure the file exists at the specified location.")
    exit(1)

# Load dataset
data = pd.read_csv(data_path)

# Debugging: Display the first few rows of the dataset
print("Dataset loaded successfully!")
print(data.head())

# Preprocessing (Assuming 'text' and 'label' columns in the dataset)
data['label'] = data['label'].map({'spam': 1, 'ham': 0})  # Convert to binary labels
X = data['text']
y = data['label']

# Convert text data to feature vectors
vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X_vectorized, y, test_size=0.2, random_state=42)

# Train a model (Naive Bayes)
model = MultinomialNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluate the model
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
