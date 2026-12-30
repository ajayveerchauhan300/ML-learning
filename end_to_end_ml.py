# End-to-End Machine Learning: Student Placement Prediction
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from mlxtend.plotting import plot_decision_regions


# --------------------------------------------------
# STEP 0: Preprocess + EDA + Feature Selection
# --------------------------------------------------

# Load the dataset. Keep placement.csv in the same folder as this file.
df = pd.read_csv("placement.csv")

# Understand the dataset
print("Dataset information:")
df.info()

print("\nFirst five rows:")
print(df.head())

print("\nDataset shape:", df.shape)

# Remove the first column (Unnamed: 0), which is only an index column
df = df.iloc[:, 1:]

print("\nDataset after removing the index column:")
print(df.head())
print("Shape:", df.shape)

# EDA: visualize CGPA and IQ, with colour representing placement
plt.scatter(df["cgpa"], df["iq"], c=df["placement"])
plt.xlabel("CGPA")
plt.ylabel("IQ")
plt.title("CGPA vs IQ - Placement")
plt.show()

# Feature selection for this project:
# cgpa and iq are input features; placement is the target.


# --------------------------------------------------
# STEP 1: Extract input and output columns
# --------------------------------------------------

# X = input features, y = target/output column
X = df.iloc[:, 0:2]
y = df.iloc[:, -1]

print("\nInput features (X):")
print(X.head())

print("\nTarget (y):")
print(y.head())
print("X shape:", X.shape)
print("y shape:", y.shape)


# --------------------------------------------------
# STEP 2: Train-test split
# --------------------------------------------------

# Split the data before scaling to avoid data leakage.
# 90% data is used for training and 10% for testing.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1
)

print("\nX_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)


# --------------------------------------------------
# STEP 3: Scale the values
# --------------------------------------------------

# Create the StandardScaler object
scaler = StandardScaler()

# Learn scaling values from training data and transform it
X_train = scaler.fit_transform(X_train)

# Apply the same scaling to test data
X_test = scaler.transform(X_test)

print("\nFirst five scaled training rows:")
print(X_train[:5])


# --------------------------------------------------
# STEP 4: Train the model
# --------------------------------------------------

# Create the Logistic Regression model
clf = LogisticRegression()

# Train the model using scaled training data
clf.fit(X_train, y_train)

# Predict placement for test data
y_pred = clf.predict(X_test)

print("\nPredicted values:")
print(y_pred)


# --------------------------------------------------
# STEP 5: Evaluate the model / model selection
# --------------------------------------------------

# Calculate model accuracy on test data
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

# Visualize the decision regions learned by Logistic Regression
plot_decision_regions(X_train, y_train.values, clf=clf, legend=2)
plt.xlabel("CGPA (Scaled)")
plt.ylabel("IQ (Scaled)")
plt.title("Logistic Regression Decision Boundary")
plt.show()


# --------------------------------------------------
# STEP 6: Save the model 
# --------------------------------------------------

# Save the trained classifier to model.pkl
with open("model.pkl", "wb") as file:
    pickle.dump(clf, file)

print("\nModel saved successfully as model.pkl")
