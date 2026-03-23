# ==========================================
# E-COMMERCE PURCHASE PREDICTION SYSTEM
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from flask import Flask, request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# ==========================================
# LOAD DATASET
# ==========================================

print("Loading dataset...")

df = pd.read_csv("ecommerce_data.csv", encoding="latin1")

print("\nDataset Preview:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nDataset Summary:")

print(df.describe())
# ==========================================
# DATA PREPROCESSING
# ==========================================

print("\nCleaning dataset...")

# Remove missing values
df = df.dropna()

# Remove invalid values
df = df[df['Quantity'] > 0]
df = df[df['UnitPrice'] > 0]

# Create new column
df["Purchase_Amount"] = df["Quantity"] * df["UnitPrice"]

# Convert date column
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])


# ==========================================
# EXPLORATORY DATA ANALYSIS
# ==========================================

# Purchase amount distribution
plt.figure()
sns.histplot(df["Purchase_Amount"], kde=True)
plt.title("Purchase Amount Distribution")
plt.show()

# Top countries

plt.figure()
df["Country"].value_counts().head(10).plot(kind="bar")
plt.title("Top Countries")
plt.xticks(rotation=45)
plt.show()

# Correlation heatmap
plt.figure()
sns.heatmap(df[["Quantity","UnitPrice","Purchase_Amount"]].corr(), annot=True)
plt.title("Correlation Matrix")
plt.show()


# ==========================================
# MACHINE LEARNING MODEL
# ==========================================

# Features and target
X = df[["Quantity","UnitPrice"]]
y = df["Purchase_Amount"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel trained successfully")


# ==========================================
# MODEL EVALUATION
# ==========================================

y_pred = model.predict(X_test)

print("\nModel Evaluation Results")

print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))


# ==========================================
# FLASK BACKEND
# ==========================================

app = Flask(__name__)

@app.route("/")
def home():
    return "E-Commerce Purchase Prediction API Running"


# Prediction API
@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    quantity = float(data["Quantity"])
    unitprice = float(data["UnitPrice"])

 
   features = np.array([[quantity, unitprice]])

    prediction = model.predict(features)

    return jsonify({
        "Predicted Purchase Amount": float(prediction[0])
    })


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    app.run(debug=True)
