import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from google.colab import files
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Upload Dataset
uploaded = files.upload()

df = pd.read_csv("train.csv")

print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

# Select Features and Target
features = ["GrLivArea", "BedroomAbvGr", "FullBath"]
target = "SalePrice"

data = df[features + [target]].dropna()

X = data[features]
y = data[target]

# Exploratory Data Analysis
plt.figure(figsize=(8, 5))
plt.scatter(X["GrLivArea"], y)
plt.xlabel("Living Area (sq ft)")
plt.ylabel("Sale Price")
plt.title("Living Area vs Sale Price")
plt.show()

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# Make Predictions
y_pred = model.predict(X_test)

# Model Evaluation
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("-" * 40)
print("Mean Absolute Error :", round(mae, 2))
print("Root Mean Squared Error :", round(rmse, 2))
print("R² Score :", round(r2, 4))

# Model Coefficients
print("\nModel Coefficients")
print("-" * 40)

for feature, coefficient in zip(features, model.coef_):
    print(feature, ":", round(coefficient, 2))

# Actual vs Predicted Prices
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred)

minimum = min(y_test.min(), y_pred.min())
maximum = max(y_test.max(), y_pred.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual Sale Price")
plt.ylabel("Predicted Sale Price")
plt.title("Actual vs Predicted House Prices")
plt.show()

# Prediction Error Distribution
errors = y_test - y_pred

plt.figure(figsize=(8, 5))
plt.hist(errors, bins=30)
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("Distribution of Prediction Errors")
plt.show()

# Predict Price of a New House
new_house = pd.DataFrame({
    "GrLivArea": [2000],
    "BedroomAbvGr": [3],
    "FullBath": [2]
})

predicted_price = model.predict(new_house)[0]

print("\nNew House Prediction")
print("-" * 40)
print("Living Area : 2000 sq ft")
print("Bedrooms    : 3")
print("Bathrooms   : 2")
print("Predicted Price : ${:,.2f}".format(predicted_price))
