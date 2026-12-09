
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


# --------------------------------------------------
# 1. LOAD THE DATASET
# --------------------------------------------------

print("Loading California Housing Dataset...")

housing = fetch_california_housing(as_frame=True)

df = housing.data.copy()
df["Target"] = housing.target

# Handle missing values
df = df.fillna(df.median(numeric_only=True))

print("\nDataset loaded successfully!")
print(df.head())

print("\nDataset shape:", df.shape)


# --------------------------------------------------
# 2. STANDARDIZE THE FEATURES
# --------------------------------------------------

def standardize(X_train, X_test):

    # Calculate mean and standard deviation from training data
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)

    # Avoid division by zero
    std[std == 0] = 1

    # Standardize training and testing data
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    return X_train, X_test


# --------------------------------------------------
# 3. LINEAR REGRESSION
# --------------------------------------------------

class LinearRegressionScratch:

    def __init__(self, learning_rate=0.01, iterations=5000):

        self.learning_rate = learning_rate
        self.iterations = iterations

        self.weights = None
        self.bias = 0

        self.cost_history = []


    # Hypothesis function: h(X) = Xw + b
    def hypothesis(self, X):

        return np.dot(X, self.weights) + self.bias


    # Mean Squared Error cost function
    def compute_cost(self, X, y):

        predictions = self.hypothesis(X)

        errors = predictions - y

        cost = np.mean(errors ** 2)

        return cost


    # Gradient Descent
    def fit(self, X, y):

        m, n = X.shape

        # Initialize weights and bias
        self.weights = np.zeros(n)
        self.bias = 0

        self.cost_history = []

        # Repeat gradient descent
        for i in range(self.iterations):

            predictions = self.hypothesis(X)

            errors = predictions - y

            # Calculate gradients
            dw = (2 / m) * np.dot(X.T, errors)

            db = (2 / m) * np.sum(errors)

            # Update weights and bias
            self.weights = self.weights - self.learning_rate * dw

            self.bias = self.bias - self.learning_rate * db

            # Store cost
            cost = self.compute_cost(X, y)

            self.cost_history.append(cost)

            if (i + 1) % 1000 == 0:
                print(
                    f"Iteration {i + 1}: Cost = {cost:.6f}"
                )

        return self


    # Predict new values
    def predict(self, X):

        return self.hypothesis(X)


# --------------------------------------------------
# 4. MANUAL MODEL EVALUATION
# --------------------------------------------------

def calculate_mse(y_actual, y_predicted):

    mse = np.mean((y_actual - y_predicted) ** 2)

    return mse


def calculate_r2(y_actual, y_predicted):

    ss_total = np.sum(
        (y_actual - np.mean(y_actual)) ** 2
    )

    ss_residual = np.sum(
        (y_actual - y_predicted) ** 2
    )

    r2 = 1 - (ss_residual / ss_total)

    return r2


# --------------------------------------------------
# 5. SIMPLE LINEAR REGRESSION
# --------------------------------------------------

print("\n====================================")
print("SIMPLE LINEAR REGRESSION")
print("====================================")

# Use only one feature
X = df[["MedInc"]].values

y = df["Target"].values

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Standardize features
X_train_scaled, X_test_scaled = standardize(
    X_train, X_test
)

# Create and train the model
simple_model = LinearRegressionScratch(
    learning_rate=0.01,
    iterations=5000
)

simple_model.fit(X_train_scaled, y_train)

# Make predictions
simple_predictions = simple_model.predict(X_test_scaled)

# Evaluate the model
simple_mse = calculate_mse(
    y_test, simple_predictions
)

simple_r2 = calculate_r2(
    y_test, simple_predictions
)

print("\nSimple Linear Regression Results")

print("MSE:", simple_mse)

print("R2 Score:", simple_r2)


# --------------------------------------------------
# 6. MULTIPLE LINEAR REGRESSION
# --------------------------------------------------

print("\n====================================")
print("MULTIPLE LINEAR REGRESSION")
print("====================================")

# Use all eight input features
X = df.drop("Target", axis=1).values

y = df["Target"].values

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Standardize features
X_train_scaled, X_test_scaled = standardize(
    X_train, X_test
)

# Create and train our model
model = LinearRegressionScratch(
    learning_rate=0.01,
    iterations=5000
)

model.fit(X_train_scaled, y_train)

# Make predictions
predictions = model.predict(X_test_scaled)


# --------------------------------------------------
# 7. MANUAL MSE AND R2
# --------------------------------------------------

our_mse = calculate_mse(y_test, predictions)

our_r2 = calculate_r2(y_test, predictions)

print("\nOur Model Results")

print("Test MSE:", our_mse)

print("Test R2 Score:", our_r2)


# --------------------------------------------------
# 8. PLOT COST FUNCTION
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.plot(model.cost_history)

plt.title("Cost Function Convergence")

plt.xlabel("Iterations")

plt.ylabel("Mean Squared Error")

plt.grid(True)

plt.tight_layout()

plt.savefig("cost_convergence.png")

plt.show()

print("\nCost convergence graph saved!")


# --------------------------------------------------
# 9. SCIKIT-LEARN COMPARISON
# --------------------------------------------------

print("\n====================================")
print("SCIKIT-LEARN COMPARISON")
print("====================================")

# Create Scikit-learn model
sk_model = LinearRegression()

# Train on the SAME training data
sk_model.fit(X_train_scaled, y_train)

# Make predictions
sk_predictions = sk_model.predict(X_test_scaled)

# Calculate evaluation metrics manually
sk_mse = calculate_mse(y_test, sk_predictions)

sk_r2 = calculate_r2(y_test, sk_predictions)


# --------------------------------------------------
# 10. DISPLAY COMPARISON RESULTS
# --------------------------------------------------

print("\nFINAL MODEL COMPARISON")

print("\nOur NumPy Model")

print("MSE:", our_mse)

print("R2 Score:", our_r2)


print("\nScikit-learn Model")

print("MSE:", sk_mse)

print("R2 Score:", sk_r2)


print("\nCoefficient Comparison")

print("Our Model Weights:")
print(model.weights)

print("\nScikit-learn Coefficients:")
print(sk_model.coef_)

print("\nOur Model Intercept:")
print(model.bias)

print("\nScikit-learn Intercept:")
print(sk_model.intercept_)


# --------------------------------------------------
# 11. CHECK WHETHER BOTH MODELS ARE SIMILAR
# --------------------------------------------------

print("\nDifference in R2 Score:")

print(abs(our_r2 - sk_r2))

print("\nDifference in MSE:")

print(abs(our_mse - sk_mse))


# Save prediction comparison
comparison = pd.DataFrame({
    "Actual Price": y_test,
    "Our Prediction": predictions,
    "Scikit-learn Prediction": sk_predictions
})

comparison.head(20).to_csv(
    "prediction_comparison.csv",
    index=False
)

print("\nPrediction comparison saved!")

print("\nPROJECT COMPLETED SUCCESSFULLY!")
