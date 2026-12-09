
# Linear Regression From Scratch Using NumPy

## Project Description

This project implements a Linear Regression Machine Learning model from scratch using NumPy.

The main objective is to understand how Linear Regression works internally without using ready-made machine learning algorithms.

The project supports both Simple Linear Regression and Multiple Linear Regression.

The California Housing Dataset is used to train and test the model.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Dataset

California Housing Dataset.

The dataset contains information about houses in California.

Features include:

- Median Income
- House Age
- Average Rooms
- Average Bedrooms
- Population
- Average Occupancy
- Latitude
- Longitude

Target: Median House Value.

## Project Features

1. Linear Regression implemented from scratch.
2. Simple Linear Regression using one feature.
3. Multiple Linear Regression using multiple features.
4. Mean Squared Error cost function.
5. Gradient Descent optimization.
6. Feature standardization.
7. Train and test data splitting.
8. Cost function convergence visualization.
9. Manual MSE calculation.
10. Manual R2 score calculation.
11. Comparison with Scikit-learn LinearRegression.

## Mathematical Concepts

### 1. Hypothesis Function

The hypothesis function predicts the output.

h(X) = Xw + b

Where:

- X = Input features
- w = Model weights
- b = Bias

### 2. Mean Squared Error

MSE measures the average squared difference between actual and predicted values.

MSE = (1/n) * Sum((Actual - Predicted)^2)

A lower MSE indicates smaller prediction errors.

### 3. Gradient Descent

Gradient Descent is used to find the best weights and bias.

Weight Update:

w = w - learning_rate * dw

Bias Update:

b = b - learning_rate * db

The process is repeated until the model learns suitable parameters.

### 4. R2 Score

R2 measures how well the model explains variations in the target values.

R2 = 1 - (SS_residual / SS_total)

A score closer to 1 indicates a better fit.

## Model Evaluation

The model is evaluated using:

- Mean Squared Error (MSE)
- R2 Score

Both metrics are calculated manually using NumPy.

## Model Comparison

The NumPy implementation is compared against Scikit-learn's LinearRegression model using the same training and testing data.

### Results

Fill in these values after running main.py:

| Metric | NumPy Model | Scikit-learn |
|---|---|---|
| Test MSE |  0.5559990732458019 | 0.5558915986952442 |
| Test R2 | 0.575705689995975| 0.575787706032451 |

The coefficients and intercepts are also compared.

## Cost Function Graph

The cost convergence graph shows how the error decreases during gradient descent training.

![Cost Convergence](cost_convergence.png)

## How to Run

1. Clone this repository.
2. Install the required libraries.
3. Run main.py.

```bash
pip install -r requirements.txt
python main.py
```

## Conclusion

This project demonstrates how Linear Regression works internally using NumPy.

The implementation of the hypothesis function, MSE cost function and gradient descent helps understand the mathematical foundation of Machine Learning.

The comparison with Scikit-learn validates the implementation.
