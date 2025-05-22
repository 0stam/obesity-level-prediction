# Obesity Level Prediction

This repository treats the prediction of obesity levels based on eating habits and physical condition as a regression problem. It was used for experimentation with advanced ML techniques and custom regression implementations.

## Project Structure

### Data Visualization (`eda.ipynb`)
The analysis employs dimensionality reduction and multivariate plotting to explore dataset structure:
*   **Principal Component Analysis (PCA)**: Used to project high-dimensional data onto a 2D plane for visualizing class separability.
*   **Multivariate Interactions**: Visualizations include interaction plots (e.g., boxplots and violin plots conditioned on multiple categorical variables) and correlation heatmaps to identify non-linear feature dependencies.

### Model Selection & Optimization (`ml-classification.ipynb`)
The project benchmarks various regression techniques, from manual implementations to ensemble methods.
*   **Regularization & Tuning**: Comparison of custom gradient descent with L1 regularization against standard `Ridge` and `Lasso` models, optimized via `GridSearchCV` and `RandomizedSearchCV`.
*   **Ensemble Learning**: Aggregation of predictions using `VotingRegressor` and `StackingRegressor` (utilizing Random Forest as a meta-learner) to combine the strengths of custom and standard estimators.

### Custom Estimators (`custom-linreg.ipynb`)
Regression algorithms are implemented from scratch and wrapped as Scikit-Learn estimators (inheriting from `BaseEstimator` and `RegressorMixin`). This architecture allows custom models to be fully compatible with `Pipeline`, `ColumnTransformer`, and cross-validation tools.
*   **Closed-Form Linear Regression**: Implements the analytical solution using the Moore-Penrose pseudo-inverse.
*   **Mini-batch Gradient Descent**: A custom optimization loop with configurable hyperparameters (batch size, learning rate, epochs, momentum).
*   **Low-Level PyTorch**: Manual implementation of linear regression using `torch.autograd` for gradient computation.