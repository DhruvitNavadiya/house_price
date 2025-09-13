import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

data = fetch_california_housing(as_frame=True)
df = data.frame.copy()
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

for col in X.columns:
    Q1, Q3 = np.percentile(X[col], [25, 75])
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    X[col] = np.clip(X[col], lower, upper)

plt.figure(figsize=(8,6))
sns.heatmap(X.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()

plt.figure(figsize=(6,4))
sns.histplot(y, bins=50, kde=True)
plt.title("Target Variable Distribution (Median House Value)")
plt.show()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pipe_lr = Pipeline([
    ("scaler", StandardScaler()),
    ("reg", LinearRegression())
])
pipe_lr.fit(X_train, y_train)

def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print("RMSE:", rmse)
    print("R2 Score:", r2)

print("Linear Regression Performance:")
evaluate(pipe_lr, X_test, y_test)

pipe_rf = Pipeline([
    ("scaler", StandardScaler()),
    ("reg", RandomForestRegressor(random_state=42))
])

param_grid = {
    "reg__n_estimators": [100, 200],
    "reg__max_depth": [None, 10, 20],
    "reg__min_samples_split": [2, 5],
    "reg__min_samples_leaf": [1, 2]
}

grid_search = GridSearchCV(pipe_rf, param_grid, cv=3, scoring="r2", n_jobs=1, verbose=2)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
print("Best Parameters:", grid_search.best_params_)

print("Tuned Random Forest Performance:")
evaluate(best_model, X_test, y_test)

with open("housing_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("Model saved to housing_model.pkl")
