# Trains a Decision Tree classifier on the cleaned heart disease dataset.
# Applies GridSearchCV for hyperparameter tuning and saves the best model.

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import pandas as pd

# Load the preprocessed dataset
df = pd.read_csv('C:/Users/Win 11/Desktop/python/IpProject2/data/cleaned_data.csv')
X  = df.drop('target', axis=1)
y  = df['target']

# Split into 80% training and 20% testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train an initial Decision Tree as a baseline
model = DecisionTreeClassifier(random_state=42, max_depth=4)
model.fit(X_train, y_train)

# Define the hyperparameter grid for tuning
param_grid = {
    'max_depth'        : [3, 5, 10],
    'min_samples_split': [2, 5, 10]
}

# Run 5-fold cross-validated grid search to find the best parameters
grid = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid=param_grid, cv=5)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
print("Best parameters found:", grid.best_params_)

# Evaluate the best model on the test set
y_pred = best_model.predict(X_test)

acc  = accuracy_score (y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec  = recall_score   (y_test, y_pred)
f1   = f1_score       (y_test, y_pred)

print("="*40)
print("       Model Evaluation Results")
print("="*40)
print(f"Accuracy  : {acc  * 100:.2f}%")
print(f"Precision : {prec * 100:.2f}%")
print(f"Recall    : {rec  * 100:.2f}%")
print(f"F1 Score  : {f1   * 100:.2f}%")
print("="*40)

# Save the trained model to disk for use in prediction and the UI
joblib.dump(best_model, 'model.pkl')
print("Model saved to model.pkl")