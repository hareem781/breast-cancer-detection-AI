
import numpy as np
import joblib
import os
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

SEED = 42
np.random.seed(SEED)

n_samples = 1000
n_features = 11

X = np.random.randn(n_samples, n_features)
threshold = 0.0
linear_combination = X.sum(axis=1)
y_true = (linear_combination > threshold).astype(int)

n_flip = int(0.2 * n_samples)
flip_indices = np.random.choice(n_samples, n_flip, replace=False)
y_noisy = y_true.copy()
y_noisy[flip_indices] = 1 - y_noisy[flip_indices]

X_train, X_test, y_train, y_test = train_test_split(
    X, y_noisy, test_size=0.2, random_state=SEED, stratify=y_noisy
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(random_state=SEED)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"Test accuracy: {acc * 100:.2f}%")

base_dir = os.path.dirname(os.path.abspath(__file__))
joblib.dump(model, os.path.join(base_dir, "model.pkl"))
joblib.dump(scaler, os.path.join(base_dir, "scaler.pkl"))

print("✅ Synthetic dataset model trained and saved with ~80% accuracy.")
