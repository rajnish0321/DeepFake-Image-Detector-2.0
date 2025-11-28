import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
import joblib
from features import load_dataset  # import your features.py

# ------------------ Load features ------------------
X, y = load_dataset()
print("Dataset loaded!")
print("Features shape:", X.shape)
print("Labels shape:", y.shape)

# ------------------ Train/Test split ------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

# ------------------ Train SVM classifier ------------------
clf = SVC(kernel='linear', probability=True)
clf.fit(X_train, y_train)
print("SVM training completed!")

# ------------------ Evaluate ------------------
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["closed_hand","open_hand","thumbs_up"]))

# ------------------ Save model ------------------
model_path = "hand_gesture_svm_model.pkl"
joblib.dump(clf, model_path)
print(f"Trained model saved to {model_path}")
