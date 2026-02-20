import pandas as pd
import os
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    log_loss
)

# Correct path handling
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_data.csv")


def train_models():
    print("Loading dataset...")
    df = pd.read_csv(PROCESSED_DATA_PATH)

    # -----------------------------
    # Split Features and Target
    # -----------------------------
    X = df.drop("Class", axis=1)
    y = df["Class"]

    # -----------------------------
    # Train-Test Split
    # -----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Data Split Completed!")

    # -----------------------------
    # Standard Scaling
    # -----------------------------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {}
    trained_models = {}

    # -----------------------------
    # Evaluation Function
    # -----------------------------
    def evaluate_model(name, model, X_tr, X_te):
        pred = model.predict(X_te)
        acc = accuracy_score(y_test, pred)

        print(f"\n🔹 {name}")
        print("Accuracy:", acc)
        print("Precision:", precision_score(y_test, pred))
        print("Recall:", recall_score(y_test, pred))
        print("F1 Score:", f1_score(y_test, pred))
        print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
        print("Classification Report:\n", classification_report(y_test, pred))

        cv_scores = cross_val_score(model, X_tr, y_train, cv=5)
        print("Cross-Validation Accuracy:", cv_scores.mean())

        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_te)[:, 1]
            print("ROC-AUC Score:", roc_auc_score(y_test, y_prob))
            print("Log Loss:", log_loss(y_test, y_prob))

            fpr, tpr, _ = roc_curve(y_test, y_prob)
            plt.figure()
            plt.plot(fpr, tpr)
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(f"ROC Curve - {name}")
            plt.savefig(f"reports/roc_{name}.png")
            plt.close()

        return acc

    # =====================================================
    # Train Models
    # =====================================================

    log_model = LogisticRegression(max_iter=1000)
    log_model.fit(X_train_scaled, y_train)
    models["Logistic Regression"] = evaluate_model(
        "Logistic Regression", log_model, X_train_scaled, X_test_scaled
    )
    trained_models["Logistic Regression"] = log_model

    rf_model = RandomForestClassifier(random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    models["Random Forest"] = evaluate_model(
        "Random Forest", rf_model, X_train_scaled, X_test_scaled
    )
    trained_models["Random Forest"] = rf_model

    knn_model = KNeighborsClassifier()
    knn_model.fit(X_train_scaled, y_train)
    models["KNN"] = evaluate_model(
        "KNN", knn_model, X_train_scaled, X_test_scaled
    )
    trained_models["KNN"] = knn_model

    dt_model = DecisionTreeClassifier(random_state=42)
    dt_model.fit(X_train_scaled, y_train)
    models["Decision Tree"] = evaluate_model(
        "Decision Tree", dt_model, X_train_scaled, X_test_scaled
    )
    trained_models["Decision Tree"] = dt_model

    # Naive Bayes (requires MinMax scaling)
    minmax_scaler = MinMaxScaler()
    X_train_nb = minmax_scaler.fit_transform(X_train)
    X_test_nb = minmax_scaler.transform(X_test)

    nb_model = MultinomialNB()
    nb_model.fit(X_train_nb, y_train)
    models["Multinomial NB"] = evaluate_model(
        "Multinomial Naive Bayes", nb_model, X_train_nb, X_test_nb
    )
    trained_models["Multinomial NB"] = nb_model

    svm_model = SVC(kernel="rbf", probability=True, random_state=42)
    svm_model.fit(X_train_scaled, y_train)
    models["SVM"] = evaluate_model(
        "Support Vector Machine", svm_model, X_train_scaled, X_test_scaled
    )
    trained_models["SVM"] = svm_model

    gb_model = GradientBoostingClassifier(random_state=42)
    gb_model.fit(X_train_scaled, y_train)
    models["Gradient Boosting"] = evaluate_model(
        "Gradient Boosting", gb_model, X_train_scaled, X_test_scaled
    )
    trained_models["Gradient Boosting"] = gb_model

    # =====================================================
    # Select Best Model
    # =====================================================
    best_model_name = max(models, key=models.get)
    best_model = trained_models[best_model_name]

    print("\n==============================")
    print("✅ BEST MODEL:", best_model_name)
    print("Accuracy:", models[best_model_name])
    print("==============================")

    # =====================================================
    # Save Model and Scaler
    # =====================================================
    models_path = os.path.join(BASE_DIR, "models")
    os.makedirs(models_path, exist_ok=True)

    with open(os.path.join(models_path, "best_model.pkl"), "wb") as f:
        pickle.dump(best_model, f)

    with open(os.path.join(models_path, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    print("\n✅ Model and scaler saved successfully!")


if __name__ == "__main__":
    train_models()


