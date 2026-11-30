import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, f1_score, roc_auc_score
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
import data_preprocessing as prep

def train_and_evaluate(include_grades=True):
    _, df_encoded = prep.get_cleaned_data()
    
    drop_cols = ["G3", "Pass"] if include_grades else ["G1", "G2", "G3", "Pass"]
    X = df_encoded.drop(columns=drop_cols)
    y_reg = df_encoded["G3"]
    y_clf = df_encoded["Pass"]
    
    X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42
    )
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    reg_models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "k-NN": KNeighborsRegressor(n_neighbors=5),
        "SVM (SVR)": SVR(kernel="rbf")
    }
    reg_results = []
    for name, model in reg_models.items():
        model.fit(X_train_s, yr_train)
        preds = model.predict(X_test_s)
        reg_results.append({
            "Model": name,
            "R2 Score": round(r2_score(yr_test, preds), 3),
            "MAE": round(mean_absolute_error(yr_test, preds), 3),
            "RMSE": round(np.sqrt(mean_squared_error(yr_test, preds)), 3)
        })
        
    clf_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "k-NN": KNeighborsClassifier(n_neighbors=5),
        "SVM (SVC)": SVC(probability=True, random_state=42)
    }
    clf_results = []
    for name, model in clf_models.items():
        model.fit(X_train_s, yc_train)
        preds = model.predict(X_test_s)
        probs = model.predict_proba(X_test_s)[:, 1]
        clf_results.append({
            "Model": name,
            "Accuracy": round(accuracy_score(yc_test, preds), 3),
            "F1-Score": round(f1_score(yc_test, preds), 3),
            "ROC-AUC": round(roc_auc_score(yc_test, probs), 3)
        })
        
    return {
        "reg_df": pd.DataFrame(reg_results),
        "clf_df": pd.DataFrame(clf_results),
        "rf_reg": reg_models["Random Forest"],
        "rf_clf": clf_models["Random Forest"],
        "scaler": scaler,
        "X_columns": X.columns,
        "X_test": X_test,
        "yc_test": yc_test
    }

if __name__ == "__main__":
    results = train_and_evaluate(include_grades=True)
    print("\nRegression Results:")
    print(results["reg_df"])
    print("\nClassification Results:")
    print(results["clf_df"])
