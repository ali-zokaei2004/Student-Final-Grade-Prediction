import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    GridSearchCV,
    RandomizedSearchCV,
    cross_validate,
    StratifiedKFold
)
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.feature_selection import SelectKBest, f_regression

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor

import joblib
from scipy.stats import uniform, randint

# ===============================
# Configuration Constants
# ===============================
DATA_PATH = "/Users/alizokaei/Student-Final-Grade-Prediction/student-mat.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
N_ITER_RANDOM_SEARCH = 50

# ===============================
# Load Dataset
# ===============================
def load_and_preprocess_data(file_path):
    """Load and preprocess the student dataset"""
    data = pd.read_csv(file_path)
    
    print("📊 Dataset Shape (before cleaning):", data.shape)
    print("🎯 Target Distribution (G3) before cleaning:")
    print(data["G3"].value_counts().sort_index())
    print("-" * 50)
    
    # Replace G3=0 with median of non-zero G3
    median_g3 = data[data["G3"] > 0]["G3"].median()
    print(f"📈 Median of non-zero G3: {median_g3}")
    data["G3"] = data["G3"].replace(0, median_g3)
    
    print("\n🎯 Target Distribution (G3) AFTER cleaning:")
    print(data["G3"].value_counts().sort_index())
    print("-" * 50)
    
    return data

# ===============================
# Feature Engineering
# ===============================
def engineer_features(data):
    """Create new features from existing data"""
    if 'G1' in data.columns and 'G2' in data.columns:
        data['G_Avg'] = (data['G1'] + data['G2']) / 2
        data['G_Diff'] = abs(data['G1'] - data['G2'])
        data['G_Trend'] = data['G2'] - data['G1']
        data['Study_Efficiency'] = data['G_Avg'] / (data.get('studytime', 1) + 0.1)
        data['Absences_Impact'] = data['G_Avg'] / (data.get('absences', 1) + 1)
    
    print("✅ Feature Engineering Applied. New shape:", data.shape)
    return data

# ===============================
# Regression Metrics
# ===============================
def calculate_regression_metrics(y_true, y_pred, prefix=""):
    """Calculate regression metrics"""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    return {
        f"{prefix}MAE": mae,
        f"{prefix}RMSE": rmse,
        f"{prefix}R²": r2,
    }

# ===============================
# Hyperparameter Tuning
# ===============================
def tune_gradient_boosting(X_train, y_train, cv_stratified):
    """Tune Gradient Boosting hyperparameters"""
    print("\n🔎 Tuning GradientBoostingRegressor with RandomizedSearchCV...")
    
    param_dist_gb = {
        'n_estimators': randint(100, 500),
        'learning_rate': uniform(0.01, 0.2),
        'max_depth': randint(3, 10),
        'subsample': uniform(0.6, 0.4),
        'min_samples_split': randint(2, 20),
        'min_samples_leaf': randint(1, 10),
        'max_features': ['sqrt', 'log2', None]
    }
    
    gb = GradientBoostingRegressor(random_state=RANDOM_STATE)
    random_search_gb = RandomizedSearchCV(
        estimator=gb,
        param_distributions=param_dist_gb,
        n_iter=N_ITER_RANDOM_SEARCH,
        cv=cv_stratified,
        scoring='r2',
        n_jobs=-1,
        verbose=0,
        random_state=RANDOM_STATE
    )
    
    random_search_gb.fit(X_train, y_train)
    print(f"✅ Best params for GradientBoosting: {random_search_gb.best_params_}")
    print(f"🏆 Best CV R²: {random_search_gb.best_score_:.4f}")
    
    return random_search_gb

def tune_xgboost(X_train, y_train, cv_stratified):
    """Tune XGBoost hyperparameters"""
    print("\n🔎 Tuning XGBoostRegressor with RandomizedSearchCV...")
    
    param_dist_xgb = {
        'n_estimators': randint(100, 600),
        'learning_rate': uniform(0.01, 0.3),
        'max_depth': randint(3, 12),
        'subsample': uniform(0.5, 0.5),
        'colsample_bytree': uniform(0.5, 0.5),
        'reg_alpha': uniform(0, 10),
        'reg_lambda': uniform(0, 10),
        'gamma': uniform(0, 5),
        'min_child_weight': randint(1, 10)
    }
    
    xgb = XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)
    
    random_search_xgb = RandomizedSearchCV(
        estimator=xgb,
        param_distributions=param_dist_xgb,
        n_iter=N_ITER_RANDOM_SEARCH,
        cv=cv_stratified,
        scoring='r2',
        n_jobs=-1,
        verbose=0,
        random_state=RANDOM_STATE
    )
    
    random_search_xgb.fit(X_train, y_train)
    print(f"✅ Best params for XGBoost: {random_search_xgb.best_params_}")
    print(f"🏆 Best CV R²: {random_search_xgb.best_score_:.4f}")
    
    return random_search_xgb

# ===============================
# Visualization Functions
# ===============================
def plot_model_comparison(results_df):
    """Plot model comparison charts"""
    sorted_results = results_df.sort_values("Test R²", ascending=False)
    
    # Test R² comparison
    plt.figure(figsize=(12, 6))
    bars = plt.barh(
        sorted_results.index,
        sorted_results["Test R²"],
        color='lightblue',
        edgecolor='black',
        height=0.6
    )
    plt.xlabel("R² Score (Test)", fontsize=12)
    plt.title("📊 FINAL Model Comparison (R² on Test Set)", fontsize=14, fontweight='bold')
    plt.grid(axis="x", linestyle="--", alpha=0.7)
    for bar in bars:
        width = bar.get_width()
        plt.text(
            width + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.3f}",
            va="center",
            fontsize=10,
            fontweight='bold'
        )
    plt.tight_layout()
    plt.show()
    
    # Train vs Test R²
    plt.figure(figsize=(12, 6))
    x = np.arange(len(sorted_results))
    bar_width = 0.35
    plt.bar(x - bar_width/2, sorted_results["Train R²"], bar_width, 
            label="Train R²", color="skyblue", edgecolor='black')
    plt.bar(x + bar_width/2, sorted_results["Test R²"], bar_width, 
            label="Test R²", color="orange", edgecolor='black')
    plt.xlabel("Models", fontsize=12)
    plt.ylabel("R² Score", fontsize=12)
    plt.title("📉 Train vs Test R² — After Tuning", fontsize=14, fontweight='bold')
    plt.xticks(x, sorted_results.index, rotation=45, ha="right", fontsize=10)
    plt.legend(fontsize=12)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.show()

def plot_residuals(best_model, X_test, y_test, model_name):
    """Plot residuals for the best model"""
    y_pred_best = best_model.predict(X_test)
    residuals = y_test - y_pred_best
    
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.scatter(y_pred_best, residuals, alpha=0.7, color='darkblue')
    plt.axhline(0, color='red', linestyle='--')
    plt.xlabel("Predicted G3")
    plt.ylabel("Residuals")
    plt.title(f"Residuals vs Predicted — {model_name}")
    
    plt.subplot(1, 2, 2)
    sns.histplot(residuals, kde=True, color='purple')
    plt.title("Distribution of Residuals")
    plt.xlabel("Residual (Actual - Predicted)")
    plt.tight_layout()
    plt.show()

# ===============================
# Student Prediction Interface
# ===============================
def get_student_input():
    """Collect student information for prediction"""
    print("\nPlease enter student information (default values in brackets):")
    
    # Numerical features
    G1 = float(input("Midterm 1 score (G1) [default: 10]: ") or 10)
    G2 = float(input("Midterm 2 score (G2) [default: 12]: ") or 12)
    age = int(input("Age [default: 16]: ") or 16)
    absences = int(input("Number of absences [default: 4]: ") or 4)
    studytime = int(input("Weekly study time (1=low, 2=medium, 3=high, 4=very high) [default: 2]: ") or 2)
    failures = int(input("Number of past failures [default: 0]: ") or 0)
    goout = int(input("Going out with friends (1=low, 5=high) [default: 3]: ") or 3)
    Dalc = int(input("Workday alcohol consumption (1=low, 5=high) [default: 1]: ") or 1)
    Walc = int(input("Weekend alcohol consumption (1=low, 5=high) [default: 2]: ") or 2)
    health = int(input("Health status (1=very bad, 5=very good) [default: 5]: ") or 5)
    
    # Categorical features
    school = input("School (GP or MS) [default: GP]: ").upper() or "GP"
    sex = input("Gender (M or F) [default: F]: ").upper() or "F"
    address = input("Address type (U=urban, R=rural) [default: U]: ").upper() or "U"
    famsize = input("Family size (LE3=<3, GT3=>3) [default: GT3]: ").upper() or "GT3"
    Pstatus = input("Parent status (T=together, A=apart) [default: T]: ").upper() or "T"
    Mjob = input("Mother's job (teacher, health, services, at_home, other) [default: other]: ") or "other"
    Fjob = input("Father's job (teacher, health, services, at_home, other) [default: other]: ") or "other"
    reason = input("Reason for school choice (home, reputation, course, other) [default: course]: ") or "course"
    guardian = input("Guardian (mother, father, other) [default: father]: ") or "father"
    schoolsup = input("Extra educational support? (yes/no) [default: no]: ").lower() or "no"
    famsup = input("Family educational support? (yes/no) [default: yes]: ").lower() or "yes"
    paid = input("Extra paid classes? (yes/no) [default: no]: ").lower() or "no"
    activities = input("Extra-curricular activities? (yes/no) [default: yes]: ").lower() or "yes"
    nursery = input("Attended nursery school? (yes/no) [default: yes]: ").lower() or "yes"
    higher = input("Wants to take higher education? (yes/no) [default: yes]: ").lower() or "yes"
    internet = input("Internet access at home? (yes/no) [default: yes]: ").lower() or "yes"
    romantic = input("In a romantic relationship? (yes/no) [default: no]: ").lower() or "no"
    
    return {
        'G1': G1, 'G2': G2, 'age': age, 'absences': absences, 'studytime': studytime,
        'failures': failures, 'goout': goout, 'Dalc': Dalc, 'Walc': Walc, 'health': health,
        'school': school, 'sex': sex, 'address': address, 'famsize': famsize, 'Pstatus': Pstatus,
        'Mjob': Mjob, 'Fjob': Fjob, 'reason': reason, 'guardian': guardian,
        'schoolsup': schoolsup, 'famsup': famsup, 'paid': paid, 'activities': activities,
        'nursery': nursery, 'higher': higher, 'internet': internet, 'romantic': romantic
    }

def predict_student_grade(best_model, selector, scaler, X_train_columns):
    """Predict grade for a new student"""
    print("\n✅ Let's collect student information:")
    
    # Get input and create DataFrame
    student_data = get_student_input()
    student_df = pd.DataFrame([student_data])
    
    print("\n✅ Input Data:")
    print(student_df.T)
    
    # Apply feature engineering
    student_df['G_Avg'] = (student_df['G1'] + student_df['G2']) / 2
    student_df['G_Diff'] = abs(student_df['G1'] - student_df['G2'])
    student_df['G_Trend'] = student_df['G2'] - student_df['G1']
    student_df['Study_Efficiency'] = student_df['G_Avg'] / (student_df['studytime'] + 0.1)
    student_df['Absences_Impact'] = student_df['G_Avg'] / (student_df['absences'] + 1)
    
    # One-Hot Encoding
    student_df_encoded = pd.get_dummies(student_df, drop_first=True)
    
    # Align columns with training data
    for col in X_train_columns:
        if col not in student_df_encoded.columns:
            student_df_encoded[col] = 0
    student_df_encoded = student_df_encoded[X_train_columns]
    
    print(f"\n✅ Shape after encoding: {student_df_encoded.shape}")
    
    # Feature Selection and Scaling
    student_selected = selector.transform(student_df_encoded)
    student_scaled = scaler.transform(student_selected)
    
    # Predict
    predicted_grade = best_model.predict(student_scaled)[0]
    
    # Display result
    print("\n" + "="*50)
    print(f"🎓 Predicted Final Grade (G3): {predicted_grade:.2f}")
    print("="*50)
    
    # Interpretation
    if predicted_grade >= 17:
        print("🟢 Excellent! Your predicted grade is very high.")
    elif predicted_grade >= 14:
        print("🟡 Good! Your predicted grade is above average.")
    elif predicted_grade >= 10:
        print("🟠 Needs improvement. Consider adjusting study habits.")
    else:
        print("🔴 Warning! Predicted grade is low. Strongly recommend intervention.")
    
    return predicted_grade

# ===============================
# Main Execution
# ===============================
def main():
    # Load and preprocess data
    student_data = load_and_preprocess_data(DATA_PATH)
    student_data = engineer_features(student_data)
    
    # Features & Target
    X = student_data.drop("G3", axis=1)
    y = student_data["G3"]
    
    # One-hot encoding
    X_encoded = pd.get_dummies(X, drop_first=True)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print("📏 Train/Test Shapes (after encoding):")
    print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)
    
    # Feature Selection
    print("\n🔍 Starting Feature Selection with SelectKBest (f_regression)...")
    selector = SelectKBest(score_func=f_regression, k=min(30, X_train.shape[1]))
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)
    
    selected_features = X_train.columns[selector.get_support()]
    print(f"✅ Selected {len(selected_features)} features out of {X_train.shape[1]}")
    print("Top 10 Selected Features:", list(selected_features[:10]))
    
    # Scaling
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_train_scaled = scaler.fit_transform(X_train_selected)
    X_test_scaled = scaler.transform(X_test_selected)
    
    # Hyperparameter Tuning
    print("\n" + "="*70)
    print("🎯 ADVANCED HYPERPARAMETER TUNING: GradientBoosting & XGBoost")
    print("="*70)
    
    y_binned_train = pd.cut(y_train, bins=5, labels=False)
    cv_stratified_tune = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    
    # Tune models
    random_search_gb = tune_gradient_boosting(X_train_selected, y_train, 
                                             cv_stratified_tune.split(X_train_selected, y_binned_train))
    random_search_xgb = tune_xgboost(X_train_selected, y_train, 
                                    cv_stratified_tune.split(X_train_selected, y_binned_train))
    
    # Final Models
    final_models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE, max_depth=10),
        "Gradient Boosting (Tuned)": random_search_gb.best_estimator_,
        "XGBoost (Tuned)": random_search_xgb.best_estimator_,
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=15, 
                                             min_samples_split=10, random_state=RANDOM_STATE),
        "SVR": SVR(C=100, gamma='auto', kernel='rbf'),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=11, weights='distance', metric='manhattan'),
        "Lasso Regression": Lasso(alpha=0.01, max_iter=10000),
        "Ridge Regression": Ridge(alpha=1.0)
    }
    
    # Cross-validation setup
    y_binned = pd.cut(y, bins=5, labels=False)
    cv_stratified = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    
    # Train and evaluate models
    results = {}
    
    for model_name, model in final_models.items():
        print(f"\n🚀 Training model: {model_name}")
        
        # Select appropriate data
        if model_name in [
            "Linear Regression",
            "Ridge Regression",
            "Lasso Regression",
            "KNN Regressor",
            "SVR",
        ]:
            X_tr, X_te = X_train_scaled, X_test_scaled
        else:
            X_tr, X_te = X_train_selected, X_test_selected
        
        # Fit model
        model.fit(X_tr, y_train)
        
        # Predict
        y_pred_train = model.predict(X_tr)
        y_pred_test = model.predict(X_te)
        
        # Calculate metrics
        train_metrics = calculate_regression_metrics(y_train, y_pred_train, "Train ")
        test_metrics = calculate_regression_metrics(y_test, y_pred_test, "Test ")
        
        # Cross-validation
        scores = cross_validate(
            model, X_tr, y_train,
            cv=cv_stratified.split(X_tr, pd.cut(y_train, bins=5, labels=False)),
            scoring=['r2', 'neg_mean_absolute_error'],
            n_jobs=-1
        )
        test_metrics["CV R² Mean"] = scores['test_r2'].mean()
        test_metrics["CV R² Std"] = scores['test_r2'].std()
        test_metrics["CV MAE Mean"] = -scores['test_neg_mean_absolute_error'].mean()
        
        results[model_name] = {**train_metrics, **test_metrics}
        
        print(
            f"✅ Test Results: R² = {test_metrics['Test R²']:.4f}, "
            f"MAE = {test_metrics['Test MAE']:.4f}"
        )
    
    # Results Summary
    print("\n" + "=" * 95)
    print("📋 FINAL Model Comparison (Test R²) — AFTER TUNING GradientBoosting & XGBoost")
    print("=" * 95)
    
    results_df = pd.DataFrame(results).T
    sorted_results = results_df.sort_values("Test R²", ascending=False)
    
    display_cols = [
        "Test R²",
        "Test MAE",
        "CV R² Mean",
        "CV R² Std",
        "CV MAE Mean",
        "Train R²"
    ]
    print(sorted_results[display_cols].round(4))
    
    # Save best model
    best_model_name = sorted_results.index[0]
    best_model = final_models[best_model_name]
    print(f"\n✅ Best Model: {best_model_name}")
    
    # Visualizations
    plot_model_comparison(results_df)
    plot_residuals(best_model, X_te, y_test, best_model_name)
    
    # Optional prediction for new student
    print("\n" + "="*70)
    user_choice = input("🎓 Would you like to predict a final grade for a student? (yes/no): ").strip().lower()
    
    if user_choice == "yes":
        predict_student_grade(best_model, selector, scaler, X_train.columns)
    else:
        print("⏭️  Skipping prediction. Thank you for using the system!")
    
    print("\n✅ Program completed successfully.")

if __name__ == "__main__":
    main()