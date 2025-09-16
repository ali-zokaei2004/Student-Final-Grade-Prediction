# Student Final Grade Prediction

## Project Overview
This project implements an advanced machine learning system for predicting student final grades (G3) based on academic performance, demographic factors, and lifestyle habits. The system employs multiple regression algorithms with hyperparameter tuning and provides an interactive interface for making predictions on new student data.

## Dataset
- **Source**: student-mat.csv (UCI Student Performance Dataset)
- **Target Variable**: "G3" (final grade, scale 0-20)
- **Features**: 32 attributes including academic, demographic, and social factors

## Key Features
- **Data Preprocessing**: Handles missing values and zero grades by median imputation
- **Feature Engineering**: Creates new meaningful features from existing data
- **Advanced Tuning**: Implements RandomizedSearchCV for Gradient Boosting and XGBoost
- **Multiple Algorithms**: Evaluates 9 different regression models
- **Interactive Prediction**: Command-line interface for predicting grades of new students
- **Comprehensive Evaluation**: Uses multiple regression metrics and cross-validation

## Requirements

### Python Libraries
- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- xgboost
- joblib
- scipy

### Installation
```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost joblib scipy
```

## Methodology

### 1. Data Preprocessing
- Loaded dataset from CSV file
- Replaced zero G3 values with median of non-zero grades
- Applied one-hot encoding to categorical variables

### 2. Feature Engineering
Created new features including:
- G_Avg: Average of G1 and G2 scores
- G_Diff: Absolute difference between G1 and G2
- G_Trend: Improvement trend from G1 to G2
- Study_Efficiency: Grade average relative to study time
- Absences_Impact: Grade average relative to absences

### 3. Feature Selection
- Used SelectKBest with f_regression to select top 30 features
- Applied Min-Max scaling to normalize features

### 4. Models Implemented
The project evaluates nine regression algorithms:
1. **Linear Regression**
2. **Decision Tree** (with max_depth=10)
3. **Gradient Boosting** (tuned with RandomizedSearchCV)
4. **XGBoost** (tuned with RandomizedSearchCV)
5. **Random Forest** (n_estimators=100, max_depth=15)
6. **Support Vector Regression** (SVR with RBF kernel)
7. **K-Nearest Neighbors** (KNN with k=11)
8. **Lasso Regression** (alpha=0.01)
9. **Ridge Regression** (alpha=1.0)

### 5. Evaluation Metrics
For each model, the following metrics are calculated:
- R² Score (Train and Test)
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Cross-validation R² (5-fold stratified)
- Cross-validation MAE

### 6. Visualization
- Comparative horizontal bar chart showing R² scores across models
- Train vs Test R² comparison chart
- Residual analysis plots for the best model

## Usage

1. Ensure the dataset path is correct in the code (`DATA_PATH` variable)
2. Run the script:
```bash
python student_grade_prediction.py
```

3. The system will:
   - Load and preprocess the data
   - Perform feature engineering and selection
   - Tune hyperparameters for Gradient Boosting and XGBoost
   - Train and evaluate all models
   - Display performance comparison
   - Generate visualizations
   - Optionally prompt for new student prediction

## Expected Output

- Performance metrics table for all models
- Model comparison visualizations
- Residual analysis for the best model
- Interactive prediction interface for new students (optional)

## Key Functions

- `load_and_preprocess_data()`: Handles data loading and zero-grade imputation
- `engineer_features()`: Creates new features from existing data
- `calculate_regression_metrics()`: Comprehensive evaluation function
- `tune_gradient_boosting()`: Hyperparameter tuning for Gradient Boosting
- `tune_xgboost()`: Hyperparameter tuning for XGBoost
- `predict_student_grade()`: Interactive interface for new predictions

## Interpretation Guide

- **R² Score**: Proportion of variance explained by the model (higher is better)
- **MAE**: Average absolute error in grade prediction (lower is better)
- **RMSE**: Average squared error (penalizes large errors more)
- **Residual Plots**: Show pattern of prediction errors
- **CV Scores**: Indicate model stability across different data splits

## Potential Improvements

1. Additional feature engineering based on domain knowledge
2. More sophisticated hyperparameter tuning for all models
3. Ensemble methods combining top-performing models
4. Deployment as web application with graphical interface
5. Integration with student information systems

## Notes

- The random state is fixed (42) for reproducibility
- Stratified k-fold cross-validation ensures representative sampling
- Min-Max scaling preserves the original distribution while normalizing the range
- The system handles both numerical and categorical features appropriately

This project provides a robust framework for educational data mining and can be adapted to other prediction tasks in educational contexts.

**Author**: Ali Zokaei  
**Libraries**: pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost