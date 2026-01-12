"""
Model Improvement Script
This script implements key improvements to boost model accuracy
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (f1_score, roc_auc_score, precision_score, 
                             recall_score, classification_report, confusion_matrix)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier
import warnings
warnings.filterwarnings('ignore')

# Optional imports - will use if available
try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("Warning: XGBoost not available. Install with: pip install xgboost")

try:
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False
    print("Warning: LightGBM not available. Install with: pip install lightgbm")

try:
    from imblearn.over_sampling import SMOTE, ADASYN
    from imblearn.combine import SMOTETomek
    HAS_IMBLEARN = True
except ImportError:
    HAS_IMBLEARN = False
    print("Warning: imbalanced-learn not available. Install with: pip install imbalanced-learn")


def enhanced_data_preparation(filepath):
    """
    Enhanced data preparation with additional feature engineering
    """
    df = pd.read_csv(filepath)
    df.drop(["customerID"], inplace=True, axis=1)
    
    # Handle TotalCharges
    df.TotalCharges = df.TotalCharges.replace(" ", np.nan)
    df.TotalCharges.fillna(0, inplace=True)
    df.TotalCharges = df.TotalCharges.astype(float)
    
    # Binary encoding
    cols1 = ['Partner', 'Dependents', 'PaperlessBilling', 'Churn', 'PhoneService']
    for col in cols1:
        df[col] = df[col].apply(lambda x: 0 if x == "No" else 1)
   
    df.gender = df.gender.apply(lambda x: 0 if x == "Male" else 1)
    df.MultipleLines = df.MultipleLines.map({'No phone service': 0, 'No': 0, 'Yes': 1})
    
    cols2 = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
             'TechSupport', 'StreamingTV', 'StreamingMovies']
    for col in cols2:
        df[col] = df[col].map({'No internet service': 0, 'No': 0, 'Yes': 1})
    
    # One-hot encoding
    df = pd.get_dummies(df, columns=['InternetService', 'Contract', 'PaymentMethod'], drop_first=True)
    
    # ========== NEW FEATURE ENGINEERING ==========
    
    # 1. Service bundle features
    df['num_addon_services'] = (df['OnlineSecurity'] + df['OnlineBackup'] + 
                                df['DeviceProtection'] + df['TechSupport'] + 
                                df['StreamingTV'] + df['StreamingMovies'])
    
    df['streaming_bundle'] = df['StreamingTV'] * df['StreamingMovies']
    df['security_bundle'] = df['OnlineSecurity'] * df['DeviceProtection']
    
    # 2. Temporal features
    df['tenure_squared'] = df['tenure'] ** 2
    df['tenure_log'] = np.log1p(df['tenure'])
    df['is_new_customer'] = (df['tenure'] <= 3).astype(int)
    df['is_long_term'] = (df['tenure'] >= 24).astype(int)
    
    # 3. Charge ratio features
    df['avg_monthly_charge'] = df['TotalCharges'] / (df['tenure'] + 1)
    df['charge_ratio'] = df['TotalCharges'] / (df['MonthlyCharges'] * df['tenure'] + 1)
    
    # 4. High-risk customer profile
    # Check if Contract_Month-to-month exists (it might be named differently)
    contract_cols = [col for col in df.columns if 'Contract' in col]
    internet_cols = [col for col in df.columns if 'InternetService' in col]
    payment_cols = [col for col in df.columns if 'PaymentMethod' in col]
    
    if contract_cols and internet_cols and payment_cols:
        # Try to identify month-to-month, fiber optic, and electronic check
        month_to_month = [col for col in contract_cols if 'month' in col.lower() or 'Month' in col]
        fiber_optic = [col for col in internet_cols if 'Fiber' in col or 'fiber' in col]
        electronic_check = [col for col in payment_cols if 'Electronic' in col or 'electronic' in col]
        
        if month_to_month and fiber_optic and electronic_check:
            df['high_risk_profile'] = (
                (df[month_to_month[0]] == 1) & 
                (df[fiber_optic[0]] == 1) & 
                (df[electronic_check[0]] == 1)
            ).astype(int)
        else:
            df['high_risk_profile'] = 0
    
    # 5. Internet service value
    if internet_cols:
        fiber_col = [col for col in internet_cols if 'Fiber' in col or 'fiber' in col]
        if fiber_col:
            df['internet_service_value'] = df[fiber_col[0]] * df['MonthlyCharges']
        else:
            df['internet_service_value'] = 0
    
    # 6. Tenure groups
    def tenure_group(tenure):
        if tenure <= 12: return 1
        elif tenure <= 24: return 2
        elif tenure <= 36: return 3
        elif tenure <= 48: return 4
        elif tenure <= 60: return 5
        else: return 6
    
    df['tenure_group'] = df['tenure'].apply(tenure_group)
    
    return df


def optimize_threshold(y_true, y_proba):
    """
    Find optimal threshold for F1 score
    """
    thresholds = np.arange(0.1, 0.9, 0.01)
    f1_scores = []
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        f1 = f1_score(y_true, y_pred)
        f1_scores.append(f1)
    
    optimal_threshold = thresholds[np.argmax(f1_scores)]
    optimal_f1 = max(f1_scores)
    
    return optimal_threshold, optimal_f1


def evaluate_model(model, X_train, y_train, X_test, y_test, model_name="Model"):
    """
    Comprehensive model evaluation
    """
    # Train model
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics with standard threshold (0.5)
    f1_std = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    precision_std = precision_score(y_test, y_pred)
    recall_std = recall_score(y_test, y_pred)
    
    # Optimize threshold
    optimal_threshold, optimal_f1 = optimize_threshold(y_test, y_proba)
    y_pred_optimal = (y_proba >= optimal_threshold).astype(int)
    precision_opt = precision_score(y_test, y_pred_optimal)
    recall_opt = recall_score(y_test, y_pred_optimal)
    
    print(f"\n{'='*70}")
    print(f"{model_name}")
    print(f"{'='*70}")
    print(f"\n{'Metric':<25} {'Standard (0.5)':<20} {'Optimal ({:.3f})':<20}".format(optimal_threshold))
    print(f"{'-'*70}")
    print(f"{'F1 Score':<25} {f1_std:<20.4f} {optimal_f1:<20.4f}")
    print(f"{'ROC-AUC':<25} {roc_auc:<20.4f} {roc_auc:<20.4f}")
    print(f"{'Precision':<25} {precision_std:<20.4f} {precision_opt:<20.4f}")
    print(f"{'Recall':<25} {recall_std:<20.4f} {recall_opt:<20.4f}")
    print(f"\nClassification Report (Optimal Threshold):")
    print(classification_report(y_test, y_pred_optimal))
    
    return {
        'model_name': model_name,
        'model': model,
        'f1_standard': f1_std,
        'f1_optimal': optimal_f1,
        'roc_auc': roc_auc,
        'precision_standard': precision_std,
        'precision_optimal': precision_opt,
        'recall_standard': recall_std,
        'recall_optimal': recall_opt,
        'optimal_threshold': optimal_threshold,
        'y_proba': y_proba
    }


def main():
    """
    Main function to test improved models
    """
    print("Loading and preparing data...")
    # Try multiple possible file paths
    possible_paths = [
        "Telco-Customer-Churn.csv",
        "C:/Data/Telco-Customer-Churn.csv",
        "./Telco-Customer-Churn.csv",
        "../Telco-Customer-Churn.csv"
    ]
    
    df = None
    for filepath in possible_paths:
        try:
            df = enhanced_data_preparation(filepath)
            print(f"Successfully loaded data from: {filepath}")
            break
        except FileNotFoundError:
            continue
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            continue
    
    if df is None:
        print("\n" + "="*70)
        print("ERROR: Could not find data file.")
        print("="*70)
        print("Please ensure the Telco-Customer-Churn.csv file is in one of these locations:")
        for path in possible_paths:
            print(f"  - {path}")
        print("\nOr update the 'possible_paths' list in the script with your data file path.")
        return None
    
    # Prepare features and target
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    print(f"Number of features: {X_train.shape[1]}")
    print(f"Churn rate in training: {y_train.mean():.3f}")
    print(f"Churn rate in test: {y_test.mean():.3f}")
    
    # ========== MODEL 1: Improved Random Forest ==========
    print("\n\n" + "="*60)
    print("MODEL 1: Improved Random Forest")
    print("="*60)
    
    rf_improved = RandomForestClassifier(
        n_estimators=1000,
        max_depth=12,  # Slightly deeper
        min_samples_split=4,
        min_samples_leaf=2,
        max_features='sqrt',
        class_weight={0: 1, 1: 3},  # Increased weight
        criterion='entropy',
        random_state=42,
        n_jobs=-1
    )
    
    results_rf = evaluate_model(rf_improved, X_train, y_train, X_test, y_test, 
                                "Improved Random Forest")
    
    # ========== MODEL 2: XGBoost ==========
    results_xgb = None
    if HAS_XGBOOST:
        print("\n\n" + "="*60)
        print("MODEL 2: XGBoost")
        print("="*60)
        
        xgb_model = XGBClassifier(
            scale_pos_weight=3,
            max_depth=6,
            learning_rate=0.1,
            n_estimators=200,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            gamma=0.1,
            random_state=42,
            eval_metric='logloss',
            use_label_encoder=False
        )
        
        results_xgb = evaluate_model(xgb_model, X_train, y_train, X_test, y_test, "XGBoost")
    else:
        print("\n\n" + "="*60)
        print("MODEL 2: XGBoost - SKIPPED (not installed)")
        print("="*60)
    
    # ========== MODEL 3: LightGBM ==========
    results_lgbm = None
    if HAS_LIGHTGBM:
        print("\n\n" + "="*60)
        print("MODEL 3: LightGBM")
        print("="*60)
        
        lgbm_model = LGBMClassifier(
            class_weight={0: 1, 1: 3},
            max_depth=6,
            learning_rate=0.1,
            n_estimators=200,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=20,
            random_state=42,
            verbose=-1
        )
        
        results_lgbm = evaluate_model(lgbm_model, X_train, y_train, X_test, y_test, "LightGBM")
    else:
        print("\n\n" + "="*60)
        print("MODEL 3: LightGBM - SKIPPED (not installed)")
        print("="*60)
    
    # ========== MODEL 4: Random Forest with SMOTE ==========
    results_rf_smote = None
    if HAS_IMBLEARN:
        print("\n\n" + "="*60)
        print("MODEL 4: Random Forest with SMOTE")
        print("="*60)
        
        smote = SMOTE(random_state=42, k_neighbors=5)
        X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
        
        rf_smote = RandomForestClassifier(
            n_estimators=1000,
            max_depth=12,
            min_samples_split=4,
            min_samples_leaf=2,
            max_features='sqrt',
            criterion='entropy',
            random_state=42,
            n_jobs=-1
        )
        
        results_rf_smote = evaluate_model(rf_smote, X_train_smote, y_train_smote, 
                                          X_test, y_test, "RF with SMOTE")
    else:
        print("\n\n" + "="*60)
        print("MODEL 4: Random Forest with SMOTE - SKIPPED (imbalanced-learn not installed)")
        print("="*60)
    
    # ========== MODEL 5: Stacking Ensemble ==========
    results_stacking = None
    print("\n\n" + "="*60)
    print("MODEL 5: Stacking Ensemble")
    print("="*60)
    
    base_models = [
        ('rf', RandomForestClassifier(
            n_estimators=500, max_depth=10, 
            class_weight={0: 1, 1: 3}, random_state=42, n_jobs=-1
        ))
    ]
    
    # Add XGBoost if available
    if HAS_XGBOOST:
        base_models.append(('xgb', XGBClassifier(
            scale_pos_weight=3, max_depth=5, n_estimators=150,
            random_state=42, use_label_encoder=False, eval_metric='logloss'
        )))
    
    # Add LightGBM if available
    if HAS_LIGHTGBM:
        base_models.append(('lgbm', LGBMClassifier(
            class_weight={0: 1, 1: 3}, max_depth=5, n_estimators=150,
            random_state=42, verbose=-1
        )))
    
    # Add Gradient Boosting as fallback
    if len(base_models) == 1:
        base_models.append(('gb', GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            random_state=42
        )))
    
    stacking_model = StackingClassifier(
        estimators=base_models,
        final_estimator=LogisticRegression(class_weight={0: 1, 1: 3}, random_state=42),
        cv=5
    )
    
    results_stacking = evaluate_model(stacking_model, X_train, y_train, 
                                     X_test, y_test, "Stacking Ensemble")
    
    # ========== SUMMARY ==========
    print("\n\n" + "="*100)
    print("COMPREHENSIVE RESULTS SUMMARY")
    print("="*100)
    
    # Collect all results (only non-None results)
    all_results = [results_rf]
    if results_xgb is not None:
        all_results.append(results_xgb)
    if results_lgbm is not None:
        all_results.append(results_lgbm)
    if results_rf_smote is not None:
        all_results.append(results_rf_smote)
    if results_stacking is not None:
        all_results.append(results_stacking)
    
    # Print detailed summary table
    print(f"\n{'Model':<25} {'F1 Score':<12} {'ROC-AUC':<12} {'Precision':<12} {'Recall':<12} {'Threshold':<12}")
    print("-" * 100)
    
    for result in all_results:
        print(f"{result['model_name']:<25} "
              f"{result['f1_optimal']:<12.4f} "
              f"{result['roc_auc']:<12.4f} "
              f"{result['precision_optimal']:<12.4f} "
              f"{result['recall_optimal']:<12.4f} "
              f"{result['optimal_threshold']:<12.3f}")
    
    # Sort by F1 score
    results_summary = sorted(all_results, key=lambda x: x['f1_optimal'], reverse=True)
    
    print("\n" + "="*100)
    print("RANKING BY F1 SCORE (Optimal Threshold)")
    print("="*100)
    
    for i, result in enumerate(results_summary, 1):
        print(f"{i}. {result['model_name']:<25} F1: {result['f1_optimal']:.4f} | "
              f"ROC-AUC: {result['roc_auc']:.4f} | "
              f"Precision: {result['precision_optimal']:.4f} | "
              f"Recall: {result['recall_optimal']:.4f}")
    
    print("\n" + "="*100)
    print("BEST MODEL:", results_summary[0]['model_name'])
    print("="*100)
    print(f"F1 Score (Optimal):    {results_summary[0]['f1_optimal']:.4f}")
    print(f"ROC-AUC:                {results_summary[0]['roc_auc']:.4f}")
    print(f"Precision (Optimal):    {results_summary[0]['precision_optimal']:.4f}")
    print(f"Recall (Optimal):       {results_summary[0]['recall_optimal']:.4f}")
    print(f"Optimal Threshold:      {results_summary[0]['optimal_threshold']:.3f}")
    print("="*100)
    
    # Return best model and results
    best_model_info = results_summary[0]
    return {
        'model': best_model_info['model'],
        'model_name': best_model_info['model_name'],
        'metrics': {
            'f1_score': best_model_info['f1_optimal'],
            'roc_auc': best_model_info['roc_auc'],
            'precision': best_model_info['precision_optimal'],
            'recall': best_model_info['recall_optimal'],
            'optimal_threshold': best_model_info['optimal_threshold']
        },
        'all_results': all_results
    }


if __name__ == "__main__":
    best_model = main()
