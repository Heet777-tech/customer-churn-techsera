# Model Accuracy Improvement Suggestions

## Current Model Performance
- **F1 Score**: 0.62
- **ROC-AUC**: 0.85
- **Model**: Random Forest with class_weight={0:1, 1:2}
- **Precision**: 0.59 (churn class)
- **Recall**: 0.66 (churn class)

---

## 1. Advanced Feature Engineering

### A. Interaction Features
Create features that capture relationships between variables:
```python
# Service bundle features
df['num_addon_services'] = (df['OnlineSecurity'] + df['OnlineBackup'] + 
                            df['DeviceProtection'] + df['TechSupport'] + 
                            df['StreamingTV'] + df['StreamingMovies'])

df['streaming_bundle'] = df['StreamingTV'] * df['StreamingMovies']
df['security_bundle'] = df['OnlineSecurity'] * df['DeviceProtection']

# Contract-Payment interaction (high churn indicator)
df['monthly_auto_payment'] = (df['Contract_Month-to-month'] == 1) & 
                             (df['PaymentMethod_Credit card (automatic)'] == 1)

# Internet service value
df['internet_service_value'] = df['InternetService_Fiber optic'] * df['MonthlyCharges']
df['avg_monthly_charge'] = df['TotalCharges'] / (df['tenure'] + 1)  # +1 to avoid division by zero
```

### B. Temporal Features
```python
# Tenure-based features
df['tenure_squared'] = df['tenure'] ** 2
df['tenure_log'] = np.log1p(df['tenure'])
df['is_new_customer'] = (df['tenure'] <= 3).astype(int)
df['is_long_term'] = (df['tenure'] >= 24).astype(int)

# Charge ratio features
df['charge_ratio'] = df['TotalCharges'] / (df['MonthlyCharges'] * df['tenure'] + 1)
df['monthly_charge_per_tenure'] = df['MonthlyCharges'] / (df['tenure'] + 1)
```

### C. Categorical Feature Engineering
```python
# Create tenure groups (as mentioned in EDA but not used in model)
def tenure_group(tenure):
    if tenure <= 12: return 1
    elif tenure <= 24: return 2
    elif tenure <= 36: return 3
    elif tenure <= 48: return 4
    elif tenure <= 60: return 5
    else: return 6

df['tenure_group'] = df['tenure'].apply(tenure_group)

# High-risk customer profile
df['high_risk_profile'] = (
    (df['Contract_Month-to-month'] == 1) & 
    (df['InternetService_Fiber optic'] == 1) & 
    (df['PaymentMethod_Electronic check'] == 1)
).astype(int)
```

### D. Polynomial Features (for non-tree models)
If trying linear models or neural networks:
```python
from sklearn.preprocessing import PolynomialFeatures
# Create polynomial features for key variables
```

---

## 2. Better Handling of Missing Values

Currently, TotalCharges missing values are filled with 0. Consider:
```python
# Instead of filling with 0, use median or mean based on tenure group
df['TotalCharges'] = df['TotalCharges'].replace(" ", np.nan)
df['TotalCharges'] = df['TotalCharges'].astype(float)

# Fill based on tenure group
for group in df['tenure_group'].unique():
    mask = (df['tenure_group'] == group) & df['TotalCharges'].isna()
    median_value = df[df['tenure_group'] == group]['TotalCharges'].median()
    df.loc[mask, 'TotalCharges'] = median_value

# Or use forward fill for new customers
df['TotalCharges'] = df.groupby('customerID')['TotalCharges'].fillna(method='ffill')
```

---

## 3. Feature Selection

### A. Remove Low-Importance Features
```python
from sklearn.feature_selection import SelectFromModel

# After training initial model
selector = SelectFromModel(model, threshold='median', prefit=True)
X_selected = selector.transform(train_x)

# Or use recursive feature elimination
from sklearn.feature_selection import RFE
rfe = RFE(estimator=model, n_features_to_select=15)
X_rfe = rfe.fit_transform(train_x, train_y)
```

### B. Correlation Analysis
Remove highly correlated features:
```python
correlation_matrix = train_x.corr().abs()
upper_triangle = correlation_matrix.where(
    np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
)
high_corr_features = [column for column in upper_triangle.columns 
                     if any(upper_triangle[column] > 0.95)]
```

---

## 4. Advanced Class Imbalance Handling

### A. SMOTE (Synthetic Minority Oversampling)
```python
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

smote = SMOTE(random_state=42, k_neighbors=5)
X_resampled, y_resampled = smote.fit_resample(train_x, train_y)
```

### B. ADASYN (Adaptive Synthetic Sampling)
```python
from imblearn.over_sampling import ADASYN
adasyn = ADASYN(random_state=42)
X_resampled, y_resampled = adasyn.fit_resample(train_x, train_y)
```

### C. Combination of Over/Under Sampling
```python
from imblearn.combine import SMOTETomek
smt = SMOTETomek(random_state=42)
X_resampled, y_resampled = smt.fit_resample(train_x, train_y)
```

### D. Optimize Class Weights
```python
from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight('balanced', classes=np.unique(train_y), y=train_y)
class_weight_dict = {0: class_weights[0], 1: class_weights[1]}

# Or use different ratios
for ratio in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
    model = RandomForestClassifier(class_weight={0: 1, 1: ratio})
    # Test performance
```

---

## 5. Try Alternative Models

### A. Gradient Boosting Models
```python
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

# XGBoost (often performs better than Random Forest)
xgb_model = XGBClassifier(
    scale_pos_weight=3,  # Handle imbalance
    max_depth=6,
    learning_rate=0.1,
    n_estimators=200,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# LightGBM (faster and often more accurate)
lgbm_model = LGBMClassifier(
    class_weight={0: 1, 1: 3},
    max_depth=6,
    learning_rate=0.1,
    n_estimators=200,
    num_leaves=31,
    random_state=42
)

# CatBoost (handles categorical features well)
cat_model = CatBoostClassifier(
    class_weights=[1, 3],
    depth=6,
    learning_rate=0.1,
    iterations=200,
    random_state=42,
    verbose=False
)
```

### B. Stacking Ensemble
```python
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression

# Base models
rf = RandomForestClassifier(n_estimators=1000, max_depth=10, 
                           class_weight={0:1, 1:2}, random_state=42)
xgb = XGBClassifier(scale_pos_weight=3, max_depth=6, random_state=42)
lgbm = LGBMClassifier(class_weight={0:1, 1:3}, max_depth=6, random_state=42)

# Stacking
stacked_model = StackingClassifier(
    estimators=[('rf', rf), ('xgb', xgb), ('lgbm', lgbm)],
    final_estimator=LogisticRegression(class_weight={0:1, 1:3}),
    cv=5
)
```

---

## 6. Improved Hyperparameter Tuning

### A. Use Bayesian Optimization
```python
from skopt import gp_minimize
from skopt.space import Real, Integer
from skopt.utils import use_named_args

# Define search space
space = [
    Integer(100, 2000, name='n_estimators'),
    Integer(3, 15, name='max_depth'),
    Integer(2, 20, name='min_samples_split'),
    Integer(1, 10, name='min_samples_leaf'),
    Real(0.1, 1.0, name='max_features'),
    Real(1.0, 5.0, name='class_weight_ratio')
]

@use_named_args(space=space)
def objective(**params):
    params['class_weight'] = {0: 1, 1: params.pop('class_weight_ratio')}
    model = RandomForestClassifier(**params, random_state=42)
    scores = cross_val_score(model, train_x, train_y, cv=5, scoring='f1')
    return -scores.mean()

result = gp_minimize(objective, space, n_calls=50, random_state=42)
```

### B. Use Optuna (More Advanced)
```python
import optuna

def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 2000),
        'max_depth': trial.suggest_int('max_depth', 3, 15),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
        'max_features': trial.suggest_categorical('max_features', ['auto', 'sqrt', 'log2']),
        'class_weight': {0: 1, 1: trial.suggest_float('class_weight_ratio', 1.0, 5.0)}
    }
    model = RandomForestClassifier(**params, random_state=42)
    scores = cross_val_score(model, train_x, train_y, cv=5, scoring='f1')
    return scores.mean()

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=100)
```

---

## 7. Improved Cross-Validation Strategy

### A. Stratified K-Fold with More Folds
```python
from sklearn.model_selection import StratifiedKFold

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
scores = cross_val_score(model, train_x, train_y, cv=skf, scoring='f1')
```

### B. Time-Based Split (if temporal order matters)
```python
# If data has temporal component, split by time
train_idx = df[df['tenure'] <= threshold].index
test_idx = df[df['tenure'] > threshold].index
```

---

## 8. Threshold Optimization

Optimize the decision threshold for better F1 score:
```python
from sklearn.metrics import f1_score

# Get probabilities
y_proba = model.predict_proba(test_x)[:, 1]

# Try different thresholds
thresholds = np.arange(0.1, 0.9, 0.01)
f1_scores = []

for threshold in thresholds:
    y_pred = (y_proba >= threshold).astype(int)
    f1 = f1_score(test_y, y_pred)
    f1_scores.append(f1)

optimal_threshold = thresholds[np.argmax(f1_scores)]
print(f"Optimal threshold: {optimal_threshold}, F1 Score: {max(f1_scores)}")
```

---

## 9. Feature Scaling for Non-Tree Models

If trying neural networks or SVM:
```python
from sklearn.preprocessing import StandardScaler, RobustScaler

scaler = RobustScaler()  # Less sensitive to outliers than StandardScaler
train_x_scaled = scaler.fit_transform(train_x)
test_x_scaled = scaler.transform(test_x)
```

---

## 10. Outlier Handling

```python
# Identify and handle outliers in numerical features
from scipy import stats

z_scores = np.abs(stats.zscore(df[['MonthlyCharges', 'TotalCharges', 'tenure']]))
df_clean = df[(z_scores < 3).all(axis=1)]

# Or use IQR method
Q1 = df['MonthlyCharges'].quantile(0.25)
Q3 = df['MonthlyCharges'].quantile(0.75)
IQR = Q3 - Q1
df_clean = df[~((df['MonthlyCharges'] < (Q1 - 1.5 * IQR)) | 
                (df['MonthlyCharges'] > (Q3 + 1.5 * IQR)))]
```

---

## 11. Model Evaluation Improvements

### A. Use Multiple Metrics
```python
from sklearn.metrics import (precision_recall_curve, average_precision_score,
                            classification_report, confusion_matrix)

# Precision-Recall Curve (better for imbalanced data)
precision, recall, thresholds = precision_recall_curve(test_y, y_proba)
avg_precision = average_precision_score(test_y, y_proba)

# F-beta score (emphasize recall)
from sklearn.metrics import fbeta_score
f2_score = fbeta_score(test_y, y_pred, beta=2)  # Emphasizes recall more
```

### B. Learning Curves
```python
from sklearn.model_selection import learning_curve

train_sizes, train_scores, val_scores = learning_curve(
    model, train_x, train_y, cv=5, scoring='f1', n_jobs=-1
)
```

---

## 12. Implementation Priority

### High Priority (Quick Wins):
1. ✅ **Feature Engineering** - Add interaction features (num_addon_services, high_risk_profile)
2. ✅ **Try XGBoost/LightGBM** - Often 5-10% improvement
3. ✅ **Threshold Optimization** - Can improve F1 by 0.05-0.10
4. ✅ **Better Class Weight Tuning** - Test ratios 1.5-4.0

### Medium Priority:
5. **SMOTE/ADASYN** - Better handling of imbalance
6. **Feature Selection** - Remove noise
7. **Bayesian Optimization** - Better hyperparameter search
8. **Stacking Ensemble** - Combine multiple models

### Lower Priority (Time-Intensive):
9. **Neural Networks** - If you have more data
10. **Advanced Missing Value Imputation**
11. **Outlier Detection and Handling**

---

## Expected Improvements

With these improvements, you should see:
- **F1 Score**: 0.62 → **0.70-0.75** (12-21% improvement)
- **ROC-AUC**: 0.85 → **0.88-0.92** (3-8% improvement)
- **Precision**: 0.59 → **0.65-0.72**
- **Recall**: 0.66 → **0.70-0.78**

---

## Quick Start Code Template

```python
# 1. Enhanced Feature Engineering
def enhanced_feature_engineering(df):
    # Add interaction features
    df['num_addon_services'] = (df['OnlineSecurity'] + df['OnlineBackup'] + 
                                df['DeviceProtection'] + df['TechSupport'] + 
                                df['StreamingTV'] + df['StreamingMovies'])
    
    df['high_risk_profile'] = (
        (df['Contract_Month-to-month'] == 1) & 
        (df['InternetService_Fiber optic'] == 1) & 
        (df['PaymentMethod_Electronic check'] == 1)
    ).astype(int)
    
    df['avg_monthly_charge'] = df['TotalCharges'] / (df['tenure'] + 1)
    
    return df

# 2. Try XGBoost
from xgboost import XGBClassifier
xgb_model = XGBClassifier(
    scale_pos_weight=3,
    max_depth=6,
    learning_rate=0.1,
    n_estimators=200,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# 3. Optimize Threshold
from sklearn.metrics import f1_score
y_proba = xgb_model.predict_proba(test_x)[:, 1]
thresholds = np.arange(0.1, 0.9, 0.01)
f1_scores = [f1_score(test_y, (y_proba >= t).astype(int)) for t in thresholds]
optimal_threshold = thresholds[np.argmax(f1_scores)]
```

---

## Next Steps

1. Start with feature engineering (quick win)
2. Test XGBoost/LightGBM models
3. Optimize decision threshold
4. If still not satisfied, implement SMOTE and stacking
5. Fine-tune with Bayesian optimization
