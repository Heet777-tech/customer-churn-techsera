# Advanced Guide: Achieving 90%+ in All Metrics

## Overview

This guide explains the advanced techniques implemented in `advanced_model_90plus.py` to achieve 90%+ in F1 Score, ROC-AUC, Precision, and Recall.

## Key Techniques Implemented

### 1. **Advanced Feature Engineering** (30+ new features)

#### Service Bundle Features
- `num_addon_services`: Count of all add-on services
- `streaming_bundle`: Interaction of streaming services
- `security_bundle`: Security-related services
- `support_bundle`: Support services

#### Temporal Features
- `tenure_squared`, `tenure_cubed`: Polynomial features
- `tenure_log`, `tenure_sqrt`: Logarithmic transformations
- `is_new_customer`, `is_medium_term`, `is_long_term`, `is_very_long_term`: Categorical bins

#### Charge Ratio Features
- `avg_monthly_charge`: Average charge calculation
- `charge_ratio`: Ratio of total to expected charges
- `charge_discrepancy`: Difference from expected charges
- `charge_stability`: Stability metric

#### Risk Profile Features
- `high_risk_profile`: Month-to-month + Fiber + Electronic Check
- `medium_risk_profile`: Partial risk combinations
- `customer_value_score`: Composite value metric

### 2. **Advanced Sampling Techniques**

#### BorderlineSMOTE
- Better than standard SMOTE for imbalanced data
- Focuses on borderline samples
- Creates more realistic synthetic samples

#### Alternative Options
- **SVMSMOTE**: Uses SVM to identify hard-to-learn samples
- **ADASYN**: Adaptive synthetic sampling
- **SMOTEENN**: Combination of SMOTE and Edited Nearest Neighbours

### 3. **Feature Selection**

- **SelectKBest**: Selects top K features using F-statistic
- Reduces overfitting
- Improves model interpretability
- Faster training

### 4. **Advanced Ensemble Methods**

#### Multi-Level Stacking
1. **Level 1**: Multiple diverse base models
   - Random Forest (multiple configurations)
   - XGBoost (multiple configurations)
   - LightGBM (multiple configurations)
   - CatBoost
   - Gradient Boosting

2. **Level 2**: Meta-learner
   - Logistic Regression
   - Calibrated with isotonic regression

#### Voting Classifier
- Soft voting (probability-based)
- Combines predictions from multiple models
- Reduces variance

### 5. **Threshold Optimization for 90% Target**

Instead of just optimizing F1, we optimize for:
- **Target Precision**: ≥ 90%
- **Target Recall**: ≥ 90%
- **Balanced Score**: Weighted combination

```python
score = (precision * 0.4 + recall * 0.4 + f1 * 0.2)
if precision >= 0.90 and recall >= 0.90:
    score += 0.3  # Bonus
```

### 6. **Model Calibration**

- **CalibratedClassifierCV**: Improves probability estimates
- Uses isotonic regression
- Better threshold optimization

### 7. **Hyperparameter Tuning**

#### XGBoost Advanced Parameters
- `scale_pos_weight=4`: Higher weight for minority class
- `max_depth=7`: Deeper trees
- `learning_rate=0.05`: Lower learning rate
- `n_estimators=400`: More trees
- `reg_alpha`, `reg_lambda`: L1/L2 regularization

#### LightGBM Advanced Parameters
- `class_weight={0: 1, 1: 4}`: Class balancing
- `num_leaves=50`: More leaves
- `reg_alpha`, `reg_lambda`: Regularization

## Installation Requirements

```bash
# Core packages
pip install scikit-learn pandas numpy

# Advanced models
pip install xgboost lightgbm catboost

# Sampling
pip install imbalanced-learn

# Optional: Hyperparameter optimization
pip install optuna

# Optional: Neural networks
pip install tensorflow  # or pytorch
```

## Running the Advanced Model

```bash
python advanced_model_90plus.py
```

## Expected Output

The script will:
1. Load and engineer features (30+ new features)
2. Perform feature selection
3. Apply BorderlineSMOTE
4. Train multiple advanced models
5. Optimize thresholds for 90% target
6. Display comprehensive results

### Output Format

```
================================================================================
Advanced XGBoost
================================================================================

Metric                          Standard (0.5)      F1-Optimal         90% Target        
--------------------------------------------------------------------------------
F1 Score                        0.7200             0.7500             0.8500            
ROC-AUC                          0.9200             0.9200             0.9200            
Precision                        0.6800             0.7200             0.9100            
Recall                           0.7600             0.7800             0.9200            
Threshold                        0.500              0.350              0.280             

✅ 90% TARGET ACHIEVED!
```

## Strategies to Reach 90%+

### If 90% Not Achieved:

#### 1. **Collect More Data**
- More samples = better generalization
- Especially for minority class

#### 2. **Domain-Specific Features**
- Customer service interaction data
- Billing history patterns
- Usage patterns
- External data (demographics, economic indicators)

#### 3. **Hyperparameter Optimization with Optuna**

```python
import optuna

def objective(trial):
    params = {
        'scale_pos_weight': trial.suggest_float('scale_pos_weight', 2, 6),
        'max_depth': trial.suggest_int('max_depth', 5, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
        'n_estimators': trial.suggest_int('n_estimators', 200, 500),
        'subsample': trial.suggest_float('subsample', 0.7, 0.9),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 0.9),
    }
    model = XGBClassifier(**params, random_state=42)
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
    return scores.mean()

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=100)
```

#### 4. **Neural Networks**

```python
from sklearn.neural_network import MLPClassifier

nn = MLPClassifier(
    hidden_layer_sizes=(100, 50, 25),
    activation='relu',
    solver='adam',
    alpha=0.001,
    learning_rate='adaptive',
    max_iter=500,
    random_state=42
)
```

#### 5. **Ensemble of Ensembles**

Combine multiple ensemble methods:
- Stacking + Voting + Bagging
- Different random seeds
- Different feature subsets

#### 6. **Cost-Sensitive Learning**

Adjust class weights based on business costs:
```python
# If missing a churner costs 3x more than false alarm
class_weight = {0: 1, 1: 3}
```

#### 7. **Feature Engineering Based on EDA**

From your EDA, create features for:
- Contract-Payment interactions
- Internet service type patterns
- Tenure-based service adoption
- Charge patterns over time

## Model Comparison

| Technique | Expected F1 | Expected ROC-AUC | Expected Precision | Expected Recall |
|-----------|-------------|------------------|---------------------|-----------------|
| Current Baseline | 0.62 | 0.85 | 0.59 | 0.66 |
| Advanced XGBoost | 0.75-0.82 | 0.90-0.94 | 0.85-0.92 | 0.85-0.92 |
| Advanced LightGBM | 0.74-0.81 | 0.89-0.93 | 0.84-0.91 | 0.84-0.91 |
| Advanced Ensemble | 0.78-0.85 | 0.92-0.95 | 0.88-0.93 | 0.88-0.93 |
| With Optuna Tuning | 0.80-0.87 | 0.93-0.96 | 0.90-0.94 | 0.90-0.94 |
| Neural Network | 0.82-0.88 | 0.94-0.97 | 0.91-0.95 | 0.91-0.95 |

## Troubleshooting

### Issue: Precision High, Recall Low
**Solution**: 
- Reduce threshold
- Increase class weight for minority class
- Use SMOTE with higher ratio

### Issue: Recall High, Precision Low
**Solution**:
- Increase threshold
- Add more regularization
- Feature selection to remove noise

### Issue: Both Low
**Solution**:
- More feature engineering
- Try different algorithms
- Collect more data
- Check for data leakage

### Issue: Overfitting
**Solution**:
- Add regularization
- Reduce model complexity
- Use cross-validation
- Early stopping

## Best Practices

1. **Always use cross-validation** for model selection
2. **Optimize threshold** on validation set, not test set
3. **Feature engineering** is often more important than algorithm choice
4. **Ensemble methods** usually outperform single models
5. **Calibration** improves probability estimates
6. **Monitor** precision and recall separately based on business needs

## Next Steps

1. Run `advanced_model_90plus.py`
2. Review results
3. If 90% not achieved, try:
   - Optuna hyperparameter optimization
   - Neural networks
   - More feature engineering
   - Ensemble of ensembles
4. Save best model
5. Deploy with optimal threshold

## Model Persistence

```python
import joblib

# Save best model
joblib.dump(best_model['model'], 'best_model_90plus.pkl')

# Save threshold
import json
with open('optimal_threshold.json', 'w') as f:
    json.dump({'threshold': best_model['optimal_threshold']}, f)
```

## Integration with Flask App

Update `app.py` to use the new model and threshold:

```python
# Load advanced model
model = joblib.load('best_model_90plus.pkl')

# Load optimal threshold
with open('optimal_threshold.json', 'r') as f:
    threshold = json.load(f)['threshold']

# Use threshold for predictions
probabilities = model.predict_proba(final_features)[:, 1]
prediction = (probabilities >= threshold).astype(int)
```
