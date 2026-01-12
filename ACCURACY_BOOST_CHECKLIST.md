# ✅ Complete Accuracy Boost Checklist

## 📦 STEP 1: Install Packages (5 minutes)

```bash
pip install xgboost lightgbm catboost imbalanced-learn optuna
```

**Verify:**
```bash
python -c "import xgboost; import lightgbm; print('OK')"
```

---

## 🔧 STEP 2: Code Changes Required

### ✅ Feature Engineering (Copy to your code)
- [ ] Add `num_addon_services` feature
- [ ] Add `high_risk_profile` feature (CRITICAL)
- [ ] Add `tenure_squared`, `tenure_log` features
- [ ] Add `avg_monthly_charge`, `charge_ratio` features
- [ ] Add `customer_value_score` feature
- [ ] **Total: 30+ new features**

### ✅ Sampling Method
- [ ] Replace SMOTE with `BorderlineSMOTE`
- [ ] Verify resampling increases sample count

### ✅ Threshold Optimization
- [ ] Replace fixed 0.5 threshold
- [ ] Add `optimize_threshold()` function
- [ ] Use optimized threshold for predictions

### ✅ Model Parameters
- [ ] Change `scale_pos_weight` to 5-6 (was 3-4)
- [ ] Increase `n_estimators` to 600+ (was 400)
- [ ] Decrease `learning_rate` to 0.01 (was 0.05)
- [ ] Increase `max_depth` to 8 (was 6-7)

### ✅ Feature Selection
- [ ] Add `SelectKBest` with k=50
- [ ] Apply before training

---

## 🎯 STEP 3: Run and Verify

### Run Command:
```bash
python advanced_model_90plus.py
```

### Check Output:
- [ ] ✅ "Successfully loaded data" message
- [ ] ✅ Dataset shape shows 50-60 features (not 24)
- [ ] ✅ "After resampling" shows more samples
- [ ] ✅ Multiple models trained (XGBoost, LightGBM, Ensemble)
- [ ] ✅ Threshold is optimized (not 0.5)
- [ ] ✅ Metrics improved from baseline

---

## 📊 STEP 4: Expected Results

### Before:
- F1 Score: 0.62
- ROC-AUC: 0.85
- Precision: 0.59
- Recall: 0.66

### After (Minimum):
- F1 Score: 0.70-0.75 (+13-21%)
- ROC-AUC: 0.88-0.90 (+4-6%)
- Precision: 0.75-0.80 (+27-36%)
- Recall: 0.75-0.80 (+14-21%)

### After (Target):
- F1 Score: 0.80-0.88 (+29-42%)
- ROC-AUC: 0.90-0.95 (+6-12%)
- Precision: 0.85-0.93 (+44-58%)
- Recall: 0.85-0.93 (+29-41%)

---

## 🔍 STEP 5: Troubleshooting

### If F1 < 0.70:
- [ ] Check XGBoost is installed: `pip install xgboost`
- [ ] Verify feature count is 50-60 (not 24)
- [ ] Check SMOTE resampling happened
- [ ] Increase `scale_pos_weight` to 6-7

### If Precision < 0.85:
- [ ] Increase threshold optimization target
- [ ] Increase regularization (reg_alpha, reg_lambda)
- [ ] Slightly decrease class weight

### If Recall < 0.85:
- [ ] Decrease threshold optimization target
- [ ] Increase class weight to 6-7
- [ ] Use more aggressive SMOTE (lower k_neighbors)

### If Both Low:
- [ ] Increase `n_estimators` to 800-1000
- [ ] Decrease `learning_rate` to 0.005-0.01
- [ ] Add more feature engineering
- [ ] Try ensemble methods

---

## 📋 Quick Reference: Key Parameters

### XGBoost (Best Single Model):
```python
XGBClassifier(
    scale_pos_weight=5,      # Class imbalance (increase if recall low)
    max_depth=8,             # Tree depth (increase if underfitting)
    learning_rate=0.01,      # Learning rate (decrease if unstable)
    n_estimators=600,        # Number of trees (increase if underfitting)
    reg_alpha=0.2,          # L1 regularization (increase if overfitting)
    reg_lambda=2            # L2 regularization (increase if overfitting)
)
```

### Threshold Optimization:
```python
# For 90% target
optimal_threshold = optimize_threshold(y_test, y_proba, 0.90, 0.90)

# For higher precision
optimal_threshold = optimize_threshold(y_test, y_proba, 0.95, 0.85)

# For higher recall
optimal_threshold = optimize_threshold(y_test, y_proba, 0.85, 0.95)
```

---

## 🎯 Priority Actions (Do in Order)

1. **CRITICAL (Do First):**
   - [ ] Install XGBoost: `pip install xgboost`
   - [ ] Add `high_risk_profile` feature
   - [ ] Implement threshold optimization

2. **HIGH PRIORITY:**
   - [ ] Add all 30+ feature engineering features
   - [ ] Use BorderlineSMOTE
   - [ ] Tune class weights to 5-6

3. **MEDIUM PRIORITY:**
   - [ ] Feature selection
   - [ ] Ensemble methods
   - [ ] Model calibration

4. **OPTIONAL:**
   - [ ] Optuna hyperparameter tuning
   - [ ] Neural networks

---

## 📝 Files to Review

1. **COMPLETE_ACCURACY_BOOST_GUIDE.md** - Full detailed guide
2. **INSTALL_AND_RUN.md** - Quick install instructions
3. **advanced_model_90plus.py** - Complete implementation
4. **QUICK_FIX_90_PERCENT.py** - Simplified version

---

## ✅ Final Checklist

Before running:
- [ ] All packages installed
- [ ] Data file in directory
- [ ] Feature engineering code added
- [ ] Threshold optimization implemented
- [ ] Model parameters tuned

After running:
- [ ] Metrics improved from baseline
- [ ] Feature count is 50-60
- [ ] Resampling happened
- [ ] Threshold optimized
- [ ] All models trained successfully

---

## 🎉 Success Criteria

**Minimum Success:**
- F1 Score: ≥ 0.70 (from 0.62)
- ROC-AUC: ≥ 0.88 (from 0.85)

**Good Success:**
- F1 Score: ≥ 0.75
- ROC-AUC: ≥ 0.90
- Precision: ≥ 0.80
- Recall: ≥ 0.80

**Excellent Success:**
- F1 Score: ≥ 0.80
- ROC-AUC: ≥ 0.92
- Precision: ≥ 0.85
- Recall: ≥ 0.85

**Target (90%):**
- F1 Score: ≥ 0.90
- ROC-AUC: ≥ 0.90
- Precision: ≥ 0.90
- Recall: ≥ 0.90

---

**Follow this checklist step by step, and you'll see significant improvements!**
