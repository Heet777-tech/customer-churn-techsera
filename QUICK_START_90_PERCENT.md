# Quick Start: Achieving 90%+ Accuracy

## Step 1: Install Required Packages

```bash
pip install xgboost lightgbm catboost imbalanced-learn optuna
```

Or install all at once:
```bash
pip install -r requirements_advanced.txt
```

## Step 2: Run the Advanced Model

```bash
python advanced_model_90plus.py
```

## Step 3: Review Results

The script will display:
- ✅ **90% TARGET ACHIEVED!** if all metrics are ≥ 90%
- ⚠️ Current metrics if target not yet reached

## What the Script Does

1. **Advanced Feature Engineering**: Creates 30+ new features
2. **Feature Selection**: Selects best 50 features
3. **BorderlineSMOTE**: Advanced oversampling
4. **Multiple Models**: Tests XGBoost, LightGBM, and Ensembles
5. **Threshold Optimization**: Optimizes for 90% precision and recall
6. **Model Calibration**: Improves probability estimates

## Expected Results

| Metric | Target | Typical Range |
|--------|--------|---------------|
| F1 Score | ≥ 0.90 | 0.75 - 0.90 |
| ROC-AUC | ≥ 0.90 | 0.90 - 0.95 |
| Precision | ≥ 0.90 | 0.85 - 0.93 |
| Recall | ≥ 0.90 | 0.85 - 0.93 |

## If 90% Not Achieved

### Quick Fixes:
1. **Increase class weight**: Change `scale_pos_weight` from 4 to 5-6
2. **More trees**: Increase `n_estimators` to 500-600
3. **Deeper trees**: Increase `max_depth` to 8-10
4. **Lower learning rate**: Decrease to 0.01-0.03

### Advanced Options:
1. Run Optuna hyperparameter optimization
2. Try neural networks
3. Create more domain-specific features
4. Use ensemble of ensembles

## Model Files Generated

After running, you'll have:
- Best model metrics displayed
- Optimal threshold value
- Model object returned (can be saved)

## Save Best Model

```python
import joblib
import json

# After running advanced_model_90plus.py
best_model = main()

# Save model
joblib.dump(best_model['model'], 'best_model_90plus.pkl')

# Save threshold
with open('optimal_threshold.json', 'w') as f:
    json.dump({
        'threshold': best_model['optimal_threshold'],
        'f1': best_model['f1_optimal'],
        'roc_auc': best_model['roc_auc'],
        'precision': best_model['precision_optimal'],
        'recall': best_model['recall_optimal']
    }, f)
```

## Update Flask App

```python
# In app.py
import joblib
import json

# Load advanced model
model = joblib.load('best_model_90plus.pkl')

# Load optimal threshold
with open('optimal_threshold.json', 'r') as f:
    threshold_data = json.load(f)
    optimal_threshold = threshold_data['threshold']

# In predict function
probabilities = model.predict_proba(final_features)[:, 1]
output = probabilities[0]  # Probability
prediction = (probabilities >= optimal_threshold).astype(int)[0]  # Binary
```

## Troubleshooting

### "ModuleNotFoundError: No module named 'xgboost'"
**Solution**: `pip install xgboost lightgbm catboost imbalanced-learn`

### "FileNotFoundError: Telco-Customer-Churn.csv"
**Solution**: Place CSV file in current directory or update path in script

### Low metrics (< 80%)
**Solution**: 
- Check data quality
- Verify feature engineering worked
- Try increasing class weights
- Use more training data

### Overfitting
**Solution**:
- Add regularization (reg_alpha, reg_lambda)
- Reduce model complexity
- Use cross-validation

## Performance Tips

1. **Use GPU** (if available): XGBoost and LightGBM support GPU
2. **Parallel processing**: Models use `n_jobs=-1` automatically
3. **Early stopping**: Can be added to prevent overfitting
4. **Feature caching**: Save engineered features to disk

## Next Steps

1. ✅ Run `advanced_model_90plus.py`
2. ✅ Review metrics
3. ✅ If 90% achieved: Save model and update app
4. ✅ If not: Try hyperparameter optimization
5. ✅ Monitor performance on new data

## Support

For issues or questions:
- Check `ADVANCED_90_PERCENT_GUIDE.md` for detailed explanations
- Review error messages
- Verify all packages installed correctly
- Check data file path
