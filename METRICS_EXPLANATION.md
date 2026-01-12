# Model Metrics Explanation

## Metrics Reported by improve_model.py

The `improve_model.py` script evaluates 5 different models and reports the following metrics for each:

### 1. **F1 Score**
- **What it measures**: Harmonic mean of Precision and Recall
- **Range**: 0 to 1 (higher is better)
- **Formula**: F1 = 2 × (Precision × Recall) / (Precision + Recall)
- **Why it matters**: Best single metric for imbalanced datasets. Balances precision and recall.

### 2. **ROC-AUC (Area Under the ROC Curve)**
- **What it measures**: Model's ability to distinguish between churn and no-churn
- **Range**: 0 to 1 (higher is better)
- **Interpretation**: 
  - 0.5 = Random guessing
  - 0.7-0.8 = Acceptable
  - 0.8-0.9 = Excellent
  - >0.9 = Outstanding
- **Why it matters**: Measures overall model performance across all thresholds

### 3. **Precision**
- **What it measures**: Of all customers predicted to churn, how many actually churn
- **Range**: 0 to 1 (higher is better)
- **Formula**: Precision = True Positives / (True Positives + False Positives)
- **Why it matters**: Low precision means many false alarms (wasted retention efforts)

### 4. **Recall (Sensitivity)**
- **What it measures**: Of all customers who actually churn, how many did we catch
- **Range**: 0 to 1 (higher is better)
- **Formula**: Recall = True Positives / (True Positives + False Negatives)
- **Why it matters**: Low recall means missing many customers who will churn

### 5. **Optimal Threshold**
- **What it measures**: The probability threshold that maximizes F1 score
- **Default**: 0.5 (50% probability)
- **Optimal**: Often 0.3-0.4 for imbalanced data
- **Why it matters**: Using optimal threshold can significantly improve F1 score

---

## Output Format

The script provides metrics in two formats:

### Standard Threshold (0.5)
- Uses default 50% probability threshold
- Good baseline comparison

### Optimal Threshold
- Uses threshold that maximizes F1 score
- Usually better for imbalanced data
- **This is the recommended metric to use**

---

## Models Tested

1. **Improved Random Forest**
   - Enhanced hyperparameters
   - Class weight: {0:1, 1:3}

2. **XGBoost**
   - Gradient boosting algorithm
   - Often best for tabular data

3. **LightGBM**
   - Fast gradient boosting
   - Good alternative to XGBoost

4. **RF with SMOTE**
   - Random Forest with synthetic oversampling
   - Better handles class imbalance

5. **Stacking Ensemble**
   - Combines multiple models
   - Usually most accurate

---

## How to Run

```bash
python improve_model.py
```

**Note**: Make sure the `Telco-Customer-Churn.csv` file is in one of these locations:
- `Telco-Customer-Churn.csv` (current directory)
- `C:/Data/Telco-Customer-Churn.csv`
- Or update the `possible_paths` list in the script

---

## Expected Results

Based on typical improvements:

| Model | F1 Score | ROC-AUC | Precision | Recall |
|-------|----------|---------|-----------|--------|
| Current (RF) | 0.62 | 0.85 | 0.59 | 0.66 |
| Improved RF | 0.65-0.68 | 0.86-0.88 | 0.62-0.65 | 0.68-0.72 |
| XGBoost | 0.68-0.72 | 0.88-0.90 | 0.65-0.70 | 0.70-0.75 |
| LightGBM | 0.67-0.71 | 0.87-0.89 | 0.64-0.69 | 0.69-0.74 |
| RF + SMOTE | 0.66-0.69 | 0.87-0.89 | 0.63-0.67 | 0.69-0.73 |
| Stacking | 0.70-0.75 | 0.89-0.92 | 0.68-0.73 | 0.72-0.78 |

*Note: Actual results depend on your specific dataset*

---

## Interpreting Results

### Best Model Selection
- **Primary metric**: F1 Score (optimal threshold)
- **Secondary metric**: ROC-AUC
- **Business context**: 
  - High precision = Fewer false alarms (important if retention costs are high)
  - High recall = Catch more churners (important if missing churners is costly)

### Trade-offs
- **High Precision, Low Recall**: Few false alarms, but miss many churners
- **Low Precision, High Recall**: Catch most churners, but many false alarms
- **Balanced (F1)**: Good balance for most business cases

---

## Next Steps After Running

1. **Identify Best Model**: Check the summary table
2. **Save Best Model**: Use the returned model object
3. **Update app.py**: Replace current model with best performing one
4. **Update Threshold**: Use optimal threshold in predictions
5. **Monitor Performance**: Track metrics on new data
