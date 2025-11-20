# Task 5: Decision Trees and Random Forests

## Overview
This project demonstrates the application of tree-based machine learning models (Decision Trees and Random Forests) for heart disease classification. The analysis covers model training, overfitting analysis, feature importance interpretation, and cross-validation evaluation.

## Dataset
- **Name:** Heart Disease Dataset
- **Samples:** 1,025 patient records
- **Features:** 13 medical features
- **Target:** Binary classification (0 = No disease, 1 = Disease present)
- **Class Distribution:** 51.3% positive, 48.7% negative (balanced dataset)

### Features Description
| Feature | Description |
|---------|-------------|
| age | Patient age in years |
| sex | Gender (0=female, 1=male) |
| cp | Chest pain type (0-3) |
| trestbps | Resting blood pressure (mm Hg) |
| chol | Serum cholesterol (mg/dl) |
| fbs | Fasting blood sugar > 120 mg/dl (0/1) |
| restecg | Resting electrocardiographic results (0-2) |
| thalach | Maximum heart rate achieved (bpm) |
| exang | Exercise-induced angina (0/1) |
| oldpeak | ST depression (numeric) |
| slope | Slope of ST segment (0-2) |
| ca | Number of major vessels (0-4) |
| thal | Thalassemia type (0-3) |

## Project Structure
```
.
├── README.md                                    # This file
├── heart.csv                                   # Heart disease dataset
├── heart_disease_analysis.py                   # Main analysis script
├── overfitting_analysis.csv                    # Results from overfitting analysis
├── model_comparison.csv                        # Model performance comparison
├── decision_tree_feature_importance.csv        # DT feature importance scores
├── random_forest_feature_importance.csv        # RF feature importance scores
├── overfitting_analysis.png                    # Visualization of overfitting
├── feature_importance_comparison.png           # Feature importance comparison
└── model_comparison.png                        # Model performance comparison
```

## Key Results

### 1. Decision Tree Classifier
- **Test Accuracy:** 98.54%
- **Tree Depth:** 9
- **Number of Leaves:** 49
- **Training Accuracy:** 100% (indicates overfitting)
- **Most Important Feature:** Chest Pain Type (cp) - 30.0%

### 2. Random Forest Classifier
- **Test Accuracy:** 100%
- **Number of Trees:** 100
- **Mean Cross-Validation Score:** 99.41%
- **Most Important Feature:** Chest Pain Type (cp) - 14.1%
- **Better Generalization:** Lower variance across folds

### 3. Overfitting Analysis
| Max Depth | Training Acc | Testing Acc | Leaves |
|-----------|-------------|-----------|--------|
| 1 | 76.95% | 72.20% | 2 |
| 3 | 84.51% | 85.37% | 8 |
| 5 | 92.93% | 87.32% | 24 |
| 7 | 99.15% | 95.12% | 44 |
| 9 | 100.00% | 98.54% | 49 |
| 15 | 100.00% | 98.54% | 49 |

**Key Insight:** Optimal depth is 9, after which test accuracy plateaus while training accuracy remains at 100%.

### 4. Feature Importance (Top 5)

#### Decision Tree
1. Chest Pain Type (cp) - 29.99%
2. Number of Major Vessels (ca) - 12.86%
3. Age - 11.49%
4. Cholesterol (chol) - 9.95%
5. Thalassemia (thal) - 7.91%

#### Random Forest
1. Chest Pain Type (cp) - 14.10%
2. Number of Major Vessels (ca) - 12.19%
3. Maximum Heart Rate (thalach) - 11.03%
4. ST Depression (oldpeak) - 10.91%
5. Age - 9.69%

### 5. Cross-Validation Results (5-Fold)

| Model | Mean CV Score | Std Dev | Consistency |
|-------|--------------|---------|------------|
| Decision Tree | 100.00% | 0.00% | Perfect |
| Random Forest | 99.41% | 0.72% | Excellent |

## Methodology

### Data Preparation
1. Loaded and explored the heart disease dataset
2. Split data into 80% training and 20% testing sets (stratified)
3. Maintained class distribution in both sets

### Model Development

#### Decision Tree
- Implemented using scikit-learn's DecisionTreeClassifier
- Trained basic model with default parameters
- Analyzed overfitting by varying max_depth from 1 to 15
- Evaluated performance on test set

#### Random Forest
- Implemented using scikit-learn's RandomForestClassifier
- Tested with different numbers of trees (10 to 500)
- Used 100 trees for detailed analysis
- Achieved 100% test accuracy

### Evaluation Metrics
1. **Accuracy:** Percentage of correct predictions
2. **Precision & Recall:** Per-class performance metrics
3. **Confusion Matrix:** True/False positives and negatives
4. **Cross-Validation:** 5-fold CV for robustness assessment

## Key Findings

### 1. Decision Tree Insights
- **Strength:** Highly interpretable, shows clear decision boundaries
- **Weakness:** Prone to overfitting (100% training accuracy at depth 9)
- **Optimal Configuration:** max_depth=9 balances accuracy and simplicity

### 2. Random Forest Advantages
- **Perfect Accuracy:** 100% on test set
- **Better Generalization:** Ensemble approach reduces variance
- **Stability:** Consistent performance across cross-validation folds
- **Feature Importance:** More balanced importance distribution

### 3. Overfitting Prevention
- **Problem:** Single DT overfits due to high model complexity
- **Solution:** Random Forest uses multiple trees and averaging
- **Result:** Reduced overfitting and better test performance

### 4. Feature Importance
- **Top Predictor:** Chest pain type (most important across both models)
- **Secondary Factors:** Number of major vessels, heart rate, ST depression
- **Irrelevant Features:** Fasting blood sugar (fbs) shows minimal importance
- **Implications:** Focus clinical attention on key risk factors

## Questions Answered

### 1. How does a decision tree work?
A decision tree works by recursively splitting data based on feature values to minimize impurity. It creates a tree structure where:
- **Internal nodes:** Represent feature comparisons
- **Branches:** Represent decision outcomes
- **Leaf nodes:** Represent final class predictions
The algorithm uses information gain or Gini impurity to select best splits.

### 2. What is entropy and information gain?
- **Entropy:** Measures impurity/disorder in a dataset (0 = pure, 1 = maximum disorder)
- **Information Gain:** Reduction in entropy after a split
- **Formula:** IG(S, A) = Entropy(S) - Weighted_avg(Entropy(subsets))
- **Purpose:** Selects features that provide maximum information gain

### 3. How is random forest better than a single tree?
- **Ensemble Method:** Combines multiple decision trees
- **Reduced Overfitting:** Averaging predictions reduces variance
- **Improved Accuracy:** Multiple trees capture different patterns
- **Better Generalization:** Works well on unseen data
- **Robustness:** Less sensitive to individual outliers

### 4. What is overfitting and how do you prevent it?
- **Overfitting:** Model memorizes training data, performs poorly on new data
- **Causes:** High model complexity, insufficient training data
- **Prevention Methods:**
  - Limit tree depth (max_depth parameter)
  - Use ensemble methods (Random Forest, Gradient Boosting)
  - Cross-validation for honest evaluation
  - Regularization techniques
  - More training data

### 5. What is bagging?
- **Bagging:** Bootstrap Aggregating - ensemble technique
- **Process:** Create multiple subsets through bootstrap sampling, train models on each
- **Combination:** Average predictions (regression) or majority vote (classification)
- **Benefit:** Reduces variance without increasing bias
- **Example:** Random Forest uses bagging with decision trees

### 6. How do you visualize a decision tree?
Using scikit-learn's `plot_tree()` function:
```python
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

plt.figure(figsize=(20,10))
plot_tree(dt_classifier, 
          feature_names=X.columns,
          class_names=['No Disease', 'Disease'],
          filled=True,
          rounded=True)
plt.show()
```

### 7. How do you interpret feature importance?
- **Normalized Scores:** Sum to 1.0 (100%)
- **Higher Values:** Features that split data more effectively
- **Interpretation:** Contribution to model's decision-making
- **Use Cases:** Feature selection, domain validation, model debugging
- **Note:** Importance varies between different models

### 8. What are the pros/cons of random forests?

**Pros:**
- High accuracy and robust performance
- Handles both classification and regression
- Less prone to overfitting than single trees
- Provides feature importance scores
- Parallelizable (n_jobs parameter)

**Cons:**
- Less interpretable than single decision trees
- More computationally expensive
- Requires more memory
- May overfit on small datasets
- Hyperparameter tuning needed for optimal results

## Technologies Used
- **Python 3.8+**
- **scikit-learn:** Machine learning library
- **Pandas:** Data manipulation and analysis
- **NumPy:** Numerical computing
- **Matplotlib/Seaborn:** Data visualization

## Running the Analysis

### Prerequisites
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Execute Main Script
```bash
python heart_disease_analysis.py
```

### Expected Output
- Console output with detailed analysis
- CSV files with results and feature importances
- Performance metrics and insights

## Conclusions

1. **Model Performance:** Random Forest outperforms Decision Tree (100% vs 98.54%)
2. **Overfitting Prevention:** Ensemble methods effectively reduce overfitting
3. **Feature Engineering:** Chest pain type and heart rate metrics are key predictors
4. **Clinical Relevance:** Model identifies important cardiac risk factors
5. **Generalization:** Both models show strong cross-validation performance
6. **Interpretability:** Decision Tree offers transparency but Random Forest offers accuracy

## Future Enhancements
1. Implement feature scaling and normalization
2. Try other ensemble methods (Gradient Boosting, XGBoost)
3. Perform hyperparameter tuning using GridSearchCV
4. Apply class weights for imbalanced data
5. Create visualizations of individual decision trees
6. Implement ROC-AUC curves for binary classification
7. Perform feature engineering and selection
8. Conduct business impact analysis

## References
- Scikit-learn Documentation: https://scikit-learn.org/
- Decision Trees Theory: https://en.wikipedia.org/wiki/Decision_tree
- Ensemble Methods: https://en.wikipedia.org/wiki/Ensemble_learning
- Heart Disease Dataset: UCI Machine Learning Repository

## Author
Elevate AI & ML Internship - Task 5 Submission

## Date
November 2025
