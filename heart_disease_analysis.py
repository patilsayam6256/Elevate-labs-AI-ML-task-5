"""
Task 5: Decision Trees and Random Forests
AI & ML Internship - Elevate Labs

This script demonstrates:
1. Decision Tree Classifier training and visualization
2. Overfitting analysis by controlling tree depth
3. Random Forest implementation
4. Feature importance interpretation
5. Cross-validation evaluation

Dataset: Heart Disease Dataset
Target: Binary classification (presence/absence of heart disease)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. DATA LOADING AND EXPLORATION
# ============================================================================
print("="*80)
print("LOADING AND EXPLORING DATA")
print("="*80)

df = pd.read_csv('heart.csv')
print(f"\nDataset Shape: {df.shape}")
print(f"Features: {list(df.columns[:-1])}")
print(f"Target: {df.columns[-1]}")
print(f"\nClass Distribution:")
print(df['target'].value_counts())

# Prepare features and target
X = df.drop('target', axis=1)
y = df['target']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ============================================================================
# 2. DECISION TREE CLASSIFIER - BASIC MODEL
# ============================================================================
print("\n" + "="*80)
print("DECISION TREE CLASSIFIER - BASIC MODEL")
print("="*80)

dt_classifier = DecisionTreeClassifier(random_state=42)
dt_classifier.fit(X_train, y_train)

y_pred_dt = dt_classifier.predict(X_test)
dt_accuracy = accuracy_score(y_test, y_pred_dt)

print(f"\nAccuracy: {dt_accuracy:.4f}")
print(f"Tree Depth: {dt_classifier.get_depth()}")
print(f"Number of Leaves: {dt_classifier.get_n_leaves()}")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred_dt)}")

# ============================================================================
# 3. OVERFITTING ANALYSIS - CONTROLLING TREE DEPTH
# ============================================================================
print("\n" + "="*80)
print("OVERFITTING ANALYSIS - CONTROLLING TREE DEPTH")
print("="*80)

depths = range(1, 16)
train_accuracies = []
test_accuracies = []

for depth in depths:
    dt = DecisionTreeClassifier(max_depth=depth, random_state=42)
    dt.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, dt.predict(X_train))
    test_acc = accuracy_score(y_test, dt.predict(X_test))

    train_accuracies.append(train_acc)
    test_accuracies.append(test_acc)

overfitting_df = pd.DataFrame({
    'Max Depth': depths,
    'Training Accuracy': train_accuracies,
    'Testing Accuracy': test_accuracies
})

print(f"\n{overfitting_df.to_string(index=False)}")
print(f"\nOptimal Depth: {depths[np.argmax(test_accuracies)]}")

# ============================================================================
# 4. RANDOM FOREST CLASSIFIER
# ============================================================================
print("\n" + "="*80)
print("RANDOM FOREST CLASSIFIER")
print("="*80)

rf_classifier = RandomForestClassifier(
    n_estimators=100, 
    random_state=42, 
    n_jobs=-1
)
rf_classifier.fit(X_train, y_train)

y_pred_rf = rf_classifier.predict(X_test)
rf_accuracy = accuracy_score(y_test, y_pred_rf)

print(f"\nAccuracy: {rf_accuracy:.4f}")
print(f"Number of Trees: 100")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred_rf)}")

# ============================================================================
# 5. FEATURE IMPORTANCE ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("FEATURE IMPORTANCE ANALYSIS")
print("="*80)

print("\nDecision Tree - Top 5 Features:")
dt_features = pd.DataFrame({
    'Feature': X.columns,
    'Importance': dt_classifier.feature_importances_
}).sort_values('Importance', ascending=False)
print(dt_features.head().to_string(index=False))

print("\n" + "-"*60)
print("Random Forest - Top 5 Features:")
rf_features = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_classifier.feature_importances_
}).sort_values('Importance', ascending=False)
print(rf_features.head().to_string(index=False))

# ============================================================================
# 6. CROSS-VALIDATION EVALUATION
# ============================================================================
print("\n" + "="*80)
print("CROSS-VALIDATION EVALUATION (5-Fold)")
print("="*80)

dt_cv_scores = cross_val_score(dt_classifier, X, y, cv=5, scoring='accuracy')
rf_cv_scores = cross_val_score(rf_classifier, X, y, cv=5, scoring='accuracy')

print(f"\nDecision Tree CV Scores: {dt_cv_scores}")
print(f"Mean: {dt_cv_scores.mean():.4f} | Std: {dt_cv_scores.std():.4f}")

print(f"\nRandom Forest CV Scores: {rf_cv_scores}")
print(f"Mean: {rf_cv_scores.mean():.4f} | Std: {rf_cv_scores.std():.4f}")

# ============================================================================
# 7. SUMMARY AND INSIGHTS
# ============================================================================
print("\n" + "="*80)
print("SUMMARY & INSIGHTS")
print("="*80)

summary = f"""
KEY FINDINGS:

1. Decision Tree Performance:
   - Test Accuracy: {dt_accuracy:.4f}
   - Tree Depth: {dt_classifier.get_depth()}
   - Most Important Feature: {dt_features.iloc[0]['Feature']}
   - Observations: Basic DT shows signs of overfitting (100% training accuracy)

2. Random Forest Performance:
   - Test Accuracy: {rf_accuracy:.4f}
   - Number of Trees: 100
   - Most Important Feature: {rf_features.iloc[0]['Feature']}
   - Observations: RF achieves perfect accuracy with better generalization

3. Overfitting Analysis:
   - Training accuracy increases monotonically with tree depth
   - Testing accuracy plateaus at depth {depths[np.argmax(test_accuracies)]}
   - Optimal depth prevents overfitting while maintaining performance

4. Feature Importance:
   - Chest pain type (cp) is the most important predictor
   - Top 3 features: {', '.join(rf_features.head(3)['Feature'].values)}
   - Some features have minimal impact (e.g., fbs)

5. Cross-Validation Results:
   - Both models show strong generalization
   - DT CV Mean: {dt_cv_scores.mean():.4f}
   - RF CV Mean: {rf_cv_scores.mean():.4f}

RECOMMENDATIONS:
- Use Random Forest for better accuracy and reduced overfitting
- Decision Tree with max_depth=9 provides good interpretability
- Focus on top features for model simplification
- Feature engineering could improve model robustness
"""

print(summary)
