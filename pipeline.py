# ════════════════════════════════════════════════════════════
# 07_ml_pipeline.py
# Teaching Quality - Full ML Pipeline
# Dataset: Teaching_Quality_Evaluation_CEMP.csv
# ════════════════════════════════════════════════════════════

# ────────────────────────────────────────
# Libraries Import
# ────────────────────────────────────────
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, ConfusionMatrixDisplay)
from xgboost import XGBClassifier

print("=" * 60)
print("       07 - FULL ML PIPELINE")
print("       Teaching Quality Classification")
print("=" * 60)


# ════════════════════════════════════════════════════════════
# STEP 1: Data Load
# ════════════════════════════════════════════════════════════
print("\n📂 Loading Data...")

df = pd.read_csv('Teaching_Quality_Evaluation_CEMP.csv')
print(f"✅ Data Loaded  : {df.shape[0]} rows × {df.shape[1]} columns")


# ════════════════════════════════════════════════════════════
# STEP 2: Feature Engineering
# ════════════════════════════════════════════════════════════
print("\n⚙️  Feature Engineering...")

# Performance Score
df['Performance_Score'] = (
    (df['Teacher_Evaluation_Score'] / 10 * 100 * 0.40) +
    (df['Attendance_Rate'] * 0.30) +
    (df['Interactive_Sessions_Percent'] * 0.20) +
    (df['Tech_Integration_Score'] / 10 * 100 * 0.10)
).round(2)

# Stress Score
df['Stress_Score'] = (
    ((10 - df['Teacher_Evaluation_Score']) / 10 * 100 * 0.40) +
    ((100 - df['Student_Avg_Score']) / 100 * 100 * 0.25) +
    ((100 - df['Attendance_Rate']) / 100 * 100 * 0.15) +
    ((5 - df['Student_Feedback_Rating']) / 5 * 100 * 0.10) +
    (df['Research_Publications'] / df['Research_Publications'].max() * 100 * 0.10)
).round(2)

# Enjoyability Index
df['Enjoyability_Index'] = (
    (df['Interactive_Sessions_Percent'] * 0.40) +
    (df['Student_Feedback_Rating'] / 5 * 100 * 0.35) +
    (df['Course_Completion_Rate'] * 0.25)
).round(2)

print("✅ Performance Score  → Created")
print("✅ Stress Score       → Created")
print("✅ Enjoyability Index → Created")


# ════════════════════════════════════════════════════════════
# STEP 3: Feature Selection & Target
# ════════════════════════════════════════════════════════════
print("\n🎯 Preparing Features & Target...")

features = [
    'Student_Avg_Score',
    'Teacher_Evaluation_Score',
    'Attendance_Rate',
    'Student_Feedback_Rating',
    'Course_Completion_Rate',
    'Interactive_Sessions_Percent',
    'Assignments_On_Time_Percent',
    'Teaching_Experience_Years',
    'Research_Publications',
    'Tech_Integration_Score',
    'Stress_Score',
    'Enjoyability_Index'
]

X = df[features]
y = df['Teaching_Quality']

print(f"✅ Features   : {len(features)}")
print(f"✅ Samples    : {len(X)}")
print(f"\n📊 Target Distribution:")
print(y.value_counts().to_string())


# ════════════════════════════════════════════════════════════
# STEP 4: Train-Test Split
# ════════════════════════════════════════════════════════════
print("\n✂️  Splitting Data (80/20)...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"✅ Train : {X_train.shape[0]} samples")
print(f"✅ Test  : {X_test.shape[0]} samples")


# ════════════════════════════════════════════════════════════
# STEP 5: Scaling + Label Encoding
# ════════════════════════════════════════════════════════════
print("\n⚖️  Scaling Features...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
print("✅ StandardScaler Applied")

# LabelEncoder — XGBoost-க்காக string → number
le = LabelEncoder()
y_train_encoded = le.fit_transform(y_train)  # Average=0, Excellent=1, Good=2
y_test_encoded  = le.transform(y_test)
print(f"✅ LabelEncoder Applied → {dict(zip(le.classes_, le.transform(le.classes_)))}")


# ════════════════════════════════════════════════════════════
# STEP 6: Models Define
# ════════════════════════════════════════════════════════════
models = {
    '🔵 Logistic Regression' : LogisticRegression(max_iter=1000, random_state=42),
    '🌳 Decision Tree'        : DecisionTreeClassifier(random_state=42),
    '🌲 Random Forest'        : RandomForestClassifier(n_estimators=100, random_state=42),
    '⚡ XGBoost'              : XGBClassifier(random_state=42, eval_metric='mlogloss'),
    '🚀 Gradient Boosting'    : GradientBoostingClassifier(random_state=42),
    '💪 AdaBoost'             : AdaBoostClassifier(random_state=42),
    '🎯 SVM'                  : SVC(random_state=42, probability=True),
    '👥 KNN'                  : KNeighborsClassifier(n_neighbors=5),
    '📊 Naive Bayes'          : GaussianNB(),
}

SCALED_MODELS = ['🔵 Logistic Regression', '🎯 SVM', '👥 KNN']


# ════════════════════════════════════════════════════════════
# STEP 7: Train & Compare All Models
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("           MODEL COMPARISON")
print("=" * 60)
print(f"{'Model':<30} {'Test Acc':>10} {'CV Score':>10}")
print("-" * 60)

results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    Xtr = X_train_scaled if name in SCALED_MODELS else X_train
    Xte = X_test_scaled  if name in SCALED_MODELS else X_test

    # XGBoost மட்டும் encoded labels use பண்ணும்
    if name == '⚡ XGBoost':
        model.fit(Xtr, y_train_encoded)
        y_pred_enc = model.predict(Xte)
        y_pred     = le.inverse_transform(y_pred_enc)
        cv_scores  = cross_val_score(model, Xtr, y_train_encoded,
                                     cv=cv, scoring='accuracy')
    else:
        model.fit(Xtr, y_train)
        y_pred    = model.predict(Xte)
        cv_scores = cross_val_score(model, Xtr, y_train,
                                    cv=cv, scoring='accuracy')

    acc     = accuracy_score(y_test, y_pred)
    cv_mean = cv_scores.mean()

    results[name] = {
        'model'    : model,
        'accuracy' : acc,
        'cv_score' : cv_mean,
        'y_pred'   : y_pred,
        'scaled'   : name in SCALED_MODELS
    }

    print(f"{name:<30} {acc*100:>9.2f}%  {cv_mean*100:>9.2f}%")


# ════════════════════════════════════════════════════════════
# STEP 8: Best Model Select
# ════════════════════════════════════════════════════════════
best_name = max(results, key=lambda k: results[k]['cv_score'])
best      = results[best_name]

print("\n" + "=" * 60)
print(f"  🏆 BEST MODEL : {best_name}")
print(f"  📈 Accuracy   : {best['accuracy']*100:.2f}%")
print(f"  📊 CV Score   : {best['cv_score']*100:.2f}%")
print("=" * 60)


# ════════════════════════════════════════════════════════════
# STEP 9: Classification Report
# ════════════════════════════════════════════════════════════
print(f"\n📋 Classification Report ({best_name}):\n")
print(classification_report(y_test, best['y_pred']))


# ════════════════════════════════════════════════════════════
# STEP 10: Visualizations
# ════════════════════════════════════════════════════════════
print("\n📊 Generating Visualizations...")

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle('ML Pipeline Results — Teaching Quality Classification',
             fontsize=15, fontweight='bold', y=1.02)

# ── Plot 1: Confusion Matrix ──
cm   = confusion_matrix(y_test, best['y_pred'],
                        labels=['Excellent', 'Good', 'Average'])
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=['Excellent', 'Good', 'Average'])
disp.plot(ax=axes[0], cmap='Blues', colorbar=False)
axes[0].set_title(f'Confusion Matrix\n{best_name}', fontweight='bold')

# ── Plot 2: Model Accuracy Comparison ──
model_names    = [n.split(' ', 1)[1] for n in results.keys()]
accuracies     = [v['accuracy'] * 100 for v in results.values()]
cv_scores_list = [v['cv_score'] * 100 for v in results.values()]
bar_colors     = ['gold' if n == best_name.split(' ', 1)[1]
                  else 'steelblue' for n in model_names]

x     = np.arange(len(model_names))
width = 0.35
axes[1].bar(x - width/2, accuracies, width, label='Test Acc',
            color=bar_colors, edgecolor='white', alpha=0.9)
axes[1].bar(x + width/2, cv_scores_list, width, label='CV Score',
            color='lightcoral', edgecolor='white', alpha=0.7)
axes[1].set_xticks(x)
axes[1].set_xticklabels(model_names, rotation=45, ha='right', fontsize=8)
axes[1].set_ylabel('Accuracy (%)')
axes[1].set_title('Model Comparison', fontweight='bold')
axes[1].set_ylim(0, 115)
axes[1].legend()
for i, a in enumerate(accuracies):
    axes[1].text(i - width/2, a + 0.5, f'{a:.1f}',
                 ha='center', fontsize=7, fontweight='bold')

# ── Plot 3: Feature Importance ──
tree_models = ['🌲 Random Forest', '⚡ XGBoost', '🚀 Gradient Boosting']
fi_name     = best_name if best_name in tree_models else '🌲 Random Forest'
fi_model    = results[fi_name]['model']

importance_df = pd.DataFrame({
    'Feature'   : features,
    'Importance': fi_model.feature_importances_
}).sort_values('Importance', ascending=True)

fi_colors = ['#00f5a0' if v > 0.10 else
             '#0ea5e9' if v > 0.05 else
             '#6b7280' for v in importance_df['Importance']]

axes[2].barh(importance_df['Feature'], importance_df['Importance'],
             color=fi_colors, edgecolor='white')
axes[2].axvline(x=0.10, color='gold',      linestyle='--',
                alpha=0.7, label='High (>0.10)')
axes[2].axvline(x=0.05, color='steelblue', linestyle='--',
                alpha=0.7, label='Medium (>0.05)')
axes[2].set_xlabel('Importance Score')
axes[2].set_title(f'Feature Importance\n({fi_name.split(" ", 1)[1]})',
                  fontweight='bold')
axes[2].legend(fontsize=8)

plt.tight_layout()
os.makedirs('models', exist_ok=True)
plt.savefig('models/ml_results.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Plot saved → models/ml_results.png")


# ════════════════════════════════════════════════════════════
# STEP 11: Feature Importance Summary
# ════════════════════════════════════════════════════════════
print("\n🎯 Feature Importance Summary:")
print("-" * 45)
imp_sorted = importance_df.sort_values('Importance', ascending=False)
for _, row in imp_sorted.iterrows():
    bar   = '█' * int(row['Importance'] * 100)
    emoji = '🟢' if row['Importance'] > 0.10 else '🟡' if row['Importance'] > 0.05 else '⚪'
    print(f"  {emoji} {row['Feature']:<30} {row['Importance']:.4f}  {bar}")


# ════════════════════════════════════════════════════════════
# STEP 12: Save Model, Scaler & Encoder
# ════════════════════════════════════════════════════════════
print("\n💾 Saving Model, Scaler & Encoder...")

joblib.dump(best['model'], 'models/best_model.pkl')
joblib.dump(scaler,        'models/scaler.pkl')
joblib.dump(le,            'models/label_encoder.pkl')

print("✅ Best Model saved    → models/best_model.pkl")
print("✅ Scaler saved        → models/scaler.pkl")
print("✅ LabelEncoder saved  → models/label_encoder.pkl")

print("\n" + "=" * 60)
print("   ✅ ML PIPELINE COMPLETE!")
print(f"   🏆 Best Model  : {best_name}")
print(f"   📈 Accuracy    : {best['accuracy']*100:.2f}%")
print(f"   📊 CV Score    : {best['cv_score']*100:.2f}%")
print("=" * 60)