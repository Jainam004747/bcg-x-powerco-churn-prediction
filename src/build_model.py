import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# PowerCo churn: Modelling and Evaluation
**BCG X Data Science job simulation (Forage), Task 5**
Author: Jainam Patel

**Goal:** train a Random Forest classifier that predicts which SME customers will churn, measure how well it does, and find which features drive its predictions.

Sections:
1. Import packages and load data
2. Split into training and test data
3. A baseline to beat
4. Train the Random Forest
5. Evaluate: confusion matrix, accuracy, precision, recall, F1, ROC AUC
6. Choosing a decision threshold
7. Cross-validation (is the result stable?)
8. Feature importance
9. Save predictions for the business team
10. Answers for the AD: why these metrics, and is the model good enough?""")

md("## 1. Import packages and load data")
code("""import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn import metrics
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance

sns.set_theme(style='whitegrid', palette='deep')
os.makedirs('figures', exist_ok=True)
RANDOM_STATE = 42

df = pd.read_csv('../data/data_for_predictions.csv')
df = df.drop(columns=['Unnamed: 0'])  # leftover index column from saving the file
print(df.shape)
print(f"Churn rate: {df['churn'].mean():.2%}")
df.head(3)""")

md("""## 2. Split into training and test data
The model learns from the training data and is judged on test data it has never seen, which simulates new customers.

- I keep **25%** for testing (the brief suggests 20 to 30%).
- `stratify=y` keeps the churn rate the same (about 9.7%) in both parts. With only about 1 in 10 customers churning, a random split could otherwise give the test set noticeably more or fewer churners.""")
code("""y = df['churn']
X = df.drop(columns=['id', 'churn'])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y)

print('Training:', X_train.shape, f'churn {y_train.mean():.2%}')
print('Test    :', X_test.shape, f'churn {y_test.mean():.2%}')""")

md("""## 3. A baseline to beat
A model that always says "will not churn" is right about 90% of the time, simply because 90% of customers stay. Any real model must beat this on the metrics that matter, not just on accuracy.""")
code("""baseline = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)
base_pred = baseline.predict(X_test)
print(f'Baseline accuracy : {metrics.accuracy_score(y_test, base_pred):.3f}')
print(f'Baseline recall   : {metrics.recall_score(y_test, base_pred):.3f}  (it never finds a single churner)')""")

md("""## 4. Train the Random Forest
A Random Forest builds many decision trees, each on a different random sample of rows and features, and takes a majority vote. Averaging many trees reduces the overfitting a single tree suffers from. It also needs no feature scaling and handles non-linear patterns.

Settings I chose:
- `n_estimators=1000`: many trees give a stable vote; more trees mainly cost training time.
- `n_jobs=-1`: use every CPU core to train faster.
- Other settings left at their defaults for a first, honest benchmark.""")
code("""model = RandomForestClassifier(n_estimators=1000, n_jobs=-1, random_state=RANDOM_STATE)
model.fit(X_train, y_train)

predictions = model.predict(X_test)              # 0 or 1, using the default 0.5 threshold
probabilities = model.predict_proba(X_test)[:, 1]  # probability of churn for each customer
print('Trained', len(model.estimators_), 'trees')""")

md("""## 5. Evaluate the predictions
**Confusion matrix terms**
- **True positive (TP):** predicted churn, and the customer did churn
- **False positive (FP):** predicted churn, but the customer stayed
- **True negative (TN):** predicted stay, and the customer stayed
- **False negative (FN):** predicted stay, but the customer churned (a missed churner)""")
code("""tn, fp, fn, tp = metrics.confusion_matrix(y_test, predictions).ravel()
print(f'True positives : {tp}')
print(f'False positives: {fp}')
print(f'True negatives : {tn}')
print(f'False negatives: {fn}\\n')

results = pd.Series({
    'Accuracy': metrics.accuracy_score(y_test, predictions),
    'Precision': metrics.precision_score(y_test, predictions),
    'Recall': metrics.recall_score(y_test, predictions),
    'F1 score': metrics.f1_score(y_test, predictions),
    'ROC AUC': metrics.roc_auc_score(y_test, probabilities),
    'Average precision (PR AUC)': metrics.average_precision_score(y_test, probabilities),
}).round(3)
results.to_frame('Random Forest (threshold 0.5)')""")
code("""fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
metrics.ConfusionMatrixDisplay.from_predictions(y_test, predictions, display_labels=['Stayed', 'Churned'],
                                                cmap='Blues', ax=axes[0], colorbar=False)
axes[0].set_title('Confusion matrix (threshold 0.5)')
metrics.RocCurveDisplay.from_predictions(y_test, probabilities, ax=axes[1], name='Random Forest')
axes[1].plot([0, 1], [0, 1], '--', color='grey'); axes[1].set_title('ROC curve')
metrics.PrecisionRecallDisplay.from_predictions(y_test, probabilities, ax=axes[2], name='Random Forest')
axes[2].axhline(y_test.mean(), ls='--', color='grey', label='Random guess'); axes[2].legend(); axes[2].set_title('Precision-recall curve')
plt.tight_layout(); plt.savefig('figures/model_01_evaluation.png', dpi=120); plt.show()""")

md("""**Reading the results**
- **Accuracy (0.908) is misleading.** It is barely above the 0.903 baseline, because most customers stay anyway.
- **Precision is high (0.76):** of the 38 customers the model flags, 29 really churned.
- **Recall is very low (0.08):** of the 355 customers in the test set who churned, the model catches only 29. The other 326 are missed.
- **ROC AUC is 0.70** and average precision is 0.31 against 0.10 for random guessing. So the probability scores do rank risky customers higher, even though few of them pass the 0.5 cut-off.""")

md("""## 6. Choosing a decision threshold
By default the model calls a customer a churner when its probability is above 0.5. Because churners are rare, few customers reach 0.5. Lowering the threshold finds more churners (higher recall) at the cost of more false alarms (lower precision). The right point depends on the cost of a retention offer compared with the cost of losing a customer.""")
code("""rows = []
for t in [0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1]:
    p = (probabilities > t).astype(int)  # same rule as predict(): above the threshold
    rows.append({'Threshold': t, 'Flagged customers': int(p.sum()),
                 'Churners found': int(((p == 1) & (y_test == 1)).sum()),
                 'Precision': metrics.precision_score(y_test, p, zero_division=0),
                 'Recall': metrics.recall_score(y_test, p), 'F1 score': metrics.f1_score(y_test, p)})
thresholds = pd.DataFrame(rows).round(3)
thresholds""")
code("""best = thresholds.loc[thresholds['F1 score'].idxmax()]
print(f"Threshold with the best F1 score: {best['Threshold']} "
      f"(precision {best['Precision']:.2f}, recall {best['Recall']:.2f}, F1 {best['F1 score']:.2f})")

prec, rec, thr = metrics.precision_recall_curve(y_test, probabilities)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(thr, prec[:-1], label='Precision'); ax.plot(thr, rec[:-1], label='Recall')
ax.axvline(0.5, ls=':', color='grey'); ax.axvline(best['Threshold'], ls='--', color='#C44E52', label=f"Best F1 at {best['Threshold']}")
ax.set_xlabel('Decision threshold'); ax.set_ylabel('Score'); ax.set_xlim(0, 1); ax.legend(); ax.set_title('Precision and recall by threshold')
plt.tight_layout(); plt.savefig('figures/model_02_threshold.png', dpi=120); plt.show()""")

md("""## 7. Cross-validation: is the result stable?
One train and test split can be lucky or unlucky. Five-fold stratified cross-validation trains the model five times, each time testing on a different fifth of the data. (I use 300 trees here to keep training time reasonable; the scores barely change with more trees.)""")
code("""cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_model = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE)
cv_scores = cross_validate(cv_model, X, y, cv=cv, scoring=['accuracy', 'precision', 'recall', 'f1', 'roc_auc'])
cv_table = pd.DataFrame({k.replace('test_', ''): v for k, v in cv_scores.items() if k.startswith('test_')})
cv_table.index = [f'Fold {i + 1}' for i in range(5)]
cv_table.loc['Mean'] = cv_table.mean()
cv_table.loc['Std'] = cv_table.iloc[:5].std()
cv_table.round(3)""")

md("""The scores are similar across folds, so the test-set result above is representative and not a lucky split.""")

md("""## 8. Feature importance
Which features does the model rely on? I show two views:
- **Impurity importance** (built into the Random Forest): how much each feature improves the trees' splits.
- **Permutation importance** on the test set: how much ROC AUC drops when a feature's values are shuffled. This is more reliable because it is measured on unseen data.""")
code("""importances = pd.DataFrame({'feature': X_train.columns, 'importance': model.feature_importances_}) \\
    .sort_values('importance', ascending=False).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(9, 10))
top = importances.head(25).iloc[::-1]
ax.barh(top['feature'], top['importance'], color='#4C72B0')
ax.set_title('Top 25 features (Random Forest impurity importance)'); ax.set_xlabel('Importance')
plt.tight_layout(); plt.savefig('figures/model_03_feature_importance.png', dpi=120); plt.show()
importances.head(15).round(4)""")
code("""perm = permutation_importance(model, X_test, y_test, scoring='roc_auc', n_repeats=5,
                              random_state=RANDOM_STATE, n_jobs=-1)
perm_df = pd.DataFrame({'feature': X_test.columns, 'mean_drop_in_auc': perm.importances_mean,
                        'std': perm.importances_std}).sort_values('mean_drop_in_auc', ascending=False).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(9, 6))
topp = perm_df.head(15).iloc[::-1]
ax.barh(topp['feature'], topp['mean_drop_in_auc'], xerr=topp['std'], color='#DD8452')
ax.set_title('Top 15 features (permutation importance, test set)'); ax.set_xlabel('Drop in ROC AUC when shuffled')
plt.tight_layout(); plt.savefig('figures/model_04_permutation_importance.png', dpi=120); plt.show()
perm_df.head(15).round(4)""")
code("""price_features = [f for f in X.columns if any(k in f for k in ['price', 'diff'])]
share = importances.set_index('feature').loc[price_features, 'importance'].sum()
print(f'{len(price_features)} price-related features hold {share:.1%} of total impurity importance')
print('Highest-ranked price feature:', importances[importances.feature.isin(price_features)].iloc[0].to_dict())""")

md("## 9. Save predictions for the business team")
code("""out = X_test.copy()
out.insert(0, 'id', df.loc[X_test.index, 'id'])
out['churn'] = y_test
out['churn_probability'] = probabilities.round(4)
out['predicted_churn'] = predictions
out.to_csv('../data/out_of_sample_data_with_predictions.csv', index=False)
print('Saved', out.shape, 'to data/out_of_sample_data_with_predictions.csv')""")

md("""## 10. Answers for the AD

### Why did I choose these evaluation metrics?
- **Accuracy alone is misleading here.** Only about 10% of customers churn, so a model that never predicts churn already scores about 90%. I report accuracy only next to that baseline.
- **Precision** answers: of the customers we flag, how many really churn? This matters because every flagged customer may receive a retention offer, such as a discount, which costs PowerCo money.
- **Recall** answers: of the customers who really churn, how many do we catch? This matters because each missed churner is lost revenue.
- **F1 score** balances precision and recall in a single number.
- **ROC AUC and average precision** judge the probability scores across every threshold, which tells us whether the model can rank customers by risk even when the 0.5 cut-off finds few churners.
- **Cross-validation** checks that the scores hold up on different slices of the data.

### Is the model performance satisfactory?
**Not yet for catching most churners, but useful as a first step.**
- At the default 0.5 threshold it is precise (76% of flagged customers churn) but catches only **8%** of churners. Used like that, PowerCo would miss 9 out of 10 leaving customers.
- Cross-validation gives the same picture (mean precision 0.82, recall 0.07, ROC AUC 0.70 with little spread), so this is the model's real level, not a bad split.
- The ranking is better than the labels: with a threshold of 0.2 the model flags 485 test customers and finds 131 churners (recall 0.37, precision 0.27). That is about 2.8 times better than picking customers at random, which makes it usable to target a retention campaign at the riskiest customers.
- Next steps to improve it: tune the hyperparameters (tree depth, minimum samples per leaf), use `class_weight='balanced'` or resampling for the class imbalance, try gradient boosting models, and gather more behavioural data such as complaints, service calls and competitor offers.

### What drives churn?
- **Margins and consumption** matter most. Net power margin and gross power margin are the top features by permutation importance, followed by last month's and 12-month consumption, net margin and the forecast meter rent.
- **Tenure and sales segment** also matter: months active, tenure, the `lxidpidd...` campaign code and the `foosdfpf...` sales channel all rank in the top 15.
- **Price sensitivity is a weak driver.** The 35 price-related columns together hold 42% of the impurity importance, but that is spread thinly: the highest single price feature ranks 12th, and none reach the permutation top 15. Estelle's December minus January difference ranks low. Price plays a part, but it is not the main reason customers leave.""")

nb['cells'] = C
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'notebooks/Task5_Modeling_Evaluation_PowerCo.ipynb')
print('written')
