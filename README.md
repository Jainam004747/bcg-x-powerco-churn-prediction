# PowerCo SME Churn Prediction in Python (BCG X Data Science Job Simulation)

I completed the BCG X Data Science job simulation on Forage in December 2026. The client, PowerCo, is a gas and electricity utility that is losing small and medium business (SME) customers. Its Head of SME believed customers were leaving because of price and wanted to offer a 20% discount to customers at risk. I tested that idea with Python: exploratory analysis, feature engineering, a Random Forest churn model, and a one-slide executive summary for the steering committee.

[![Executive summary slide](outputs/PowerCo_Churn_Executive_Summary.png)](outputs/PowerCo_Churn_Executive_Summary.pdf)

## Key results

| | |
|---|---|
| Customers analysed | 14,606 SME customers, 193,002 monthly price records (2015) |
| Churn rate | 9.7% (1,419 customers), about 10.5% of estimated electricity revenue |
| Main drivers of churn | Power margins, consumption, meter rent and tenure. Price features rank low |
| Model | Random Forest, 1,000 trees, 61 features, tested on 3,652 unseen customers |
| Model performance | Precision 0.76, recall 0.08 at threshold 0.5, ROC AUC 0.70, stable across 5-fold cross-validation |
| Riskiest 4.4% of customers | 44% of them churn, 4.6 times the base rate |
| Business impact (best case) | Targeted 20% discount: about +46k a year. Blanket 20% discount: about -433k a year |

**Recommendation:** price is not the main reason SME customers leave. A targeted retention offer for the customers the model ranks as riskiest beats a blanket discount. Pilot it with a control group first.

## What I did

1. **Framed the problem (Task 2):** wrote an email to the Associate Director listing the data needed and a 5-step plan.
2. **EDA and data cleaning (Task 3):** checked data types, missing values and duplicates, converted dates, and plotted churn by segment, skewed distributions, outliers and price trends. [Notebook](notebooks/Task3_EDA_PowerCo_Churn.ipynb)
3. **Feature engineering (Task 4):** built the December minus January price change, average and maximum gaps between price periods, tariff periods, tenure and contract timing features. I also one-hot encoded categories, log-transformed skewed columns and removed columns correlated above 0.95. [Notebook](notebooks/Task4_Feature_Engineering_PowerCo.ipynb)
4. **Modelling and evaluation (Task 5):** trained a Random Forest and compared it with a majority-class baseline. I evaluated it with precision, recall, F1, ROC AUC and average precision, tuned the decision threshold, ran 5-fold cross-validation, and measured impurity and permutation feature importance. [Notebook](notebooks/Task5_Modeling_Evaluation_PowerCo.ipynb)
5. **Insights and recommendations (Task 6):** estimated what a targeted discount would be worth and summarised everything on one slide. [Notebook](notebooks/Task6_Business_Impact_PowerCo.ipynb), [slide](outputs/PowerCo_Churn_Executive_Summary.pdf)

## Charts

| | |
|---|---|
| ![Churn by tenure](figures/fe_01_churn_by_tenure.png) | ![Model evaluation](figures/model_01_evaluation.png) |
| ![Permutation importance](figures/model_04_permutation_importance.png) | ![Net benefit](figures/impact_01_net_benefit.png) |

## Repository layout

```
notebooks/     4 Jupyter notebooks with all outputs saved
html/          the same notebooks as web pages (no Python needed)
data/          client_data.csv, the other datasets zipped, model predictions, impact summary
figures/       every chart from the notebooks
outputs/       executive summary slide (PDF)
docs/          41-page study guide (PDF) and a write-up of the Forage answers
screenshots/   Forage submissions and key notebook cells
certificate/   Forage completion certificate
src/           the Python scripts that generate the notebooks and the slide
```

## Run it

```bash
pip install -r requirements.txt
cd data && unzip -o '*.zip' && cd ..
cd notebooks && jupyter notebook
```

Run the notebooks in order (Task 3, 4, 5, 6). Task 5 takes about 3 minutes because it trains 1,000 trees and runs cross-validation.

## Tools

Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn (RandomForestClassifier, StratifiedKFold, permutation importance), Jupyter, ReportLab.

## Certificate

[BCG X Data Science Job Simulation certificate (Forage, 20 December 2026)](certificate/BCG_X_Data_Science_Forage_Certificate.pdf)

The datasets come from the Forage simulation and are for learning use only. Customer ids and category codes are anonymised by Forage.

Author: Jainam Patel, MSc Computational Sciences, Laurentian University
