# Forage BCG X Data Science: task answers

## Task 2: Understand the business and frame the problem

**Quiz:** What are the 4 core skills of a data scientist? **Statistics, mathematics, programming, communication.**

**Email to the Associate Director (summary)**

Data needed:
1. Customer data: one row per SME customer with dates joined, contract start, end and renewal dates, sales channel, products, consumption, forecasts, margins and discounts.
2. Churn data: whether each customer left within a set period, and when.
3. Price data: prices per customer over time, by period (off-peak, peak, mid-peak), split into energy and power charges.
4. Helpful extras: competitor prices, service contacts and complaints, green tariffs.

Approach:
1. Business understanding: define churn and price sensitivity.
2. EDA and cleaning: data types, missing values, duplicates, outliers; churn against price, consumption, tenure, channel and margins.
3. Feature engineering: December minus January price change, peak versus off-peak differences, tenure and contract timing.
4. Modelling: a binary classifier (Logistic Regression baseline and Random Forest), compared on precision, recall and accuracy.
5. Insights: feature importance to show how much price drives churn, and whether the discount is worth it.

## Task 3: EDA and data cleaning

**Quiz answers**
- Price sensitivity is the degree to which demand changes when the cost of a product or service changes.
- Inelastic example: a gas station saw sales decline by 5% after a 10% price increase (|-0.05 / 0.10| = 0.5, below 1).
- Not an EDA technique: deep learning.

**Findings:** no missing values or duplicates; churn 9.7%; consumption and margins heavily right-skewed with outliers; churn ranges from 5.6% to 12.1% by sales channel and 6.0% to 12.6% by campaign code; newer customers churn more; churned and retained customers pay almost the same off-peak price.

## Task 4: Feature engineering

**Quiz:** The technique that does not fall under feature engineering is **inspection**.

**Features built:** December minus January off-peak price (energy and power), average and maximum gaps between price periods, number of tariff periods, percentage price change, months active, months to contract end, months since the product changed, months since renewal, contract length, product modified flag, one-hot sales channel and campaign code, has_gas as 0/1, log transforms of skewed columns, and removal of columns correlated above 0.95.

## Task 5: Modelling and evaluation

**Quiz answers:** churn prediction is a **classification** problem; a Random Forest predicts by taking the **majority vote of its decision trees**.

**Results on 3,652 test customers:** accuracy 0.908 (baseline 0.903), precision 0.763, recall 0.082, F1 0.148, ROC AUC 0.704, average precision 0.305. 5-fold cross-validation: ROC AUC 0.695 +/- 0.015.

**Why these metrics:** accuracy is misleading when only 10% churn; precision shows how much discount spend reaches real churners; recall shows how many churners are caught; ROC AUC and average precision judge the ranking at every threshold.

**Is it satisfactory?** Not for catching most churners at the default threshold, but it ranks risk well enough to target a retention campaign. Next: tune hyperparameters, handle class imbalance, try gradient boosting, and add behavioural data.

**Drivers:** power margins, consumption, net margin, meter rent and tenure lead. Price features are spread thinly and rank low.

## Task 6: Insights and recommendations

Executive summary slide: [outputs/PowerCo_Churn_Executive_Summary.pdf](../outputs/PowerCo_Churn_Executive_Summary.pdf)

- Most important number: 9.7% of SME customers churn, taking about 10.5% of estimated electricity revenue with them.
- Business impact (best case): a 20% discount for the riskiest 4.4% of customers is worth about +46k a year; a blanket 20% discount would lose about 433k a year.
- Next steps: pilot a targeted offer with a control group; prioritise customers in years 2 to 4 and the high-churn channel and campaign; improve the model with service, complaint and competitor data.
