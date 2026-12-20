import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# PowerCo churn: Feature Engineering
**BCG X Data Science job simulation (Forage), Task 4**
Author: Jainam Patel

Feature engineering means adding, removing, combining or changing columns so a model can learn the churn signal more easily.

I follow the four-step framework from the brief:
1. **Remove** columns that add nothing (one value, irrelevant, or near duplicates)
2. **Expand** existing columns (dates into tenure and months)
3. **Combine** columns into more useful ones (price differences, ratios)
4. **Merge** the client and price datasets on `id`

Sections:
1. Import packages and load data
2. Estelle's feature: December minus January off-peak price
3. My price sensitivity features
4. Date and tenure features
5. Encoding categorical columns
6. Transforming skewed columns
7. Removing redundant columns
8. Checking the new features against churn and saving the dataset""")

md("## 1. Import packages and load data")
code("""import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', 100)
sns.set_theme(style='whitegrid', palette='deep')
os.makedirs('figures', exist_ok=True)

df = pd.read_csv('../data/clean_data_after_eda.csv')
for col in ['date_activ', 'date_end', 'date_modif_prod', 'date_renewal']:
    df[col] = pd.to_datetime(df[col], format='%Y-%m-%d')

price_df = pd.read_csv('../data/price_data.csv')
price_df['price_date'] = pd.to_datetime(price_df['price_date'], format='%Y-%m-%d')

print('Clean client data:', df.shape)
print('Price data       :', price_df.shape)
df.head(3)""")

md("""Estelle's cleaned file already holds 18 `var_year_*` and `var_6m_*` columns: the variance of each price over the year and over the last six months. Variance tells us how much a customer's price moved, but not in which direction or by how much from start to end, so the features below add that.""")

md("""## 2. Estelle's feature: December minus January off-peak price
Her idea: a customer whose off-peak price rose between January and December may be more likely to leave. This is the code from her starter notebook.""")
code("""# Group off-peak prices by company and month
monthly_price_by_id = price_df.groupby(['id', 'price_date']).agg(
    {'price_off_peak_var': 'mean', 'price_off_peak_fix': 'mean'}).reset_index()

# Get January and December prices
jan_prices = monthly_price_by_id.groupby('id').first().reset_index()
dec_prices = monthly_price_by_id.groupby('id').last().reset_index()

# Calculate the difference
diff = pd.merge(dec_prices.rename(columns={'price_off_peak_var': 'dec_1', 'price_off_peak_fix': 'dec_2'}),
                jan_prices.drop(columns='price_date'), on='id')
diff['offpeak_diff_dec_january_energy'] = diff['dec_1'] - diff['price_off_peak_var']
diff['offpeak_diff_dec_january_power'] = diff['dec_2'] - diff['price_off_peak_fix']
diff = diff[['id', 'offpeak_diff_dec_january_energy', 'offpeak_diff_dec_january_power']]

df = df.merge(diff, on='id', how='left')
diff.head()""")

md("""## 3. My price sensitivity features
Ideas I tested:
- **Average gap between periods** (off-peak minus peak, peak minus mid-peak, off-peak minus mid-peak), for energy and power. A big gap means the customer pays very differently by time of day.
- **Largest monthly gap between periods** during the year, which catches a sudden jump the average can hide.
- **Number of price periods** on the tariff (1, 2 or 3), since three-period customers churned more in the EDA.
- **Percentage change** from January to December, so small and large prices compare fairly.""")
code("""# Average price per period for each customer over the year
mean_prices = price_df.groupby('id').agg(
    mean_off_peak_var=('price_off_peak_var', 'mean'), mean_peak_var=('price_peak_var', 'mean'),
    mean_mid_peak_var=('price_mid_peak_var', 'mean'), mean_off_peak_fix=('price_off_peak_fix', 'mean'),
    mean_peak_fix=('price_peak_fix', 'mean'), mean_mid_peak_fix=('price_mid_peak_fix', 'mean')).reset_index()

# Average gap between periods
mean_prices['off_peak_peak_var_mean_diff'] = mean_prices['mean_off_peak_var'] - mean_prices['mean_peak_var']
mean_prices['peak_mid_peak_var_mean_diff'] = mean_prices['mean_peak_var'] - mean_prices['mean_mid_peak_var']
mean_prices['off_peak_mid_peak_var_mean_diff'] = mean_prices['mean_off_peak_var'] - mean_prices['mean_mid_peak_var']
mean_prices['off_peak_peak_fix_mean_diff'] = mean_prices['mean_off_peak_fix'] - mean_prices['mean_peak_fix']
mean_prices['peak_mid_peak_fix_mean_diff'] = mean_prices['mean_peak_fix'] - mean_prices['mean_mid_peak_fix']
mean_prices['off_peak_mid_peak_fix_mean_diff'] = mean_prices['mean_off_peak_fix'] - mean_prices['mean_mid_peak_fix']
mean_prices.head(3)""")
code("""# Largest monthly gap between periods during the year
monthly = price_df.copy()
monthly['off_peak_peak_var_diff'] = monthly['price_off_peak_var'] - monthly['price_peak_var']
monthly['peak_mid_peak_var_diff'] = monthly['price_peak_var'] - monthly['price_mid_peak_var']
monthly['off_peak_mid_peak_var_diff'] = monthly['price_off_peak_var'] - monthly['price_mid_peak_var']
monthly['off_peak_peak_fix_diff'] = monthly['price_off_peak_fix'] - monthly['price_peak_fix']
monthly['peak_mid_peak_fix_diff'] = monthly['price_peak_fix'] - monthly['price_mid_peak_fix']
monthly['off_peak_mid_peak_fix_diff'] = monthly['price_off_peak_fix'] - monthly['price_mid_peak_fix']
gap_cols = [c for c in monthly.columns if c.endswith('_diff')]
max_gaps = monthly.groupby('id')[gap_cols].max().add_prefix('max_monthly_').reset_index()

# Number of price periods on the tariff
periods = price_df.groupby('id').agg(peak=('price_peak_var', 'max'), mid=('price_mid_peak_var', 'max')).reset_index()
periods['tariff_periods'] = 1 + (periods['peak'] > 0).astype(int) + (periods['mid'] > 0).astype(int)

# Percentage change from January to December (off-peak energy and power)
first = price_df.sort_values('price_date').groupby('id')[['price_off_peak_var', 'price_off_peak_fix']].first()
last = price_df.sort_values('price_date').groupby('id')[['price_off_peak_var', 'price_off_peak_fix']].last()
pct = ((last - first) / first.replace(0, np.nan) * 100).fillna(0)
pct.columns = ['offpeak_pct_change_energy', 'offpeak_pct_change_power']
pct = pct.reset_index()

keep_means = ['id'] + [c for c in mean_prices.columns if c.endswith('_mean_diff')]
for part in [mean_prices[keep_means], max_gaps, periods[['id', 'tariff_periods']], pct]:
    df = df.merge(part, on='id', how='left')
print(df.shape)
df[['offpeak_diff_dec_january_energy', 'off_peak_peak_var_mean_diff', 'max_monthly_off_peak_peak_fix_diff', 'tariff_periods', 'offpeak_pct_change_energy']].describe().T""")

md("""## 4. Date and tenure features
Raw dates are hard for a model to use. I turn them into durations measured from a reference date of **1 January 2016**, the start of the period in which churn was measured.""")
code("""reference_date = pd.Timestamp('2016-01-01')
months = lambda later, earlier: ((later - earlier).dt.days / 30.44).round().astype(int)

df['tenure'] = ((reference_date - df['date_activ']).dt.days / 365.25).astype(int)
df['months_activ'] = months(reference_date, df['date_activ'])           # how long they have been a customer
df['months_to_end'] = months(df['date_end'], reference_date)            # how long until the contract ends
df['months_modif_prod'] = months(reference_date, df['date_modif_prod'])  # how long since the product last changed
df['months_since_renewal'] = months(reference_date, df['date_renewal']) # how long since the last renewal
df['contract_length_years'] = ((df['date_end'] - df['date_activ']).dt.days / 365.25).round(1)
df['product_modified'] = (df['date_modif_prod'] != df['date_activ']).astype(int)

df[['tenure', 'months_activ', 'months_to_end', 'months_modif_prod', 'months_since_renewal', 'contract_length_years', 'product_modified']].describe().T""")
code("""fig, ax = plt.subplots(figsize=(9, 4))
tenure_churn = df.groupby('tenure')['churn'].agg(['mean', 'size'])
tenure_churn = tenure_churn[tenure_churn['size'] >= 50]
ax.bar(tenure_churn.index.astype(str), tenure_churn['mean'] * 100, color='#DD8452')
ax.set_xlabel('Tenure (years, at 1 Jan 2016)'); ax.set_ylabel('Churn rate %'); ax.set_title('Churn rate by tenure (groups with 50+ customers)')
plt.tight_layout(); plt.savefig('figures/fe_01_churn_by_tenure.png', dpi=120); plt.show()
tenure_churn.assign(mean=lambda d: (d['mean'] * 100).round(1))""")

md("""Churn falls steadily with tenure: **15.3%** for customers with 2 years, **12.3%** at 3 years, **9.8%** at 4 years and about **7%** from 5 years on. Newer customers are the most likely to leave.""")

md("## 5. Encoding categorical columns")
code("""# has_gas: t/f to 1/0
df['has_gas'] = df['has_gas'].replace({'t': 1, 'f': 0}).astype(int)

# One-hot encode sales channel and campaign code, keeping MISSING as its own group
df['channel_sales'] = df['channel_sales'].astype('category')
df['origin_up'] = df['origin_up'].astype('category')
print(df['channel_sales'].value_counts(), '\\n')
print(df['origin_up'].value_counts())""")
code("""df = pd.get_dummies(df, columns=['channel_sales'], prefix='channel', dtype=int)
df = pd.get_dummies(df, columns=['origin_up'], prefix='origin_up', dtype=int)

# Drop categories with almost no customers (fewer than 15), which a model cannot learn from
rare = [c for c in df.columns if (c.startswith('channel_') or c.startswith('origin_up_')) and df[c].sum() < 15]
print('Dropping rare categories:', rare)
df = df.drop(columns=rare)""")

md("""## 6. Transforming skewed columns
The EDA showed consumption and forecast columns are very right-skewed. A `log10(x + 1)` transform pulls in the long tail (the `+ 1` keeps zero values valid).""")
code("""skewed = ['cons_12m', 'cons_gas_12m', 'cons_last_month', 'forecast_cons_12m', 'forecast_cons_year',
          'forecast_meter_rent_12m', 'imp_cons']
print('Skew before:'); print(df[skewed].skew().round(2))
for col in skewed:
    df[col] = np.log10(df[col].clip(lower=0) + 1)
print('\\nSkew after:'); print(df[skewed].skew().round(2))""")
code("""fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, col in zip(axes, ['cons_12m', 'forecast_cons_12m', 'forecast_meter_rent_12m']):
    sns.histplot(df[col], bins=50, ax=ax, color='#4C72B0'); ax.set_title(f'log10(1 + {col})')
plt.tight_layout(); plt.savefig('figures/fe_02_log_transformed.png', dpi=120); plt.show()""")

md("""## 7. Removing redundant columns
- The raw date columns are now replaced by the duration features.
- `id` is a key, not a feature, so it is kept aside only to join results later.
- Columns that are almost perfectly correlated (above 0.95) carry the same information twice. I keep one of each pair.""")
code("""df = df.drop(columns=['date_activ', 'date_end', 'date_modif_prod', 'date_renewal'])

numeric = df.drop(columns=['id', 'churn']).select_dtypes('number')
corr = numeric.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
pairs = upper.stack().loc[lambda s: s > 0.95].sort_values(ascending=False)
pairs.round(3).to_frame('abs correlation')""")
code("""# Work through the pairs from the strongest down: drop the second column of a pair
# unless one of the two has already been dropped
to_drop = set()
for a, b in pairs.index:
    if a not in to_drop and b not in to_drop:
        to_drop.add(b)
to_drop = sorted(to_drop)
print(len(to_drop), 'columns dropped:', to_drop)
df = df.drop(columns=to_drop)
print('Final shape:', df.shape)""")
code("""fig, ax = plt.subplots(figsize=(14, 11))
sns.heatmap(df.drop(columns=['id']).select_dtypes('number').corr(), cmap='coolwarm', center=0, ax=ax,
            xticklabels=True, yticklabels=True, cbar_kws={'shrink': 0.6})
ax.tick_params(labelsize=7); ax.set_title('Correlation between the final features')
plt.tight_layout(); plt.savefig('figures/fe_03_correlation_heatmap.png', dpi=110); plt.show()""")

md("""## 8. Checking the new features against churn
A quick check of how each new feature relates to churn, before a model weighs them properly in Task 5.""")
code("""new_features = [c for c in df.columns if c.startswith(('offpeak_', 'off_peak_', 'peak_mid', 'max_monthly_', 'tariff_periods',
                                                        'tenure', 'months_', 'contract_length', 'product_modified'))]
summary = df.groupby('churn')[new_features].mean().T
summary.columns = ['Retained (mean)', 'Churned (mean)']
summary['Correlation with churn'] = df[new_features].corrwith(df['churn']).round(3)
summary.sort_values('Correlation with churn')""")
code("""corr_new = summary['Correlation with churn'].sort_values()
fig, ax = plt.subplots(figsize=(8, 7))
corr_new.plot(kind='barh', ax=ax, color=np.where(corr_new > 0, '#DD8452', '#4C72B0'))
ax.set_title('Correlation of the new features with churn')
plt.tight_layout(); plt.savefig('figures/fe_04_new_features_vs_churn.png', dpi=120); plt.show()""")
code("""fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, col in zip(axes, ['offpeak_diff_dec_january_energy', 'offpeak_diff_dec_january_power']):
    sns.boxplot(data=df, x='churn', y=col, ax=ax, fliersize=1)
    ax.set_xticks([0, 1], ['Retained', 'Churned']); ax.set_xlabel(''); ax.set_title(col, fontsize=10)
plt.suptitle("Estelle's feature: December minus January off-peak price")
plt.tight_layout(); plt.savefig('figures/fe_05_estelle_feature.png', dpi=120); plt.show()""")
code("""os.makedirs('../data', exist_ok=True)
df.to_csv('../data/my_engineered_features.csv', index=False)
print('Saved', df.shape, 'to data/my_engineered_features.csv')""")

md("""## Summary

**What I built**
- Estelle's December minus January off-peak price change, for energy and power.
- Average and largest monthly gaps between price periods, the number of tariff periods, and the percentage price change over the year.
- Tenure and timing features: years and months as a customer, months until the contract ends and renews, months since the product changed, and contract length.
- One-hot encoded sales channel and campaign code, with `has_gas` as 0/1.
- Log transforms for the skewed consumption and forecast columns.

**What I removed**
- Raw date columns, rare categories with fewer than 15 customers, and one column from every pair correlated above 0.95.

**First read on the features**
- Every new feature has a weak link to churn on its own (all correlations below 0.06 in absolute value), which matches the EDA: price is not the single driver.
- Estelle's December minus January feature is almost identical for churned and retained customers (correlation close to 0), so on its own it adds little.
- The strongest new signals are **months since the product last changed** (churned customers changed more recently), **whether the product was ever modified**, the **peak minus mid-peak power price gap** and the **number of tariff periods**.
- Tenure still matters: churn falls from 15.3% at 2 years to about 7% after 5 years.
- The model in Task 5 will show which features matter once they are combined.""")

nb['cells'] = C
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'notebooks/Task4_Feature_Engineering_PowerCo.ipynb')
print('written')
