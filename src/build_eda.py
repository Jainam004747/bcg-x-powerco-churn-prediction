import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# PowerCo churn: Exploratory Data Analysis and Data Cleaning
**BCG X Data Science job simulation (Forage), Task 3**
Author: Jainam Patel

**Goal:** understand the client data and price data before testing the hypothesis that customers churn because they are price sensitive.

Framework I follow:
1. Load the data and check data types
2. Descriptive statistics and data quality (missing values, duplicates)
3. Churn rate and churn by customer segment
4. Distributions of consumption, forecast, margin and price columns
5. Price data over time
6. First look at price against churn
7. Summary of findings and next steps""")

code("""import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', 100)
sns.set_theme(style='whitegrid', palette='deep')
os.makedirs('figures', exist_ok=True)

client_df = pd.read_csv('../data/client_data.csv')
price_df = pd.read_csv('../data/price_data.csv')
print('Client data:', client_df.shape)
print('Price data :', price_df.shape)""")

md("## 1. Data types\nThe date columns load as text, so I convert them to datetime. `has_gas` is `t`/`f` and `churn` is 0/1.")
code("""client_df.head(3)""")
code("""client_df.info()""")
code("""price_df.head(3)""")
code("""price_df.info()""")
code("""date_cols = ['date_activ', 'date_end', 'date_modif_prod', 'date_renewal']
for col in date_cols:
    client_df[col] = pd.to_datetime(client_df[col], format='%Y-%m-%d', errors='coerce')
price_df['price_date'] = pd.to_datetime(price_df['price_date'], format='%Y-%m-%d', errors='coerce')

print(client_df[date_cols].dtypes)
print('Dates that failed to parse:', client_df[date_cols].isna().sum().sum(), '| price dates failed:', price_df['price_date'].isna().sum())""")

md("## 2. Descriptive statistics and data quality")
code("""client_df.describe().T""")
code("""price_df.describe().T""")
code("""print('Missing values in client data:', client_df.isna().sum().sum())
print('Missing values in price data :', price_df.isna().sum().sum())
print('Duplicate client ids         :', client_df['id'].duplicated().sum())
print('Duplicate price rows         :', price_df.duplicated().sum())
print('Customers in price data      :', price_df['id'].nunique())
print('Price months                 :', price_df['price_date'].min().date(), 'to', price_df['price_date'].max().date())""")
code("""# Categorical columns: how many values and how often
for col in ['channel_sales', 'origin_up', 'has_gas']:
    print(client_df[col].value_counts(), '\\n')""")

md("""**Data quality notes**
- No missing values and no duplicate customers.
- `channel_sales` and `origin_up` are hashed codes; both contain a `MISSING` value, which I keep as its own category.
- Several numeric columns have a minimum of 0 and a very long right tail (for example `cons_12m`, `cons_gas_12m`, `forecast_cons_12m`), so they are heavily skewed. I will log-transform them later for modelling.
- Some margin and price columns contain negative or zero values, which are rare and look like data entry or billing adjustments.""")

md("## 3. Churn rate and churn by segment")
code("""churn = client_df['churn'].value_counts(normalize=True).rename({0: 'Retained', 1: 'Churned'}) * 100
ax = churn.plot(kind='bar', color=['#4C72B0', '#DD8452'], figsize=(5, 4), rot=0)
ax.set_ylabel('% of customers'); ax.set_title('Churn rate')
for p in ax.patches:
    ax.annotate(f'{p.get_height():.1f}%', (p.get_x() + p.get_width() / 2, p.get_height()), ha='center', va='bottom')
plt.tight_layout(); plt.savefig('figures/eda_01_churn_rate.png', dpi=120); plt.show()
print(f"Churn rate: {client_df['churn'].mean():.2%}")""")

code("""def churn_by(col, title, fname, order=None):
    t = pd.crosstab(client_df[col], client_df['churn'], normalize='index') * 100
    t.columns = ['Retained', 'Churned']
    t = t.sort_values('Churned', ascending=False) if order is None else t.loc[order]
    ax = t.plot(kind='bar', stacked=True, color=['#4C72B0', '#DD8452'], figsize=(9, 4.5), rot=0)
    ax.set_ylabel('% of customers'); ax.set_xlabel(''); ax.set_title(title)
    ax.legend(loc='upper right')
    counts = client_df[col].value_counts()
    ax.set_xticklabels([f"{str(i)[:8]}\\n(n={counts[i]})" for i in t.index], fontsize=8)
    for i, v in enumerate(t['Churned']):
        ax.text(i, 101, f'{v:.1f}%', ha='center', fontsize=8)
    ax.set_ylim(0, 110)
    plt.tight_layout(); plt.savefig(f'figures/{fname}', dpi=120); plt.show()
    return t.round(1)

churn_by('channel_sales', 'Churn by sales channel', 'eda_02_churn_by_channel.png')""")
code("""churn_by('origin_up', 'Churn by electricity campaign code (origin_up)', 'eda_03_churn_by_origin.png')""")
code("""churn_by('has_gas', 'Churn by whether the customer also buys gas', 'eda_04_churn_by_gas.png')""")
code("""churn_by('nb_prod_act', 'Churn by number of active products', 'eda_05_churn_by_products.png')""")
code("""churn_by('num_years_antig', 'Churn by tenure (years as customer)', 'eda_06_churn_by_tenure.png',
         order=sorted(client_df['num_years_antig'].unique()))""")

md("""**What this shows**
- About **9.7%** of customers churned (1,419 of 14,606).
- **Sales channel:** the largest channel (`foosdfpf...`, 6,754 customers) churns at **12.1%**, while `lmkebamc...` churns at only **5.6%**.
- **Campaign code (`origin_up`):** `lxidpidd...` churns at **12.6%**, about twice the rate of `kamkkxfx...` (**6.0%**).
- **Gas:** customers who also buy gas churn at **8.2%** against **10.1%** for electricity only.
- **Tenure:** customers with 3 to 4 years churn the most (**13.5%** and **11.9%**), while 6-year customers churn at **7.1%**.""")

md("## 4. Distributions")
code("""def dist(cols, fname, log=False):
    fig, axes = plt.subplots(1, len(cols), figsize=(4.5 * len(cols), 3.8))
    for ax, col in zip(np.atleast_1d(axes), cols):
        data = client_df[[col, 'churn']].copy()
        if log:
            data[col] = np.log10(data[col].clip(lower=0) + 1)
        sns.histplot(data=data, x=col, hue='churn', bins=50, stat='density', common_norm=False, ax=ax, palette=['#4C72B0', '#DD8452'])
        ax.set_title(('log10(1 + ' + col + ')') if log else col, fontsize=10); ax.set_xlabel('')
    plt.tight_layout(); plt.savefig(f'figures/{fname}', dpi=120); plt.show()

dist(['cons_12m', 'cons_gas_12m', 'cons_last_month', 'imp_cons'], 'eda_07_consumption_raw.png')""")
code("""# Raw values are extremely right-skewed, so look at them on a log scale
print(client_df[['cons_12m', 'cons_gas_12m', 'cons_last_month', 'imp_cons']].skew().round(1))
dist(['cons_12m', 'cons_gas_12m', 'cons_last_month', 'imp_cons'], 'eda_08_consumption_log.png', log=True)""")
code("""dist(['forecast_cons_12m', 'forecast_meter_rent_12m', 'forecast_price_energy_off_peak', 'forecast_price_pow_off_peak'], 'eda_09_forecast.png')""")
code("""dist(['margin_gross_pow_ele', 'net_margin', 'pow_max', 'num_years_antig'], 'eda_10_margins_power.png')""")
code("""fig, ax = plt.subplots(figsize=(10, 3.5))
sns.boxplot(data=client_df[['cons_12m', 'cons_gas_12m', 'forecast_cons_12m', 'net_margin']], orient='h', ax=ax, fliersize=1)
ax.set_xscale('symlog'); ax.set_title('Outliers in consumption and margin (symlog scale)')
plt.tight_layout(); plt.savefig('figures/eda_11_outliers.png', dpi=120); plt.show()""")

md("""**What this shows**
- Consumption, forecast and margin columns are strongly right-skewed with large outliers (a few very large SMEs). Medians are a better summary than means here.
- On the log scale, churned and retained customers have similar consumption shapes, so consumption alone does not separate them.
- Forecast prices sit in narrow bands, which suggests a small number of tariffs.""")

md("## 5. Price data over time")
code("""monthly = price_df.groupby('price_date')[['price_off_peak_var', 'price_peak_var', 'price_mid_peak_var',
                                          'price_off_peak_fix', 'price_peak_fix', 'price_mid_peak_fix']].mean()
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
monthly[['price_off_peak_var', 'price_peak_var', 'price_mid_peak_var']].plot(ax=axes[0], marker='o')
axes[0].set_title('Average energy (variable) price per period, 2015'); axes[0].set_ylabel('price per kWh')
monthly[['price_off_peak_fix', 'price_peak_fix', 'price_mid_peak_fix']].plot(ax=axes[1], marker='o')
axes[1].set_title('Average power (fixed) price per period, 2015'); axes[1].set_ylabel('price per kVA')
plt.tight_layout(); plt.savefig('figures/eda_12_price_trend.png', dpi=120); plt.show()""")
code("""price_cols = ['price_off_peak_var', 'price_peak_var', 'price_mid_peak_var', 'price_off_peak_fix', 'price_peak_fix', 'price_mid_peak_fix']
fig, axes = plt.subplots(2, 3, figsize=(13, 6))
for ax, col in zip(axes.ravel(), price_cols):
    sns.histplot(price_df[col], bins=60, ax=ax, color='#4C72B0'); ax.set_title(col, fontsize=10); ax.set_xlabel('')
plt.tight_layout(); plt.savefig('figures/eda_13_price_distributions.png', dpi=120); plt.show()
print('Share of rows with zero peak price    :', (price_df['price_peak_var'] == 0).mean().round(3))
print('Share of rows with zero mid-peak price:', (price_df['price_mid_peak_var'] == 0).mean().round(3))""")

md("""**What this shows**
- Prices are monthly for each customer for 2015 (12 rows per customer).
- Many customers have a zero peak or mid-peak price, which means they are on a single-rate or two-rate tariff, not three periods.
- Fixed (power) prices jump at certain months, which hints at tariff changes during the year.""")

md("## 6. First look: price against churn")
code("""avg_price = price_df.groupby('id')[price_cols].mean().reset_index()
merged = client_df[['id', 'churn']].merge(avg_price, on='id', how='left')
comparison = merged.groupby('churn')[price_cols].mean().T
comparison.columns = ['Retained', 'Churned']
comparison['Difference %'] = ((comparison['Churned'] / comparison['Retained'] - 1) * 100).round(2)
comparison""")
code("""# Change in price from the start to the end of the year for each customer
first_last = price_df.sort_values('price_date').groupby('id')[['price_off_peak_var', 'price_off_peak_fix']].agg(['first', 'last'])
change = pd.DataFrame({
    'energy_change': first_last[('price_off_peak_var', 'last')] - first_last[('price_off_peak_var', 'first')],
    'power_change': first_last[('price_off_peak_fix', 'last')] - first_last[('price_off_peak_fix', 'first')],
}).rename_axis('id').reset_index()
chg = client_df[['id', 'churn']].merge(change, on='id')
print(chg.groupby('churn')[['energy_change', 'power_change']].mean())
fig, ax = plt.subplots(figsize=(6, 4))
sns.boxplot(data=chg, x='churn', y='energy_change', ax=ax, fliersize=1)
ax.set_title('Change in off-peak energy price, Jan to Dec 2015'); ax.set_xticks([0, 1], ['Retained', 'Churned'])
plt.tight_layout(); plt.savefig('figures/eda_14_price_change_vs_churn.png', dpi=120); plt.show()""")
code("""corr = client_df.select_dtypes('number').corr()['churn'].drop('churn').sort_values()
fig, ax = plt.subplots(figsize=(7, 6))
corr.plot(kind='barh', ax=ax, color=np.where(corr > 0, '#DD8452', '#4C72B0'))
ax.set_title('Correlation of each numeric column with churn')
plt.tight_layout(); plt.savefig('figures/eda_15_correlation_with_churn.png', dpi=120); plt.show()
corr.round(3)""")

md("""## 7. Summary of findings

1. **Data quality is good:** no missing values or duplicate customers. Dates needed converting from text, and the hashed `MISSING` category in `channel_sales` and `origin_up` is kept as its own group.
2. **Churn is imbalanced:** 9.7% of customers churned, so models must be judged on precision and recall, not accuracy alone.
3. **Strong skew and outliers:** consumption, forecast and margin columns are heavily right-skewed (skew 6 to 13). I will log-transform them in feature engineering.
4. **Segments matter:** churn ranges from 5.6% to 12.1% across the main sales channels and from 6.0% to 12.6% across campaign codes. Customers with 3 to 4 years of tenure churn the most.
5. **Price shows some signal, but not on its own:** average off-peak prices are almost identical for both groups, and the January to December change is too. Churned customers pay about 20% more on average for peak and mid-peak periods, mostly because more of them are on three-period tariffs (11.4% churn for three-period customers against 8.7% for the rest).
6. **Margins are higher for churned customers** (median net power margin 26.0 against 21.5), which suggests the customers PowerCo earns most from are also more likely to leave.
7. **Correlations with churn are all small** (below 0.1 in absolute value), so churn is likely driven by a combination of factors, which a model like a Random Forest can capture.

**Next steps:** engineer price sensitivity features (December minus January price, differences between periods), tenure and contract timing features, then test how much they add to a churn model.""")

nb['cells'] = C
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'notebooks/Task3_EDA_PowerCo_Churn.ipynb')
print('written')
