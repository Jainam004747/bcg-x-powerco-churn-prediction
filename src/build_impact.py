import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# PowerCo churn: Business impact of a targeted discount
**BCG X Data Science job simulation (Forage), Task 6 support analysis**
Author: Jainam Patel

The executive summary needs a "so what": what would acting on the model be worth? This notebook estimates the value of offering a **20% discount** (the figure the Head of SME suggested at the start of the project) only to customers the model flags as high risk.

**Assumptions (kept simple and stated openly)**
- Annual electricity revenue per customer = forecast 12-month consumption x forecast off-peak energy price + forecast meter rent.
- A churner who is not offered a discount leaves, and PowerCo loses that revenue.
- **Best case:** every flagged churner accepts the discount and stays, so PowerCo keeps 80% of that revenue.
- A flagged customer who was not going to churn still gets the discount, which costs 20% of their revenue.
- Results come from the 3,652 test customers (25% of the base) and are scaled by 4 to the whole customer base.""")
code("""import json, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style='whitegrid', palette='deep')
os.makedirs('figures', exist_ok=True)

pred = pd.read_csv('../data/out_of_sample_data_with_predictions.csv')[['id', 'churn', 'churn_probability']]
client = pd.read_csv('../data/client_data.csv')[['id', 'forecast_cons_12m', 'forecast_price_energy_off_peak', 'forecast_meter_rent_12m']]
d = pred.merge(client, on='id', how='left')
d['revenue'] = d['forecast_cons_12m'] * d['forecast_price_energy_off_peak'] + d['forecast_meter_rent_12m']
print(d.shape, '| missing revenue:', d['revenue'].isna().sum())
d['revenue'].describe().round(1)""")
code("""SCALE = len(client) / len(d)  # test set is 25% of customers
total_rev, churn_rev = d['revenue'].sum(), d.loc[d['churn'] == 1, 'revenue'].sum()
print(f'Scale factor to the full base: {SCALE:.2f}')
print(f'Estimated revenue lost to churners: {churn_rev * SCALE:,.0f} per year '
      f'({churn_rev / total_rev:.1%} of estimated electricity revenue)')""")
code("""DISCOUNT = 0.20
rows = []
for t in [0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1]:
    flagged = d['churn_probability'] > t
    tp = flagged & (d['churn'] == 1)
    fp = flagged & (d['churn'] == 0)
    kept = d.loc[tp, 'revenue'].sum() * (1 - DISCOUNT)
    cost = d.loc[fp, 'revenue'].sum() * DISCOUNT
    rows.append({'Threshold': t, 'Customers flagged': int(flagged.sum() * SCALE),
                 'Share of base flagged': flagged.mean(), 'Churners reached': tp.sum() / (d['churn'] == 1).sum(),
                 'Precision': tp.sum() / max(flagged.sum(), 1),
                 'Revenue kept': kept * SCALE, 'Discount cost': cost * SCALE, 'Net benefit': (kept - cost) * SCALE})
impact = pd.DataFrame(rows)
impact.style.hide(axis='index').format({'Threshold': '{:.2f}', 'Customers flagged': '{:,}', 'Share of base flagged': '{:.1%}', 'Churners reached': '{:.1%}', 'Precision': '{:.1%}',
                     'Revenue kept': '{:,.0f}', 'Discount cost': '{:,.0f}', 'Net benefit': '{:,.0f}'})""")
code("""best = impact.loc[impact['Net benefit'].idxmax()]
blanket_cost = d.loc[d['churn'] == 0, 'revenue'].sum() * DISCOUNT * SCALE
blanket_kept = churn_rev * (1 - DISCOUNT) * SCALE
print(f"Best threshold: {best['Threshold']}: flag {int(best['Customers flagged']):,} customers ({best['Share of base flagged']:.1%} of base), "
      f"reach {best['Churners reached']:.0%} of churners, precision {best['Precision']:.0%}, net benefit {best['Net benefit']:,.0f} per year")
print(f'For comparison, a 20% discount to every customer: keeps {blanket_kept:,.0f} but costs {blanket_cost:,.0f} '
      f'= net {blanket_kept - blanket_cost:,.0f} per year')""")
code("""fig, ax = plt.subplots(figsize=(8, 4.2))
ax.bar(impact['Threshold'].astype(str), impact['Net benefit'] / 1000,
       color=np.where(impact['Net benefit'] > 0, '#55A868', '#C44E52'))
ax.axhline(0, color='black', lw=0.8)
ax.set_xlabel('Model threshold (lower = more customers get the discount)')
ax.set_ylabel('Net benefit per year (thousands)')
ax.set_title('Best-case net benefit of a 20% discount to flagged customers')
plt.tight_layout(); plt.savefig('figures/impact_01_net_benefit.png', dpi=150); plt.show()""")
code("""summary = {
    'customers': int(len(client)), 'churners': int(pd.read_csv('../data/client_data.csv')['churn'].sum()),
    'churn_revenue_share': float(churn_rev / total_rev), 'churn_revenue_full': float(churn_rev * SCALE),
    'best_threshold': float(best['Threshold']), 'best_flagged': int(best['Customers flagged']),
    'best_share_flagged': float(best['Share of base flagged']), 'best_reach': float(best['Churners reached']),
    'best_precision': float(best['Precision']), 'best_net_benefit': float(best['Net benefit']),
    'blanket_net': float(blanket_kept - blanket_cost), 'base_churn_rate': float(d['churn'].mean()),
}
json.dump(summary, open('../data/impact_summary.json', 'w'), indent=2)
summary""")

md("""## What this means
- Churners take roughly a tenth of PowerCo's estimated electricity revenue with them each year.
- A **blanket 20% discount for every customer would lose money**: most customers were never going to leave, so PowerCo would give away far more than it keeps.
- A **targeted discount** for the customers the model ranks as riskiest pays off, with the best result at a threshold around 0.3 (a small share of the base, where almost half of flagged customers really churn).
- These figures are a **best case**: they assume every flagged churner accepts the offer and stays. A pilot with a control group is needed to measure the real acceptance rate before rolling out.""")

nb['cells'] = C
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'notebooks/Task6_Business_Impact_PowerCo.ipynb')
print('written')
