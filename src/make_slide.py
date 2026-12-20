"""One-slide executive summary (PDF) for the PowerCo churn project."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

pdfmetrics.registerFont(TTFont('Carlito', '/usr/share/fonts/truetype/crosextra/Carlito-Regular.ttf'))
pdfmetrics.registerFont(TTFont('Carlito-Bold', '/usr/share/fonts/truetype/crosextra/Carlito-Bold.ttf'))
from reportlab.lib.fonts import addMapping
addMapping('Carlito', 0, 0, 'Carlito'); addMapping('Carlito', 1, 0, 'Carlito-Bold')

S = json.load(open('data/impact_summary.json'))
GREEN, DARK, GREY, LIGHT, RED = HexColor('#1E7F4F'), HexColor('#1F2A30'), HexColor('#5B6770'), HexColor('#EEF4F0'), HexColor('#B23A3A')

# compact chart for the slide
imp_rows = []
pred = pd.read_csv('data/out_of_sample_data_with_predictions.csv')[['id', 'churn', 'churn_probability']]
client = pd.read_csv('data/client_data.csv')[['id', 'forecast_cons_12m', 'forecast_price_energy_off_peak', 'forecast_meter_rent_12m']]
d = pred.merge(client, on='id')
d['rev'] = d.forecast_cons_12m * d.forecast_price_energy_off_peak + d.forecast_meter_rent_12m
scale = len(client) / len(d)
for t in [0.5, 0.4, 0.3, 0.2, 0.15, 0.1]:
    f = d.churn_probability > t
    net = (d.loc[f & (d.churn == 1), 'rev'].sum() * 0.8 - d.loc[f & (d.churn == 0), 'rev'].sum() * 0.2) * scale
    imp_rows.append((f.mean() * 100, net / 1000))
fig, ax = plt.subplots(figsize=(4.2, 2.0), dpi=220)
labels = [f'{p:.0f}%' if p >= 1 else f'{p:.1f}%' for p, _ in imp_rows]
vals = [v for _, v in imp_rows]
bars = ax.bar(labels, vals, color=['#1E7F4F' if v > 0 else '#B23A3A' for v in vals], width=0.65)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + (2 if v > 0 else -2), f'{v:+.0f}k', ha='center',
            va='bottom' if v > 0 else 'top', fontsize=7.5, color='#1F2A30')
ax.axhline(0, color='#1F2A30', lw=0.8)
ax.set_xlabel('Share of customers offered the discount', fontsize=8, color='#5B6770')
ax.set_ylabel('Net benefit / year', fontsize=8, color='#5B6770')
ax.tick_params(labelsize=7.5, colors='#5B6770')
ax.set_ylim(min(vals) * 1.35, max(vals) * 1.6)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('notebooks/figures/slide_chart.png', transparent=False, facecolor='white')

W, H = 13.333 * 72, 7.5 * 72
c = canvas.Canvas('outputs/PowerCo_Churn_Executive_Summary.pdf', pagesize=(W, H))
c.setTitle('PowerCo SME churn: executive summary'); c.setAuthor('Jainam Patel')

def para(text, x, y_top, w, size=11, color=DARK, lead=None, bold=False):
    st = ParagraphStyle('p', fontName='Carlito-Bold' if bold else 'Carlito', fontSize=size,
                        leading=lead or size * 1.22, textColor=color)
    p = Paragraph(text, st)
    _, h = p.wrap(w, 1000)
    p.drawOn(c, x, y_top - h)
    return y_top - h

M = 36
# header
c.setFillColor(GREEN); c.rect(0, H - 8, W, 8, fill=1, stroke=0)
c.setFont('Carlito-Bold', 10); c.setFillColor(GREEN)
c.drawString(M, H - 34, 'EXECUTIVE SUMMARY  |  PowerCo SME churn diagnostic  |  Steering committee update')
para('Price is not the main reason SME customers leave: churn follows margin, consumption and tenure, '
     'so a <font color="#1E7F4F">targeted</font> retention offer beats a blanket 20% discount',
     M, H - 44, W - 2 * M, size=21, lead=25, bold=True)

# key numbers strip
y0 = H - 112
boxes = [
    (f"{S['base_churn_rate']:.1%}".replace('9.7%', '9.7%'), 'of SME customers churned\n(1,419 of 14,606)'),
    (f"~{S['churn_revenue_share']:.0%}", 'of estimated electricity\nrevenue leaves with them'),
    ('Weak', 'link between price changes\nand churn'),
    (f"{S['best_precision']:.0%}", 'of the riskiest 4% flagged by\nthe model really churn (vs 10%)'),
]
bw = (W - 2 * M - 3 * 12) / 4
for i, (num, lab) in enumerate(boxes):
    x = M + i * (bw + 12)
    c.setFillColor(LIGHT); c.roundRect(x, y0 - 62, bw, 62, 6, fill=1, stroke=0)
    c.setFillColor(GREEN); c.setFont('Carlito-Bold', 26); c.drawString(x + 14, y0 - 38, num)
    c.setFillColor(DARK); c.setFont('Carlito', 10.5)
    tx = x + 14 + c.stringWidth(num, 'Carlito-Bold', 26) + 12
    for j, line in enumerate(lab.split('\n')):
        c.drawString(tx, y0 - 24 - j * 13, line)

# three columns
top = y0 - 82
colw = (W - 2 * M - 2 * 24) / 3
heads = ['What we found', 'What the model can do', 'What it is worth']
for i, h in enumerate(heads):
    x = M + i * (colw + 24)
    c.setFillColor(GREEN); c.setFont('Carlito-Bold', 13); c.drawString(x, top - 2, h.upper())
    c.setStrokeColor(GREEN); c.setLineWidth(1.2); c.line(x, top - 8, x + colw, top - 8)

bul = lambda items: ''.join(f'<bullet>&bull;</bullet>{t}<br/>' for t in items)
x1 = M
y = top - 18
for t in [
    '<b>Price sensitivity is a minor driver.</b> Churned and retained customers paid almost the same off-peak prices, and their January to December price change was nearly identical.',
    '<b>Margin and consumption matter most</b>: power margins, 12-month consumption and meter rent are the model\'s top drivers.',
    '<b>Newer customers leave more</b>: churn is 15% at 2 years of tenure and about 7% after 5 years.',
    '<b>One sales channel and one campaign code</b> churn at 12 to 13%, against 6% for the best segments.',
]:
    y = para('&bull;&nbsp;' + t, x1, y, colw, size=10.5, lead=13) - 6

x2 = M + colw + 24
y = top - 18
for t in [
    'A <b>Random Forest</b> trained on 61 customer, price and tenure features, tested on 3,652 customers it had never seen.',
    '<b>Precise but cautious:</b> 76% of the customers it labels as churners do churn, but at its default setting it finds only 8% of all churners.',
    '<b>Strong at ranking risk</b> (ROC AUC 0.70): focusing on the riskiest 4% of customers finds 44% churners, <b>4.6 times</b> the 9.7% base rate.',
    'Scores were stable across 5-fold cross-validation.',
]:
    y = para('&bull;&nbsp;' + t, x2, y, colw, size=10.5, lead=13) - 6

x3 = M + 2 * (colw + 24)
c.drawImage('notebooks/figures/slide_chart.png', x3, top - 18 - colw * 2.0 / 4.2, colw, colw * 2.0 / 4.2)
y = top - 18 - colw * 2.0 / 4.2 - 4
y = para(f'<b>Targeted:</b> offering 20% only to the riskiest ~4% of customers is worth about '
         f'<b>+{S["best_net_benefit"] / 1000:.0f}k a year</b> (best case).', x3, y, colw, size=10.5, lead=13) - 4
y = para(f'<b>Blanket:</b> 20% for every customer would cost about <font color="#B23A3A"><b>'
         f'{S["blanket_net"] / 1000:,.0f}k a year</b></font>, because most customers were never going to leave.',
         x3, y, colw, size=10.5, lead=13)

# next steps band
band_h = 74
c.setFillColor(DARK); c.rect(0, 22, W, band_h, fill=1, stroke=0)
c.setFillColor(white); c.setFont('Carlito-Bold', 13); c.drawString(M, 22 + band_h - 22, 'RECOMMENDED NEXT STEPS')
steps = [
    '<b>1. Pilot a targeted offer</b> for the highest-risk customers, with a control group to measure how many really stay.',
    '<b>2. Prioritise</b> customers in their first 2 to 4 years and high-margin accounts in the high-churn channel and campaign.',
    '<b>3. Improve the model</b> with service, complaint and competitor-offer data, and tune it to catch more churners.',
]
sw = (W - 2 * M - 2 * 18) / 3
for i, t in enumerate(steps):
    para(t, M + i * (sw + 18), 22 + band_h - 30, sw, size=10.5, color=white, lead=13)

c.setFillColor(GREY); c.setFont('Carlito', 8)
c.drawString(M, 9, 'Source: PowerCo client and price data (14,606 SME customers, 2015 prices); Random Forest churn model. '
             'Benefit assumes every flagged churner accepts the discount and stays; revenue = forecast consumption x off-peak price + meter rent.')
c.setFont('Carlito', 9); c.setFillColor(GREY)
c.drawRightString(W - M, H - 34, 'Prepared by Jainam Patel, BCG X Data Science job simulation')
c.showPage(); c.save()
print('saved')
