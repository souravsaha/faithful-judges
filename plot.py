import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import matplotlib
matplotlib.use("pgf")                      # must be set before importing pyplot
from pathlib import Path
ICONS = "/ecir-27-faithful-llms-as-judges/icons"

preamble = r"""
\usepackage{graphicx}
\newcommand{\symbolimg}[2][0.9cm]{%
  \ensuremath{\vcenter{\hbox{\includegraphics[height=#1]{#2}}}}%
}
""" + rf"""
\newcommand{{\mistral}}{{\symbolimg[0.65cm]{{{ICONS}/mistral.png}}}}
\newcommand{{\llama}}{{\symbolimg[0.65cm]{{{ICONS}/llama.png}}}}
\newcommand{{\gemini}}{{\symbolimg[0.65cm]{{{ICONS}/gemini.png}}}}
\newcommand{{\deepseek}}{{\symbolimg[0.65cm]{{{ICONS}/deepseek.png}}}}
\newcommand{{\qwen}}{{\symbolimg[0.65cm]{{{ICONS}/qwen.png}}}}
\newcommand{{\openai}}{{\symbolimg[0.65cm]{{{ICONS}/openai.png}}}}

"""
plt.rcParams.update({
    "pgf.texsystem": "pdflatex",
    "pgf.rcfonts": False,
    "pgf.preamble": preamble,
    "text.usetex": True,
})




# 1. Load data
# df = pd.read_csv('faithfulness_experiment - Sheet4.csv')
df = pd.read_csv('faithfulness_experiment - inex-09-plot-data.csv')
# df = pd.read_csv('faithfulness_experiment - inex-10-plot-data.csv')
df.columns = ['Category', 'mean', 'ci', 'model']
df = df.dropna(how='all').reset_index(drop=True)

# 2. Assign model names
# In your CSV, the model name appears only on the "medium" row.
# This assigns it to the matching short/medium/long rows.
for i in df.index[df['model'].notna()]:
    df.loc[i - 1, 'model'] = df.loc[i, 'model']
    df.loc[i, 'model'] = df.loc[i, 'model']
    df.loc[i + 1, 'model'] = df.loc[i, 'model']

# 3. Parse 95% CI strings like "[+0.211, +0.244]"
def parse_ci(s):
    s = s.strip('[]')
    low, high = [p.strip().replace('+', '') for p in s.split(',')]
    return float(low), float(high)

ci_vals = df['ci'].apply(parse_ci)
df['ci_low'] = [x[0] for x in ci_vals]
df['ci_high'] = [x[1] for x in ci_vals]
df['mean'] = df['mean'].astype(float)

# Error bar lengths
df['err_low'] = df['mean'] - df['ci_low']
df['err_high'] = df['ci_high'] - df['mean']

# 4. Order categories and models
categories = ['short', 'medium', 'long']
models = df['model'].dropna().unique().tolist()

pivot = (
    df.pivot(index='model', columns='Category', values='mean')
      .reindex(models)[categories]
)

# 5. Plot
sns.set_theme(style='whitegrid', context='talk', font_scale=1.0)
fig, ax = plt.subplots(figsize=(16, 8))

x = np.arange(len(models))
width = 0.25
colors = {
    'short': '#4C72B0',
    'medium': '#DD8452',
    'long': '#55A868'
}

for i, cat in enumerate(categories):
    means = pivot[cat].values

    err_low = []
    err_high = []
    for m in models:
        row = df[(df['model'] == m) & (df['Category'] == cat)].iloc[0]
        err_low.append(row['err_low'])
        err_high.append(row['err_high'])

    yerr = np.array([err_low, err_high])

    ax.bar(
        x + (i - 1) * width,
        means,
        width,
        label=cat.capitalize(),
        color=colors[cat],
        yerr=yerr,
        capsize=4,
        edgecolor='white',
        linewidth=1.2,
        error_kw=dict(ecolor='#333333', lw=1.0, capthick=1.0)
    )

ax.set_xticks(x)
models = [r"\mistral~8B", r"\llama~8B", r"\qwen~8B" , r"\openai~OSS-20B", r"\llama~70B ", r"\qwen~72B", r"\gemini~3.1-flash-lite", r"\deepseek~v4.1-flash"]

ax.set_xticklabels(models, rotation=30, ha='right', fontsize=20)
ax.set_ylabel('mean $\Delta_{L}$')
# ax.set_xlabel('Model')
# ax.set_title('Faithfulness experiment: mean Δ_L by document length',
#              fontsize=18, pad=20)

ax.legend(title='Document length', frameon=True, ncol=3, loc='upper left')
ax.set_ylim(0, 0.55)

ax.yaxis.grid(True, linestyle='--', alpha=0.7)
ax.xaxis.grid(False)

sns.despine(left=True)
plt.tight_layout()
plt.savefig('faithfulness_plot_2009.pdf', format='pdf', bbox_inches='tight')
# plt.savefig('faithfulness_plot_2010.pdf', format='pdf', bbox_inches='tight')
plt.savefig('faithfulness_plot_2009.png', dpi=300, bbox_inches='tight')
# plt.savefig('faithfulness_plot_2010.png', dpi=300, bbox_inches='tight')
plt.show()
plt.show()
