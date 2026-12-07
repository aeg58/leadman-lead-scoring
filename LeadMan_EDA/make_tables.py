"""Turns the CSV outputs of the notebook into LaTeX tables for the report."""
from pathlib import Path
import pandas as pd

OUT, TAB = Path("output"), Path("report/tables")
TAB.mkdir(parents=True, exist_ok=True)

def esc(x):
    s = str(x)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("≥", r"$\geq$"), ("→", r"$\rightarrow$"), ("−", "--"), ("×", r"$\times$"), ("<", r"$<$"), (">", r"$>$")]:
        s = s.replace(a, b)
    return s

def table(df, name, colspec, header, fmt=None, size=r"\small"):
    fmt = fmt or {}
    rows = []
    for idx, r in df.iterrows():
        cells = [esc(idx)] + [(fmt[c](v) if c in fmt else esc(v)) for c, v in r.items()]
        rows.append(" & ".join(cells) + r" \\")
    body = "\n".join(rows)
    tex = f"""{size}
\\begin{{tabular}}{{{colspec}}}
\\toprule
{' & '.join(header)} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
"""
    (TAB / f"{name}.tex").write_text(tex)

pct = lambda v: f"{v:.1f}"
f2 = lambda v: f"{v:.2f}"
f3 = lambda v: f"{v:.3f}"

# missing values
m = pd.read_csv(OUT / "missing_values.csv", index_col=0)
table(m, "missing", "lrr", ["Column", "Missing \\% (as loaded)", "Missing \\% ('Select' = missing)"], {c: pct for c in m.columns})

# numeric summary
n = pd.read_csv(OUT / "numeric_summary.csv", index_col=0)
n = n[["count", "mean", "std", "50%", "95%", "99%", "max", "IQR_outliers", "skewness"]]
table(n, "numeric_summary", "lrrrrrrrrr", ["Feature", "n", "Mean", "SD", "Median", "P95", "P99", "Max", "IQR outl.", "Skew"],
      {"count": lambda v: f"{v:,.0f}", "mean": f2, "std": f2, "50%": f2, "95%": f2, "99%": f2, "max": f2,
       "IQR_outliers": lambda v: f"{v:,.0f}", "skewness": f2}, size="")

# split
s = pd.read_csv(OUT / "split_summary.csv", index_col=0)
table(s, "split", "lrrr", ["Part", "Rows", "Share \\%", "Conversion rate \\%"], {"rows": lambda v: f"{v:,.0f}", "share_%": pct, "conversion_rate_%": f2})

# leakage
l = pd.read_csv(OUT / "leakage_audit.csv", index_col=0)
table(l, "leakage", "lrrrr", ["Column", "Missing \\%", "Cramér's V", "Lowest cat. rate \\%", "Highest cat. rate \\%"],
      {c: (f2 if "V" in c else pct) for c in l.columns})

# numeric tests
t = pd.read_csv(OUT / "numeric_tests.csv", index_col=0)
table(t, "numeric_tests", "lrrrr", ["Feature", "Median (conv.)", "Median (not conv.)", "Mann--Whitney $p$", "Rank-biserial $r$"],
      {"median_converted": lambda v: f"{v:.0f}", "median_not_converted": lambda v: f"{v:.0f}",
       "Mann-Whitney p": lambda v: f"{v:.1e}".replace("e-", r"$\times10^{-") + "}$" if v < 0.001 else f"{v:.3f}",
       "rank-biserial r": lambda v: f"{v:+.2f}"})

# informative missingness
i = pd.read_csv(OUT / "informative_missingness.csv", index_col=0)
table(i, "missingness", "lrrr", ["Feature", "Missing \\%", "Conv. rate if missing \\%", "Conv. rate if answered \\%"], {c: pct for c in i.columns})

# zero-time
z = pd.read_csv(OUT / "zero_time_by_origin.csv")
z = z.set_index(z.columns[0])
z.index.name = None
table(z, "zero_time", "llrr", ["Time on site", "Lead Origin", "Conv. rate", "n"], {"Lead Origin": esc, "mean": lambda v: f"{v*100:.1f}" + r"\%", "size": lambda v: f"{v:,.0f}"})

# caps and encoding
c = pd.read_csv(OUT / "outlier_caps.csv", index_col=0)
table(c, "caps", "lrrr", ["Feature", "P1 (train)", "P99 (train)", "Raw max (train)"], {k: f2 for k in c.columns})
e = pd.read_csv(OUT / "encoding_summary.csv", index_col=0)
table(e, "encoding", "lrr", ["Feature", "Categories in train", "One-hot columns"])

# sanity check
v = pd.read_csv(OUT / "sanity_check_validation.csv", index_col=0)
table(v, "sanity", "lrrr", ["Model (validation set)", "Accuracy", "F1", "ROC-AUC"], {k: f3 for k in v.columns})

# cleaning log as longtable
log = pd.read_csv(OUT / "cleaning_log.csv", index_col=0)
rows = "\n".join(" & ".join([esc(i)] + [esc(x) for x in r.values]) + r" \\ \midrule" for i, r in log.iterrows())
(TAB / "cleaning_log.tex").write_text(r"""\footnotesize
\begin{longtable}{p{0.6cm}p{3.1cm}p{3.0cm}p{5.2cm}p{2.6cm}}
\caption{Cleaning and preprocessing log.}\label{tab:log}\\
\toprule
ID & Decision & Applies to & Reason & Effect \\
\midrule
\endfirsthead
\toprule
ID & Decision & Applies to & Reason & Effect \\
\midrule
\endhead
""" + rows + "\n\\bottomrule\n\\end{longtable}\n\\normalsize\n")
print(sorted(p.name for p in TAB.iterdir()))
