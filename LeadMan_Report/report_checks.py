"""Extra checks for the final report (training and validation data only; the test set is not used).
Run from the LeadMan_Report folder:  python report_checks.py
Writes CSV files to checks/."""
import time, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, recall_score, brier_score_loss

SEED = 42
HERE = Path(__file__).resolve().parent
OUT = HERE / "checks"; OUT.mkdir(exist_ok=True)

class QuantileClipper(BaseEstimator, TransformerMixin):
    def __init__(self, lower=0.01, upper=0.99): self.lower, self.upper = lower, upper
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0); self.hi_ = np.nanquantile(X, self.upper, axis=0); return self
    def transform(self, X): return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

raw = pd.read_csv(HERE.parent / "data" / "Lead Scoring.csv")
df = raw.replace("Select", np.nan).copy()
df["Lead Source"] = df["Lead Source"].replace({"google": "Google", "youtubechannel": "YouTube"})
for c in ["Do Not Email", "A free copy of Mastering The Interview"]:
    df[c] = df[c].map({"Yes": 1, "No": 0})
df = df.rename(columns={"What is your current occupation": "Occupation",
                        "A free copy of Mastering The Interview": "Free Interview Copy"})
train, temp = train_test_split(df, test_size=0.30, stratify=df["Converted"], random_state=SEED)
val, _test_not_used = train_test_split(temp, test_size=0.50, stratify=temp["Converted"], random_state=SEED)

NUM = ["TotalVisits", "Total Time Spent on Website", "Page Views Per Visit"]
BIN = ["Do Not Email", "Free Interview Copy"]
CAT = ["Lead Origin", "Lead Source", "Specialization", "Occupation", "City"]
F = NUM + BIN + CAT
Xtr, ytr, Xva, yva = train[F], train["Converted"], val[F], val["Converted"]

def prep(cat=CAT):
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("clip", QuantileClipper()), ("scale", StandardScaler())]), NUM),
        ("miss", MissingIndicator(features="all"), ["TotalVisits"]),
        ("bin", "passthrough", BIN),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False))]), cat)])

# best configurations from output/tuning_results_final.csv
BEST = {
    "Logistic regression": LogisticRegression(C=0.3, max_iter=3000),
    "k-NN": KNeighborsClassifier(n_neighbors=75, p=1, weights="uniform"),
    "Decision tree": DecisionTreeClassifier(criterion="entropy", max_depth=7, min_samples_leaf=30, random_state=SEED),
    "Random forest": RandomForestClassifier(n_estimators=300, max_depth=8, max_features=0.3, min_samples_leaf=1, random_state=SEED, n_jobs=-1),
    "Gradient boosting": GradientBoostingClassifier(n_estimators=250, learning_rate=0.05, max_depth=3, random_state=SEED),
    "SVM (RBF)": SVC(C=1, gamma=0.03, random_state=SEED),
}
pipe = {n: Pipeline([("prep", prep()), ("model", m)]) for n, m in BEST.items()}

# 1) paired comparison on 25 new splits (different seed, so no split was used for tuning)
def corrected_ttest(a, b, n_train, n_test):
    d = a - b; k = len(d)
    t = d.mean() / np.sqrt(d.var(ddof=1) * (1 / k + n_test / n_train))
    return d.mean(), int((d > 0).sum()), 2 * stats.t.sf(abs(t), k - 1)
n_te = len(Xtr) // 5; n_tr = len(Xtr) - n_te
rows = []
for seed in [7, 2026]:
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed)
    s = {n: cross_val_score(clone(pipe[n]), Xtr, ytr, cv=rcv, scoring="roc_auc", n_jobs=-1)
         for n in ["Random forest", "Gradient boosting", "Logistic regression"]}
    for other in ["Gradient boosting", "Logistic regression"]:
        d, w, p = corrected_ttest(s["Random forest"], s[other], n_tr, n_te)
        rows.append({"split seed": seed, "comparison": f"Random forest vs {other}",
                     "mean ROC-AUC difference": round(d, 4), "RF better in (of 25)": w, "corrected p": round(p, 4)})
pd.DataFrame(rows).to_csv(OUT / "paired_cv_new_seeds.csv", index=False)

# 2) training and prediction time of the final configurations (median of 5 runs, this laptop)
rows = []
for n, p in pipe.items():
    fit, pred = [], []
    for _ in range(5):
        m = clone(p); t0 = time.perf_counter(); m.fit(Xtr, ytr); fit.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); (m.predict_proba(Xva) if hasattr(m, "predict_proba") else m.decision_function(Xva)); pred.append(time.perf_counter() - t0)
    rows.append({"model": n, "fit time (s)": round(float(np.median(fit)), 3), "predict 1,386 leads (s)": round(float(np.median(pred)), 3)})
pd.DataFrame(rows).to_csv(OUT / "fit_times_final.csv", index=False)

# 3) validation: random forest trained on the training set, threshold 0.30, results by group
rf = clone(pipe["Random forest"]).fit(Xtr, ytr)
p_va = rf.predict_proba(Xva)[:, 1]
v = val.assign(score=p_va, called=(p_va >= 0.30).astype(int))
v["Occupation group"] = v["Occupation"].fillna("Unknown (skipped)")
rows = []
for g, d in v.groupby("Occupation group"):
    rows.append({"group": g, "leads": len(d), "converted %": round(d["Converted"].mean() * 100, 1),
                 "called %": round(d["called"].mean() * 100, 1),
                 "recall %": round(recall_score(d["Converted"], d["called"]) * 100, 1) if d["Converted"].sum() >= 5 else np.nan})
pd.DataFrame(rows).sort_values("leads", ascending=False).to_csv(OUT / "validation_by_occupation.csv", index=False)

# 4) calibration summary on validation
pd.DataFrame([{"mean score": round(p_va.mean(), 3), "observed rate": round(yva.mean(), 3),
               "Brier": round(brier_score_loss(yva, p_va), 3)}]).to_csv(OUT / "validation_calibration.csv", index=False)

# 5) leakage check on the final feature set (default logistic regression, validation)
lr0 = Pipeline([("prep", prep()), ("model", LogisticRegression(max_iter=3000))]).fit(Xtr, ytr)
lr1 = Pipeline([("prep", prep(CAT + ["Tags", "Lead Quality"])), ("model", LogisticRegression(max_iter=3000))]).fit(train[F + ["Tags", "Lead Quality"]], ytr)
pd.DataFrame([{"clean final features": round(roc_auc_score(yva, lr0.predict_proba(Xva)[:, 1]), 3),
               "with Tags and Lead Quality": round(roc_auc_score(yva, lr1.predict_proba(val[F + ["Tags", "Lead Quality"]])[:, 1]), 3)}]).to_csv(OUT / "leakage_check_final_features.csv", index=False)

# 6) overlap: test rows are NOT used; overlap measured between training and validation feature vectors
key = lambda d: d[F].map(str).agg("|".join, axis=1)
print("validation rows with an identical feature vector in training:", key(val).isin(set(key(train))).sum(), "of", len(val))
for f in sorted(OUT.glob("*.csv")):
    print("\n==", f.name); print(pd.read_csv(f).to_string(index=False))
