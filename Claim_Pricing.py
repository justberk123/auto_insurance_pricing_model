import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import GammaRegressor, PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, StandardScaler

# 1. Load full frames so target columns (ClaimNb, ClaimAmount) are included
df_freq = fetch_openml(data_id=41214, as_frame=True, parser="pandas")["frame"].copy()
df_sev = fetch_openml(data_id=41215, as_frame=True, parser="pandas")["frame"].copy()

df_freq["IDpol"] = pd.to_numeric(df_freq["IDpol"], errors="raise").round().astype("int64")
df_sev["IDpol"] = pd.to_numeric(df_sev["IDpol"], errors="raise").round().astype("int64")
df_sev["ClaimAmount"] = pd.to_numeric(df_sev["ClaimAmount"], errors="raise").astype(float)

# Aggregate claim payouts to 1 row per policy ID before joining
sev_by_pol = df_sev.groupby("IDpol", as_index=True)["ClaimAmount"].sum()
df = df_freq.set_index("IDpol").join(sev_by_pol, how="left")
df["ClaimAmount"] = df["ClaimAmount"].fillna(0.0).clip(lower=0.0)

# Clean numeric targets and exposure
df["ClaimNb"] = pd.to_numeric(df["ClaimNb"], errors="raise").clip(lower=0, upper=4)
df["Exposure"] = pd.to_numeric(df["Exposure"], errors="raise").clip(upper=1.0)
df = df[df["Exposure"] > 0].copy()

# Align ClaimNb and ClaimAmount when a row has ClaimNb > 0 but zero recorded payout
df.loc[df["ClaimAmount"] == 0, "ClaimNb"] = 0

# Enforce clean feature dtypes
cat_cols = ["Area", "VehBrand", "VehGas", "Region"]
bin_cols = ["DrivAge", "VehAge"]
num_cols = ["VehPower", "BonusMalus", "Density"]
features = cat_cols + bin_cols + num_cols

for col in cat_cols:
    df[col] = df[col].astype(str)
for col in bin_cols + num_cols:
    df[col] = pd.to_numeric(df[col], errors="raise").astype(float)

# 2. Split by policy row before computing outlier caps (prevents data leakage)
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
train_df = train_df.copy()
test_df = test_df.copy()

sev_cap = train_df.loc[train_df["ClaimAmount"] > 0, "ClaimAmount"].quantile(0.995)
for split_df in (train_df, test_df):
    pos = split_df["ClaimAmount"] > 0
    split_df.loc[pos, "ClaimAmount"] = split_df.loc[pos, "ClaimAmount"].clip(upper=sev_cap)
    split_df["Frequency"] = split_df["ClaimNb"] / split_df["Exposure"]
    split_df["AvgSeverity"] = np.where(
        split_df["ClaimNb"] > 0,
        split_df["ClaimAmount"] / split_df["ClaimNb"],
        np.nan,)

# Dense feature matrix so both GLMs and HistGradientBoostingRegressor accept X directly
preprocess = ColumnTransformer(
    [
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("bin", KBinsDiscretizer(n_bins=8, encode="onehot-dense", strategy="quantile"), bin_cols),
        ("num", StandardScaler(), num_cols),
    ],sparse_threshold=0,)

X_train = preprocess.fit_transform(train_df[features])
X_test = preprocess.transform(test_df[features])

# 3. Fit Poisson Frequency GLM and Gamma Severity GLM
freq_glm = PoissonRegressor(alpha=1e-4, max_iter=500)
freq_glm.fit(X_train, train_df["Frequency"], sample_weight=train_df["Exposure"])

train_pos = train_df["ClaimNb"] > 0
sev_glm = GammaRegressor(alpha=1e-3, max_iter=500)
sev_glm.fit(
    X_train[train_pos],
    train_df.loc[train_pos, "AvgSeverity"],
    sample_weight=train_df.loc[train_pos, "ClaimNb"],)

pred_freq_glm = np.clip(freq_glm.predict(X_test), 1e-9, None)
pred_sev_glm = np.clip(sev_glm.predict(X_test), 1e-9, None)
pred_pp_glm = pred_freq_glm * pred_sev_glm

# 4. Fit Gradient-Boosted Tree Frequency Benchmark
freq_hgb = HistGradientBoostingRegressor(
    loss="poisson",
    max_depth=5,
    learning_rate=0.05,
    max_iter=200,
    random_state=42,
)
freq_hgb.fit(X_train, train_df["Frequency"], sample_weight=train_df["Exposure"])
pred_freq_hgb = np.clip(freq_hgb.predict(X_test), 1e-9, None)

print(
    "GLM Poisson deviance:",
    round(
        mean_poisson_deviance(
            test_df["Frequency"], pred_freq_glm, sample_weight=test_df["Exposure"]
        ),5,),)
print(
    "HGB Poisson deviance:",
    round(
        mean_poisson_deviance(
            test_df["Frequency"], pred_freq_hgb, sample_weight=test_df["Exposure"]
            ),5,),)

# 5. Exposure-weighted decile lift table (1 = lowest predicted risk, 10 = highest)
lift_df = pd.DataFrame({
    "actual_loss": test_df["ClaimAmount"].to_numpy(),
    "exposure": test_df["Exposure"].to_numpy(),
    "pred_pp_glm": pred_pp_glm,
}).sort_values("pred_pp_glm", kind="mergesort")

cum_exp = lift_df["exposure"].cumsum() / lift_df["exposure"].sum()
lift_df["decile"] = np.ceil(cum_exp * 10).clip(1, 10).astype(int)

decile_summary = lift_df.groupby("decile").apply(
    lambda g: pd.Series({
        "exposure_years": round(g["exposure"].sum(), 1),
        "actual_pure_premium": round(g["actual_loss"].sum() / g["exposure"].sum(), 2),
        "pred_pure_premium": round(
            np.average(g["pred_pp_glm"], weights=g["exposure"]), 2),}),include_groups=False,)
print("\nDecile lift summary (GLM):")
print(decile_summary)

