import os
import time
import math
import joblib
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score, train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import Ridge

from sklearn.feature_selection import SelectFromModel

import shap
import optuna
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# Settings

RANDOM_STATE = 42

N_TRIALS_CONF = 400
N_INTERP = 10              
CV_FOLDS = 5
TEST_SIZE = 0.2
RESULTS_DIR = "results_merged_final"
os.makedirs(RESULTS_DIR, exist_ok=True)

DATA_PATH = "FINAL PCF DATASET.xlsx"  

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.dpi": 200,
    "savefig.dpi": 300,
})
sns.set_style("white")


#  Load and validate dataset

print("Loading dataset:", DATA_PATH)
df_raw = pd.read_excel(DATA_PATH)
required_columns = [
    "Ratio", "Shape", "No. of rings", "Anomaly position", "Wavelength",
    "dispersion(y)", "non linearity(y)", "conf loss(y)"
]
missing = [c for c in required_columns if c not in df_raw.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")
df_raw = df_raw.copy()
print(f"Dataset rows: {len(df_raw)}")


# Shape encoder 

def encode_shape_column(series):
    mapped = []
    for v in series:
        if pd.isna(v):
            mapped.append(np.nan)
            continue
        if isinstance(v, str):
            s = v.strip().lower()
            if "hex" in s:
                mapped.append(6)
            elif "hept" in s:
                mapped.append(7)
            elif "oct" in s:
                mapped.append(8)
            else:
                digits = ''.join(filter(str.isdigit, s))
                if digits:
                    mapped.append(int(digits))
                else:
                    mapped.append(np.nan)
        else:
            try:
                n = int(v)
                if n in (1,2,3):
                    mapped.append({1:6,2:7,3:8}[n])
                else:
                    mapped.append(n)
            except:
                mapped.append(np.nan)
    return pd.Series(mapped, index=series.index)

df_raw["Shape"] = encode_shape_column(df_raw["Shape"])


# Feature engineering

def generate_features(df):
    df = df.copy()
    for c in ["Ratio", "Shape", "No. of rings", "Anomaly position", "Wavelength"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Wavelength terms
    df["lambda_sq"] = df["Wavelength"] ** 2
    df["lambda_cubed"] = df["Wavelength"] ** 3
    df["inv_lambda_sq"] = 1.0 / (df["Wavelength"] ** 2 + 1e-12)
    df["inv_lambda_cubed"] = 1.0 / (df["Wavelength"] ** 3 + 1e-18)
    df["log_lambda"] = np.log10(df["Wavelength"].clip(lower=1e-12))

    # Structural interactions
    df["ratio_div_anomaly"] = df["Ratio"] / (df["Anomaly position"] + 1e-12)
    df["ratio_div_rings"] = df["Ratio"] / (df["No. of rings"] + 1e-12)
    df["rings_sq"] = df["No. of rings"] ** 2
    df["anomaly_sq"] = df["Anomaly position"] ** 2
    df["shape_sq"] = df["Shape"] ** 2
    df["log_ratio"] = np.log10(df["Ratio"].clip(lower=1e-9))
    df["log_rings"] = np.log10(df["No. of rings"].clip(lower=1e-9))

    df["ratio_wavelength"] = df["Ratio"] * df["Wavelength"]
    df["shape_wavelength"] = df["Shape"] * df["Wavelength"]
    df["ratio_shape"] = df["Ratio"] * df["Shape"]
    df["ratio_ring_interaction"] = df["Ratio"] * df["No. of rings"]
    df["shape_ring_interaction"] = df["Shape"] * df["No. of rings"]
    df["ratio_loglambda"] = df["Ratio"] * df["log_lambda"]
    df["shape_lambda_interaction"] = df["Shape"] * df["lambda_sq"]
    df["ratio_lambda_interaction"] = df["Ratio"] * df["lambda_sq"]

    # Packing constant
    def packing_constant(shape_val):
        try:
            s = int(shape_val)
        except:
            return 0.86
        if s == 6:
            return np.pi / (2.0 * np.sqrt(3.0))
        elif s == 8:
            return 0.86
        elif s == 7:
            return 0.84
        else:
            return 0.86

    pack_consts = df["Shape"].apply(packing_constant)
    df["air_fill_fraction"] = pack_consts * (df["Ratio"] ** 2)

    # core scale & V param
    df["core_scale_proxy"] = df["No. of rings"] * (1.0 - df["air_fill_fraction"].clip(0, 0.9999)) * 0.5
    df["V_eff_approx"] = (2.0 * np.pi / (df["Wavelength"] + 1e-12)) * df["core_scale_proxy"]

    df["rings_over_lambda"] = df["No. of rings"] / (df["Wavelength"] + 1e-12)
    df["rings_parity"] = df["No. of rings"] % 2

    df["clad_contrast_proxy"] = (df["air_fill_fraction"] / (1.0 - df["air_fill_fraction"] + 1e-9)).clip(lower=0)
    df["cladding_bg_proxy"] = np.tanh(5.0 * (df["air_fill_fraction"] - 0.2))

    df["leakage_proxy_1"] = df["V_eff_approx"] * df["clad_contrast_proxy"]
    df["leakage_proxy_2"] = df["Ratio"] * df["No. of rings"]
    df["leakage_proxy_3"] = df["rings_over_lambda"] * df["cladding_bg_proxy"]

    df["modesize_proxy"] = df["core_scale_proxy"] * (1.0 - df["air_fill_fraction"])
    df["inv_modesize"] = 1.0 / (df["modesize_proxy"] + 1e-12)

    df["hole_density_proxy"] = df["air_fill_fraction"] * df["No. of rings"]
    df["radial_confine_term"] = df["No. of rings"] / ((df["Wavelength"] + 1e-12) * (1.0 + df["Ratio"]))

    df["anomaly_over_rings"] = df["Anomaly position"] / (df["No. of rings"] + 1e-9)
    df["anomaly_interaction"] = df["Anomaly position"] * df["Ratio"]

    df["polarization_asym"] = df["rings_parity"] * df["shape_sq"] * df["anomaly_over_rings"]

    df["log_air_fill"] = np.log10(df["air_fill_fraction"].clip(lower=1e-9))
    df["V_sq_times_contrast"] = (df["V_eff_approx"] ** 2) * (df["clad_contrast_proxy"] + 1e-9)

    df["radial_decay_param"] = (df["core_scale_proxy"] / (df["Wavelength"] + 1e-12)) * (1.0 - df["air_fill_fraction"].clip(0, 0.9999))
    df["index_gap_proxy"] = (1.0 - df["air_fill_fraction"]) * df["clad_contrast_proxy"]
    df["ring_density_gradient"] = (df["air_fill_fraction"] * df["No. of rings"]) / (df["No. of rings"] + 1e-9)
    df["anomaly_normalized_distance"] = 1.0 - df["Anomaly position"] / (df["No. of rings"] + 1e-9)
    df["combined_leakage_index"] = df["radial_decay_param"] * (df["V_sq_times_contrast"] + df["leakage_proxy_2"])

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


df = generate_features(df_raw)


# Targets & transforms 

df["conf_loss_log"] = np.log10(df["conf loss(y)"].clip(lower=1e-20))

def signed_log(arr):
    a = np.array(arr, dtype=float)
    return np.sign(a) * np.log10(np.maximum(np.abs(a), 1e-12))
df["dispersion_signed_log"] = signed_log(df["dispersion(y)"])

def make_design_group_id(df_in):
    tup = df_in[["Ratio", "Shape", "No. of rings", "Anomaly position"]].fillna(-999).astype(str).agg("_".join, axis=1)
    return pd.factorize(tup)[0]
df["design_group"] = make_design_group_id(df)


# Prepare numeric feature matrix 

exclude_cols = [
    "dispersion(y)", "dispersion_signed_log",
    "non linearity(y)", "conf loss(y)", "conf_loss_log",
    "design_group"
]
X_all = df.select_dtypes(include=[np.number]).drop(columns=[c for c in exclude_cols if c in df.columns], errors="ignore")
feature_names = X_all.columns.tolist()

# aligned targets
y_disp_signed = df["dispersion_signed_log"].values
y_disp_phys = df["dispersion(y)"].values
y_nonlin = df["non linearity(y)"].values
y_conf_log = df["conf_loss_log"].values
y_conf_phys = df["conf loss(y)"].values
groups = df["design_group"].values

def prepare_target_data(X_df, y_arr, groups_arr):
    mask = (~np.isnan(X_df).any(axis=1)) & (~np.isnan(y_arr))
    Xc = X_df.loc[mask]
    yc = y_arr[mask]
    gc = groups_arr[mask]
    return Xc, yc, gc



# Confinement-loss: improved CPU-only XGB + Optuna function 
def augment_by_wavelength_interpolation(df_in, n_interp=N_INTERP):
    df_in = df_in.copy().reset_index(drop=True)
    design_keys = ["Ratio", "Shape", "No. of rings", "Anomaly position"]
    interp_rows = []
    grouped = df_in.groupby(design_keys, dropna=False)
    for _, group in grouped:
        if group.shape[0] < 2:
            continue
        group_sorted = group.sort_values("Wavelength").reset_index(drop=True)
        for i in range(group_sorted.shape[0] - 1):
            a = group_sorted.loc[i]
            b = group_sorted.loc[i+1]
            fracs = np.linspace(0, 1, n_interp + 2)[1:-1]
            for f in fracs:
                new_row = {}
                for col in group_sorted.columns:
                    va = a[col]
                    vb = b[col]
                    if pd.api.types.is_numeric_dtype(group_sorted[col]):
                        new_row[col] = va + f * (vb - va)
                    else:
                        new_row[col] = va
                interp_rows.append(new_row)
    if len(interp_rows) == 0:
        return df_in.copy()
    df_interp = pd.DataFrame(interp_rows)
    df_aug = pd.concat([df_in, df_interp], ignore_index=True)
    df_aug = df_aug[df_in.columns]
    return df_aug

def add_extra_polys_and_interactions(df):
    d = df.copy()
    # polynomials & targeted interactions 
    d["Ratio_2"] = d["Ratio"] ** 2
    d["Ratio_3"] = d["Ratio"] ** 3
    d["Wavelength_2"] = d["Wavelength"] ** 2
    d["Wavelength_3"] = d["Wavelength"] ** 3
    d["Rings_2"] = d["No. of rings"] ** 2
    d["Rings_3"] = d["No. of rings"] ** 3
    d["Anomaly_2"] = d["Anomaly position"] ** 2

    d["V_times_airfill"] = d["V_eff_approx"] * d["air_fill_fraction"]
    d["V_times_combined"] = d["V_eff_approx"] * d["combined_leakage_index"]
    d["V_over_lambda"] = d["V_eff_approx"] / (d["Wavelength"] + 1e-12)
    d["airfill_times_rings"] = d["air_fill_fraction"] * d["No. of rings"]
    d["ratio_times_V"] = d["Ratio"] * d["V_eff_approx"]

    d.replace([np.inf, -np.inf], np.nan, inplace=True)
    return d

def train_confinement_optuna_xgb_improved(df_full,
                                          target_col="conf_loss_log",
                                          n_interp=N_INTERP,
                                          n_trials=N_TRIALS_CONF,
                                          cv_folds=CV_FOLDS,
                                          random_state=RANDOM_STATE):
   
    t0 = time.time()
    print("=== Improved XGB (Optuna) for confinement loss (log-space) ===")

    # Augment by wavelength interpolation
    df_aug = augment_by_wavelength_interpolation(df_full, n_interp)
    print(f"Augmented rows: {len(df_full)} -> {len(df_aug)}")

    # regenerate physics features (in case augmentation inserted new rows)
    df_aug = generate_features(df_aug)

    # add extra polynomial & interaction features
    df_aug = add_extra_polys_and_interactions(df_aug)

    # drop rows with missing crucial inputs
    df_aug = df_aug.dropna(subset=[target_col, "Wavelength", "Ratio", "No. of rings"]).reset_index(drop=True)
    print("After cleaning, rows:", len(df_aug))

    #  select numeric features for XGB
    exclude_cols_xgb = [
        "dispersion(y)", "non linearity(y)", "conf loss(y)",
        "real ewfd", "imag ewfd", "Aeff",
        "dispersion_log", "conf_loss_log"
    ]
    X_local_df = df_aug.drop(columns=[c for c in exclude_cols_xgb if c in df_aug.columns])
    X_local_df = X_local_df.select_dtypes(include=[np.number]).copy()
    # Fill NaN with column means (safer than dropping too many rows)
    X_local_df = X_local_df.fillna(X_local_df.mean())
    y_local = df_aug[target_col].values  # training in log-space

    print("X_local shape:", X_local_df.shape)

    # use raw X 
    X_vals = X_local_df.values

    # Train/test split 
    X_train, X_test, y_train, y_test = train_test_split(X_vals, y_local, test_size=TEST_SIZE,
                                                        random_state=random_state)
    print("Train/test sizes:", X_train.shape[0], X_test.shape[0])

    # Optuna objective (KFold CV on training fold)
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 1500, 3500),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
            "max_depth": trial.suggest_int("max_depth", 8, 15),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_loguniform("reg_alpha", 1e-8, 10.0),
            "reg_lambda": trial.suggest_loguniform("reg_lambda", 1e-3, 500.0),
            "objective": "reg:squarederror",
            "verbosity": 0,
            "random_state": random_state,
            "n_jobs": -1,
            # force CPU mode
            "tree_method": "hist"
        }

        model = XGBRegressor(**params)
        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        scores = cross_val_score(model, X_train, y_train, cv=kf, scoring="r2", n_jobs=-1)
        return float(np.nanmean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    print("Running Optuna tuning for confinement loss (this can take a while)...")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    best_params = study.best_trial.params
    print("Optuna done. Best params (raw):", best_params)

    # finalize best params 
    best_params["tree_method"] = "hist"
    best_params["verbosity"] = 0
    best_params["random_state"] = random_state
    best_params["n_jobs"] = -1
    best_params["objective"] = "reg:squarederror"

    # final training on training split
    final_xgb = XGBRegressor(**best_params)
    final_xgb.fit(X_train, y_train)

    # Predictions (log-space)
    y_pred_log = final_xgb.predict(X_test)

    # Metrics (primary: log-space)
    r2_log = r2_score(y_test, y_pred_log)
    mae_log = mean_absolute_error(y_test, y_pred_log)
    rmse_log = np.sqrt(mean_squared_error(y_test, y_pred_log))

    # Physical space diagnostic
    y_pred_phys = 10 ** (y_pred_log)
    y_test_phys = 10 ** (y_test)
    try:
        r2_phys = r2_score(y_test_phys, y_pred_phys)
    except Exception:
        r2_phys = float("nan")
    mae_phys = mean_absolute_error(y_test_phys, y_pred_phys)
    rmse_phys = np.sqrt(mean_squared_error(y_test_phys, y_pred_phys))

    print(f"Results (LOG-space): R2={r2_log:.5f}, MAE={mae_log:.5f}, RMSE={rmse_log:.5f}")
    print(f"Results (PHYS-space): R2={r2_phys:.5f} (diagnostic)")

    # Save model & params in RESULTS_DIR/conf_loss
    base = os.path.join(RESULTS_DIR, "conf_loss")
    os.makedirs(base, exist_ok=True)
    joblib.dump(final_xgb, os.path.join(base, "xgb_conf_loss_model_improved.joblib"))
    joblib.dump(best_params, os.path.join(base, "optuna_best_params_conf_loss_xgb_improved.joblib"))
    study.trials_dataframe().to_csv(os.path.join(base, "optuna_trials_conf_loss.csv"), index=False)

    # Feature importance plot (X_local_df.columns)
    feature_names = X_local_df.columns
    feat_imp = pd.DataFrame({
        "Feature": feature_names,
        "Importance": final_xgb.feature_importances_
    }).sort_values("Importance", ascending=False)
    fig = plt.figure(figsize=(10, 6))
    sns.barplot(data=feat_imp.head(25), x="Importance", y="Feature")
    plt.title("XGB Feature Importances - Confinement Loss (Improved)")
    plt.tight_layout()
    plt.savefig(os.path.join(base, "feat_imp_conf_loss_xgb_improved.png"), dpi=300)
    plt.savefig(os.path.join(base, "feat_imp_conf_loss_xgb_improved.pdf"), dpi=300)
    plt.close()

    # Actual vs Predicted (LOG-space)
    fig = plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred_log, alpha=0.6, s=20)
    lo = min(np.nanmin(y_test), np.nanmin(y_pred_log))
    hi = max(np.nanmax(y_test), np.nanmax(y_pred_log))
    if hi == lo:
        pad = 0.5
    else:
        pad = (hi - lo) * 0.02
    lims = [lo - pad, hi + pad]
    plt.plot(lims, lims, "r--")
    plt.xlim(lims); plt.ylim(lims)
    plt.xlabel("Actual conf_loss_log")
    plt.ylabel("Predicted conf_loss_log")
    plt.title("Conf Loss (LOG) - Actual vs Predicted")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(base, "actual_pred_conf_loss_log_improved.png"), dpi=300)
    plt.savefig(os.path.join(base, "actual_pred_conf_loss_log_improved.pdf"), dpi=300)
    plt.close()

    # Residuals (LOG-space)
    residuals_log = y_test - y_pred_log
    fig = plt.figure(figsize=(7,5))
    sns.histplot(residuals_log, kde=True, bins=30)
    plt.title("Residuals - Conf Loss (LOG)")
    plt.xlabel("Residual (actual - predicted) [log10]")
    plt.tight_layout()
    plt.savefig(os.path.join(base, "residuals_conf_loss_log_improved.png"), dpi=300)
    plt.savefig(os.path.join(base, "residuals_conf_loss_log_improved.pdf"), dpi=300)
    plt.close()

    # SHAP summary 
    try:
        sample_idx = np.random.choice(np.arange(X_test.shape[0]), size=min(500, X_test.shape[0]), replace=False)
        X_shap = X_test[sample_idx]
        expl = shap.TreeExplainer(final_xgb)
        shap_vals = expl.shap_values(X_shap)
        X_shap_df = pd.DataFrame(X_shap, columns=feature_names)[0:len(sample_idx)]
       
        fig = plt.figure(figsize=(10,6))
        shap.summary_plot(shap_vals, X_shap_df, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(base, "shap_conf_loss_xgb_improved.png"), dpi=300)
        plt.savefig(os.path.join(base, "shap_conf_loss_xgb_improved.pdf"), dpi=300)
        plt.close()
    except Exception as e:
        print("SHAP plotting failed:", e)

    elapsed = time.time() - t0
    results = {
        "Target": "conf_loss_log",
        "R2_log": r2_log,
        "MAE_log": mae_log,
        "RMSE_log": rmse_log,
        "R2_phys": r2_phys,
        "MAE_phys": mae_phys,
        "RMSE_phys": rmse_phys,
        "Best_Params": best_params,
        "time_seconds": elapsed
    }
    print("Finished improved confinement training in %.1f s" % elapsed)
    return results

# ----------------------------
# 8) Run the three targets
#    - Dispersion & Nonlinearity: unchanged calls (kept as in your working script)
#    - Confinement: call improved function above.
# ----------------------------
summary_results = []


conf_res = train_confinement_optuna_xgb_improved(
    df_full=df,
    target_col="conf_loss_log",
    n_interp=N_INTERP,
    n_trials=N_TRIALS_CONF,
    cv_folds=CV_FOLDS,
    random_state=RANDOM_STATE)
summary_results.append(conf_res)



summary_df = pd.DataFrame(summary_results)
summary_csv_path = os.path.join(RESULTS_DIR, "final_summary_results_merged.csv")
summary_df.to_csv(summary_csv_path, index=False)
print("\nFinal summary (model-space and physical metrics):")

cols_to_show = [c for c in ["Target", "r2_model_space", "R2_log", "r2_physical", "R2_phys", "optuna_best_value"] if c in summary_df.columns]
print(summary_df[cols_to_show].to_string(index=False))

print(f"\nAll artifacts saved in {RESULTS_DIR}")
