import os
import time
import math
import joblib
import warnings
import random
from functools import partial

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.feature_selection import SelectFromModel

import shap
import optuna
from xgboost import XGBRegressor
import xgboost as xgb

warnings.filterwarnings("ignore")


# Settings

RANDOM_STATE = 42
N_TRIALS = 800            # Optuna trials for confinement
N_INTERP = 8               # interpolation density for augmentation
CV_FOLDS = 5
TEST_SIZE = 0.20
RESULTS_DIR = "results_xgb_optuna_final_with_fs_hardstrat"
os.makedirs(RESULTS_DIR, exist_ok=True)

DATA_PATH = "FINAL PCF DATASET.xlsx"  

# Feature selection specifics for confinement loss
FS_TOP_K = 100   # keep top K features by XGB importance


ENSEMBLE_TOP_K = 3  # top-3 Optuna trials ensemble / stacking

# Hard stratification parameters 
HARDSTRAT_TOLERANCE = 0.05   #
HARDSTRAT_N_BINS = 20
HARDSTRAT_MAX_ATTEMPTS = 800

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


# Utility: GPU detection for XGBoost

def xgb_gpu_available():
    try:
        return xgb.core._has_cuda_support()
    except Exception:
        return False

GPU = xgb_gpu_available()
print("XGBoost GPU available:", GPU)


# Load and validate dataset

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


# Dispersion: signed-log transform
def signed_log(arr):
    a = np.array(arr, dtype=float)
    return np.sign(a) * np.log10(np.maximum(np.abs(a), 1e-12))
df["dispersion_signed_log"] = signed_log(df["dispersion(y)"])

# design group id for group splitting
def make_design_group_id(df_in):
    tup = df_in[["Ratio", "Shape", "No. of rings", "Anomaly position"]].fillna(-999).astype(str).agg("_".join, axis=1)
    return pd.factorize(tup)[0]
df["design_group"] = make_design_group_id(df)


# Augmentation (wavelength interpolation)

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

print("Augmenting dataset by wavelength interpolation (density =", N_INTERP, ") ...")
df_aug = augment_by_wavelength_interpolation(df, n_interp=N_INTERP)
df_aug = generate_features(df_aug)  # regenerate features for interpolated rows
df_aug["design_group"] = make_design_group_id(df_aug)
print(f"Rows: original={len(df)} augmented={len(df_aug)}")

# 6) Prepare numeric feature matrix 

exclude_cols = [
    "dispersion(y)", "dispersion_signed_log",
    "non linearity(y)", "conf loss(y)", "conf_loss_log",
    "design_group"
]
X_all = df_aug.select_dtypes(include=[np.number]).drop(columns=[c for c in exclude_cols if c in df_aug.columns], errors="ignore")
feature_names = X_all.columns.tolist()

# targets 
y_disp_signed = df_aug["dispersion_signed_log"].values
y_disp_phys = df_aug["dispersion(y)"].values
y_nonlin = df_aug["non linearity(y)"].values
y_conf_log = df_aug["conf_loss_log"].values
y_conf_phys = df_aug["conf loss(y)"].values
groups = df_aug["design_group"].values

# helper to prepare data per target

def prepare_target_data(X_df, y_arr, groups_arr):
    mask = (~np.isnan(X_df).any(axis=1)) & (~np.isnan(y_arr))
    Xc = X_df.loc[mask]
    yc = y_arr[mask]
    gc = groups_arr[mask]
    return Xc, yc, gc


# Hard stratified group split 

def hard_stratified_group_split(X_df, y_log, groups_arr, test_size=TEST_SIZE,
                                n_bins=HARDSTRAT_N_BINS, tolerance=HARDSTRAT_TOLERANCE,
                                max_attempts=HARDSTRAT_MAX_ATTEMPTS, random_state=RANDOM_STATE):
  
    np.random.seed(random_state)
    random.seed(random_state)

    X_df = X_df.reset_index(drop=True)
    y_log = np.array(y_log).reshape(-1)
    groups_arr = np.array(groups_arr)

    # Map each group to indices

    unique_groups, group_inverse = np.unique(groups_arr, return_inverse=True)
    n_total_rows = len(X_df)
    desired_test_rows = int(math.ceil(test_size * n_total_rows))

    # Precompute group to row indices

    group_to_idx = {g: np.where(groups_arr == g)[0].tolist() for g in unique_groups}
    group_row_counts = {g: len(idxs) for g, idxs in group_to_idx.items()}

    # Bin thresholds on y_log at the row level 
    
    try:
        eps = 1e-12
        bins = np.quantile(y_log + eps * np.arange(len(y_log)), np.linspace(0, 1, n_bins + 1))
        bins[0] = -np.inf
        bins[-1] = np.inf
    except Exception:
        # fallback: uniform bins
        mn, mx = np.nanmin(y_log), np.nanmax(y_log)
        bins = np.linspace(mn - 1e-9, mx + 1e-9, n_bins + 1)
        bins[0] = -np.inf
        bins[-1] = np.inf

    row_bin_labels = np.digitize(y_log, bins) - 1  

    # precompute for groups: for each group, the counts per bin

    group_bin_counts = {}
    for g in unique_groups:
        idxs = group_to_idx[g]
        lbls = row_bin_labels[idxs]
        counts = np.bincount(lbls, minlength=n_bins)
        group_bin_counts[g] = counts

    # desired full dataset bin frequencies (row fraction)

    full_bin_counts = np.bincount(row_bin_labels, minlength=n_bins)
    full_bin_frac = full_bin_counts / float(n_total_rows)


    group_list = list(unique_groups)
    attempt = 0
    while attempt < max_attempts:
        attempt += 1
        # shuffle groups
        random.shuffle(group_list)
        test_groups = []
        acc_rows = 0
        acc_bin_counts = np.zeros(n_bins, dtype=int)
       
        for g in group_list:
            if acc_rows >= desired_test_rows:
                break
            test_groups.append(g)
            acc_rows += group_row_counts[g]
            acc_bin_counts += group_bin_counts[g]

        if acc_rows == 0:
            continue

        test_bin_frac = acc_bin_counts / float(acc_rows)
      
        bin_diff = np.abs(test_bin_frac - full_bin_frac)
       
        if np.all(bin_diff <= tolerance):
           
            test_idxs = []
            for g in test_groups:
                test_idxs.extend(group_to_idx[g])
            test_idxs = sorted(test_idxs)
            train_idxs = [i for i in range(n_total_rows) if i not in test_idxs]
            
            if len(test_idxs) < 2 or len(train_idxs) < 2:
                
                continue
           
            print(f"[hard_stratified_group_split] Found valid split on attempt {attempt} (test_rows={len(test_idxs)})")
            return np.array(train_idxs, dtype=int), np.array(test_idxs, dtype=int)

    
    print(f"[hard_stratified_group_split] WARNING: could not find split within {max_attempts} attempts; falling back to GroupKFold-like group shuffle.")
   
    sorted_groups = sorted(unique_groups)
    acc = 0
    test_groups = []
    for g in sorted_groups:
        if acc >= desired_test_rows:
            break
        test_groups.append(g)
        acc += group_row_counts[g]
    test_idxs = []
    for g in test_groups:
        test_idxs.extend(group_to_idx[g])
    test_idxs = sorted(test_idxs)
    train_idxs = [i for i in range(n_total_rows) if i not in test_idxs]
    return np.array(train_idxs, dtype=int), np.array(test_idxs, dtype=int)



# run function for dispersion & nonlinearity

def run_xgb_single_target(X_df, y_array, groups_array, target_name, transform="raw",
                          n_trials_local=80, cv_folds_local=CV_FOLDS):
    print(f"\n--- TRAINING {target_name} ({transform}) ---")
    Xc_df, yc, gc = prepare_target_data(X_df, y_array, groups_array)
    print("usable rows:", len(yc))

   
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(Xc_df, yc, gc))
    X_train_df = Xc_df.iloc[train_idx].reset_index(drop=True)
    X_test_df = Xc_df.iloc[test_idx].reset_index(drop=True)
    y_train = yc[train_idx]
    y_test = yc[test_idx]
    groups_train = gc[train_idx]

    # scale
    X_scaler = StandardScaler()
    X_train = X_scaler.fit_transform(X_train_df)
    X_test = X_scaler.transform(X_test_df)

    y_scaler = StandardScaler()
    y_train_s = y_scaler.fit_transform(y_train.reshape(-1,1)).ravel()

    # Optuna objective (GroupKFold)
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 2000),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 16),
            "subsample": trial.suggest_float("subsample", 0.4, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-6, 100.0, log=True),
            "objective": "reg:squarederror",
            "verbosity": 0,
            "random_state": RANDOM_STATE,
            "n_jobs": -1
        }
        if GPU:
            params["tree_method"] = "gpu_hist"; params["predictor"] = "gpu_predictor"
        else:
            params["tree_method"] = "hist"

        model = XGBRegressor(**params)
        gkf = GroupKFold(n_splits=min(cv_folds_local, max(2, len(np.unique(groups_train)))))
        try:
            scores = cross_val_score(model, X_train, y_train_s, cv=gkf, groups=groups_train, scoring="r2", n_jobs=-1)
            return float(np.nanmean(scores))
        except Exception:
            return -100.0

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    print(f"[{target_name}] Optimizing ({n_trials_local} trials)...")
    study.optimize(objective, n_trials=n_trials_local, show_progress_bar=True)
    best_params = study.best_params

    # finalize params
    if GPU:
        best_params["tree_method"] = "gpu_hist"; best_params["predictor"] = "gpu_predictor"
    else:
        best_params["tree_method"] = "hist"
    best_params["objective"] = "reg:squarederror"
    best_params["random_state"] = RANDOM_STATE
    best_params["verbosity"] = 0
    best_params["n_jobs"] = -1

    # fit final model on train (model-space)
    model = XGBRegressor(**best_params)
    model.fit(X_train, y_train_s, eval_set=[(X_train, y_train_s)], early_stopping_rounds=100, verbose=False)

    # predict (model-space)
    y_pred_s = model.predict(X_test)
    y_pred_model_space = y_scaler.inverse_transform(y_pred_s.reshape(-1,1)).ravel()
    y_test_model_space = y_test  # provided in model-space

    # model-space metrics
    r2_model = r2_score(y_test_model_space, y_pred_model_space)
    mae_model = mean_absolute_error(y_test_model_space, y_pred_model_space)
    rmse_model = math.sqrt(mean_squared_error(y_test_model_space, y_pred_model_space))

    # convert to physical-space
    if transform == "signed_log":
        def inv_signed_log(arr):
            return np.sign(arr) * (10.0 ** (np.abs(arr)))
        y_pred_phys = inv_signed_log(y_pred_model_space)
        y_test_phys = inv_signed_log(y_test_model_space)
    elif transform == "log10":
        y_pred_phys = 10.0 ** (y_pred_model_space)
        y_test_phys = 10.0 ** (y_test_model_space)
    else:
        y_pred_phys = y_pred_model_space
        y_test_phys = y_test_model_space

    mask_phys = np.isfinite(y_pred_phys) & np.isfinite(y_test_phys)
    if mask_phys.sum() > 2:
        r2_phys = r2_score(y_test_phys[mask_phys], y_pred_phys[mask_phys])
        mae_phys = mean_absolute_error(y_test_phys[mask_phys], y_pred_phys[mask_phys])
        rmse_phys = math.sqrt(mean_squared_error(y_test_phys[mask_phys], y_pred_phys[mask_phys]))
    else:
        r2_phys = float("nan"); mae_phys = float("nan"); rmse_phys = float("nan")

    # Save artifacts
    base = os.path.join(RESULTS_DIR, target_name.replace(" ", "_"))
    os.makedirs(base, exist_ok=True)
    joblib.dump(model, os.path.join(base, "xgb_model.joblib"))
    joblib.dump(X_scaler, os.path.join(base, "X_scaler.joblib"))
    joblib.dump(y_scaler, os.path.join(base, "y_scaler.joblib"))
    study.trials_dataframe().to_csv(os.path.join(base, "optuna_trials.csv"), index=False)
    joblib.dump(best_params, os.path.join(base, "optuna_best_params.joblib"))

    # Plots 
    fig, ax = plt.subplots(figsize=(6,6))
    if transform == "log10":
        ax.scatter(y_test_model_space, y_pred_model_space, s=18, alpha=0.8)
        mn = np.nanmin([np.nanmin(y_test_model_space), np.nanmin(y_pred_model_space)])
        mx = np.nanmax([np.nanmax(y_test_model_space), np.nanmax(y_pred_model_space)])
        ax.plot([mn,mx], [mn,mx], 'k--', linewidth=0.9)
        ax.set_xlabel("Actual (log10)")
        ax.set_ylabel("Predicted (log10)")
        ax.set_title(f"{target_name} - Actual vs Predicted (log10)")
    elif transform == "signed_log":
        def inv_signed_log(arr):
            return np.sign(arr) * (10.0 ** (np.abs(arr)))
        y_pred_phys_plot = inv_signed_log(y_pred_model_space)
        y_test_phys_plot = inv_signed_log(y_test_model_space)
        ax.scatter(y_test_phys_plot, y_pred_phys_plot, s=18, alpha=0.8)
        mn = np.nanmin([np.nanmin(y_test_phys_plot), np.nanmin(y_pred_phys_plot)])
        mx = np.nanmax([np.nanmax(y_test_phys_plot), np.nanmax(y_pred_phys_plot)])
        ax.plot([mn,mx], [mn,mx], 'k--', linewidth=0.9)
        ax.set_xscale("symlog", linthresh=1e-12)
        ax.set_yscale("symlog", linthresh=1e-12)
        ax.set_xlabel("Actual (physical)")
        ax.set_ylabel("Predicted (physical)")
        ax.set_title(f"{target_name} - Actual vs Predicted (physical)")
    else:
        ax.scatter(y_test_phys, y_pred_phys, s=18, alpha=0.8)
        mn = np.nanmin([np.nanmin(y_test_phys), np.nanmin(y_pred_phys)])
        mx = np.nanmax([np.nanmax(y_test_phys), np.nanmax(y_pred_phys)])
        ax.plot([mn,mx], [mn,mx], 'k--', linewidth=0.9)
        ax.set_xlabel("Actual (physical)")
        ax.set_ylabel("Predicted (physical)")
        ax.set_title(f"{target_name} - Actual vs Predicted (physical)")

    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(os.path.join(base, f"actual_vs_pred_{target_name}.png"))
    plt.savefig(os.path.join(base, f"actual_vs_pred_{target_name}.pdf"))
    plt.close(fig)

    # Residuals (physical)
    fig, ax = plt.subplots(figsize=(6,4))
    resid_phys = (y_test_phys - y_pred_phys)
    if mask_phys.sum() > 0:
        sns.histplot(resid_phys[mask_phys], kde=True, ax=ax, bins=30)
    ax.set_title(f"{target_name} Residuals (physical)")
    ax.set_xlabel("Actual - Predicted")
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(os.path.join(base, f"residuals_{target_name}.png"))
    plt.savefig(os.path.join(base, f"residuals_{target_name}.pdf"))
    plt.close(fig)

    # SHAP summary
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        fig = plt.figure(figsize=(7,6))
        shap.summary_plot(shap_values, X_test, feature_names=X_test_df.columns.tolist(), show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(base, f"shap_summary_{target_name}.png"))
        plt.savefig(os.path.join(base, f"shap_summary_{target_name}.pdf"))
        plt.close(fig)
    except Exception as e:
        print("SHAP failed:", e)

    return {
        "Target": target_name,
        "n_train": len(y_train),
        "n_test": len(y_test),
        "r2_model_space": float(r2_model),
        "mae_model_space": float(mae_model),
        "rmse_model_space": float(rmse_model),
        "r2_physical": float(r2_phys),
        "mae_physical": float(r2_phys) if 'r2_phys' in locals() else float("nan"),
        "rmse_physical": float(rmse_model) if 'rmse_model' in locals() else float("nan"),
        "optuna_best_value": float(study.best_value) if 'study' in locals() else float("nan"),
        "best_params": best_params if 'best_params' in locals() else {}
    }


# Run the targets

summary_results = []

# Dispersion (signed-log training, evaluate physical)
disp_res = run_xgb_single_target(
    X_all, df_aug["dispersion_signed_log"].values, df_aug["design_group"].values,
    target_name="dispersion", transform="signed_log", n_trials_local=400, cv_folds_local=CV_FOLDS)
summary_results.append(disp_res)

# Nonlinearity (raw)
non_res = run_xgb_single_target(
    X_all, df_aug["non linearity(y)"].values, df_aug["design_group"].values,
    target_name="nonlinearity", transform="raw", n_trials_local=400, cv_folds_local=CV_FOLDS)
summary_results.append(non_res)


# ----------------------------
# 10) Save summary
# ----------------------------
summary_df = pd.DataFrame(summary_results)
summary_df.to_csv(os.path.join(RESULTS_DIR, "final_summary_results.csv"), index=False)
print("\nFinal summary (model-space and physical metrics):")
print(summary_df[["Target", "r2_model_space", "r2_physical", "optuna_best_value"]])

print(f"\nAll artifacts saved in {RESULTS_DIR}")

# End of script
