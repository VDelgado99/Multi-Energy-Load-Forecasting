# data/prepare.py
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, List

def prepare_data(
    dataset_name: str = "germany",
    input_vars: List[str] = None,
    output_vars: List[str] = None,
    normalize: bool = True,
    split_ratios: tuple = (0.6, 0.2, 0.2)
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str], Dict]:
    """Load and prepare data with train/val/test split."""
    all_vars = (input_vars or []) + (output_vars or [])
    if not all_vars:
        raise ValueError("No variables specified")
    
    df = pd.read_csv('mergedData.csv')
    df.columns = df.columns.str.strip()
    df = df.loc[:, ~df.columns.duplicated()]
    
    valid_vars = [v for v in all_vars if v in df.columns]
    if not valid_vars:
        raise ValueError("No valid variables found in CSV")
    
    ds = pd.to_datetime(df['timestamp']) if 'timestamp' in df.columns else pd.Series(range(len(df)))
    df_sel = df[valid_vars].copy().dropna().reset_index(drop=True)
    ds_use = ds.iloc[df_sel.index].reset_index(drop=True)
    
    tmp = df_sel.copy()
    tmp['ds'] = ds_use
    tmp = tmp.sort_values('ds').reset_index(drop=True)
    
    n = len(tmp)
    n_train = int(split_ratios[0] * n)
    n_val = int(split_ratios[1] * n)
    
    df_train = tmp.iloc[:n_train].copy()
    df_val = tmp.iloc[n_train:n_train + n_val].copy()
    df_test = tmp.iloc[n_train + n_val:].copy()
    
    scalers = {}
    train_scaled, val_scaled, test_scaled = [], [], []
    
    for var in valid_vars:
        if normalize:
            sc = StandardScaler()
            train_scaled.append(sc.fit_transform(df_train[[var]]).ravel())
            val_scaled.append(sc.transform(df_val[[var]]).ravel())
            test_scaled.append(sc.transform(df_test[[var]]).ravel())
            scalers[var] = sc
        else:
            train_scaled.append(df_train[var].values)
            val_scaled.append(df_val[var].values)
            test_scaled.append(df_test[var].values)
            scalers[var] = None
    
    def build_df(data_dict, start_idx):
        df_out = pd.DataFrame(data_dict)
        df_out['ds'] = range(start_idx, start_idx + len(df_out))
        df_out['hour_sin'] = np.sin(2 * np.pi * (df_out.index % 24) / 24)
        df_out['hour_cos'] = np.cos(2 * np.pi * (df_out.index % 24) / 24)
        df_out['dow_sin'] = np.sin(2 * np.pi * ((df_out.index // 24) % 7) / 7)
        df_out['dow_cos'] = np.cos(2 * np.pi * ((df_out.index // 24) % 7) / 7)
        return df_out
    
    train_dict = {var: train_scaled[i] for i, var in enumerate(valid_vars)}
    val_dict = {var: val_scaled[i] for i, var in enumerate(valid_vars)}
    test_dict = {var: test_scaled[i] for i, var in enumerate(valid_vars)}
    
    df_train_out = build_df(train_dict, 0)
    df_val_out = build_df(val_dict, len(df_train))
    df_test_out = build_df(test_dict, len(df_train) + len(df_val))
    
    print(f"\nData split: Train={len(df_train_out)} ({split_ratios[0]*100:.0f}%), "
          f"Val={len(df_val_out)} ({split_ratios[1]*100:.0f}%), "
          f"Test={len(df_test_out)} ({split_ratios[2]*100:.0f}%)")
    
    return df_train_out, df_val_out, df_test_out, valid_vars, scalers

def to_long_format(df_wide: pd.DataFrame, feature_cols: List[str], 
                   output_vars: List[str], start_ds: int = 0) -> pd.DataFrame:
    """Convert wide format to long format for NeuralForecast."""
    if df_wide.empty:
        return pd.DataFrame()
    
    features = df_wide[feature_cols].copy()
    features['ds'] = range(start_ds, start_ds + len(features))
    
    df_long = pd.DataFrame()
    for var in output_vars:
        if var not in df_wide.columns:
            continue
        var_df = features.copy()
        var_df['unique_id'] = var
        var_df['y'] = df_wide[var].values
        df_long = pd.concat([df_long, var_df], ignore_index=True)
    
    return df_long