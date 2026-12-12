# utils/save_utils.py
import pandas as pd
from datetime import datetime
import json
import os
import sys
import codecs

def create_experiment_folder(config) -> str:
    """Create experiment folder with name: copula_type_strength_date"""
    date_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    if config.use_copula_features:
        copula_label = f"features_{config.copula_feature_type}"
    else:
        copula_label = "no_copula"
    
    folder_name = f"{copula_label}_{date_str}"
    os.makedirs(folder_name, exist_ok=True)
    return folder_name

def save_predictions_wide(df_comparison: pd.DataFrame, dataset_name: str, 
                          folder: str, suffix: str = ""):
    """Save predictions in wide format."""
    if df_comparison is None or df_comparison.empty:
        return
    
    df_wide = df_comparison.pivot(index='ds', columns='unique_id', values=['real', 'prediction']).reset_index()
    df_wide.columns = ['ds'] + [f"{c[0]}_{c[1]}" for c in df_wide.columns[1:]]
    
    filename = os.path.join(folder, f"predictions_wide_{dataset_name}{suffix}.csv")
    df_wide.to_csv(filename, index=False)
    print(f"Saved: {filename}")

def save_metadata(config, metrics: dict, dataset_name: str, folder: str, 
                  save_path: str = 'experiments.csv'):
    """Save experiment metadata."""
    if config.use_copula_features:
        copula_mode = f"before_transformer_{config.copula_feature_type}"
    else:
        copula_mode = "no_copula"
    
    record = {
        'timestamp': datetime.now().isoformat(),
        'dataset': dataset_name,
        'copula_mode': copula_mode,
        'copula_type': config.copula_feature_type if config.use_copula_features else config.copula_type,
        'copula_applied': config.use_copula_features,
        'hyperparams': json.dumps(config.to_dict()),
        'metrics': json.dumps(metrics),
        'experiment_folder': folder
    }
    
    exp_path = os.path.join(folder, save_path)
    df_exp = pd.DataFrame([record])
    
    try:
        existing = pd.read_csv(save_path)
        df_exp_all = pd.concat([existing, df_exp], ignore_index=True)
        df_exp_all.to_csv(save_path, index=False)
    except FileNotFoundError:
        df_exp.to_csv(save_path, index=False)
    
    df_exp.to_csv(exp_path, index=False)
    print(f"Metadata saved to {exp_path} and {save_path}")
    print(f"   Copula mode: {copula_mode}")

class Tee:
    """Class to duplicate output to both terminal and file."""
    def __init__(self, filename, mode='w', encoding='utf-8'):
        self.filename = filename
        self.encoding = encoding
        self.file = codecs.open(filename, mode, encoding=encoding)
        self.stdout = sys.stdout
        sys.stdout = self
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        self.close()
    
    def write(self, message):
        self.stdout.write(message)
        self.file.write(message)
        self.file.flush()
    
    def flush(self):
        self.stdout.flush()
        self.file.flush()
    
    def close(self):
        if hasattr(self, 'file') and self.file:
            self.file.close()
        if hasattr(self, 'stdout'):
            sys.stdout = self.stdout

def capture_terminal_output(folder: str, filename: str = "terminal_output.log"):
    """Create a Tee object to capture terminal output."""
    log_path = os.path.join(folder, filename)
    return Tee(log_path)