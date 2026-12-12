# evaluation/metrics.py
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict, Optional

def calculate_metrics(df_comparison: pd.DataFrame, 
                      scalers: Optional[Dict] = None) -> Dict:
    """Calculate metrics per variable."""
    if df_comparison is None or df_comparison.empty:
        return {}
    
    metrics = {}
    epsilon = 1e-6
    
    for var in df_comparison['unique_id'].unique():
        d = df_comparison[df_comparison['unique_id'] == var]
        real = d['real'].values
        pred = d['prediction'].values
        
        if scalers and var in scalers and scalers[var] is not None:
            real = scalers[var].inverse_transform(real.reshape(-1, 1)).ravel()
            pred = scalers[var].inverse_transform(pred.reshape(-1, 1)).ravel()
        
        mae = np.mean(np.abs(real - pred))
        rmse = np.sqrt(np.mean((real - pred) ** 2))
        r2 = r2_score(real, pred) if np.var(real) > 0 else np.nan
        smape = np.mean(200 * np.abs(pred - real) / (np.abs(real) + np.abs(pred) + epsilon))
        
        metrics[var] = {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'SMAPE': smape, 'n_samples': len(real)}
    
    if metrics:
        print("\n" + "="*70)
        print("METRICS PER VARIABLE")
        print("="*70)
        df_metrics = pd.DataFrame([
            {'Variable': v, 'MAE': m['MAE'], 'RMSE': m['RMSE'], 'R2': m['R2'], 'SMAPE(%)': m['SMAPE']}
            for v, m in metrics.items()
        ])
        print(df_metrics.to_string(index=False))
    
    return metrics

def get_avg_metrics(metrics: Dict) -> Dict:
    """Get average metrics across variables."""
    if not metrics:
        return {}
    return {
        'MAE': np.mean([m['MAE'] for m in metrics.values()]),
        'RMSE': np.mean([m['RMSE'] for m in metrics.values()]),
        'R2': np.mean([m['R2'] for m in metrics.values() if not np.isnan(m['R2'])]),
        'SMAPE': np.mean([m['SMAPE'] for m in metrics.values()]),
    }