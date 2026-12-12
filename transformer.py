# models/transformer.py
import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Optional, Tuple
from neuralforecast import NeuralForecast
from neuralforecast.models import iTransformer
from neuralforecast.losses.pytorch import MSE

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train_multivariate_transformer(
    df_train: pd.DataFrame,
    df_val: Optional[pd.DataFrame],
    target_vars: List[str],
    copula_vars: List[str],
    horizon: int,
    input_size: int,
    hidden_size: int,
    dropout: float,
    batch_size: int,
    learning_rate: float,
    max_steps: int,
    random_seed: int,
) -> Tuple[Optional[NeuralForecast], pd.DataFrame, List[float]]:
    """Train a MULTIVARIATE iTransformer model."""
    
    all_train_vars = target_vars + copula_vars
    valid_vars = [v for v in all_train_vars if v in df_train['unique_id'].unique()]
    
    if not valid_vars:
        print(f"  ERROR: No valid variables found!")
        print(f"     Expected: {all_train_vars}")
        print(f"     Available: {df_train['unique_id'].unique()}")
        return None, pd.DataFrame(), []
    
    valid_targets = [v for v in target_vars if v in df_train['unique_id'].unique()]
    valid_copula = [v for v in copula_vars if v in df_train['unique_id'].unique()]
    
    print(f"\n  Multivariate iTransformer:")
    print(f"     Target variables: {valid_targets}")
    print(f"     Copula variables: {valid_copula}")
    print(f"     Total training variables: {len(valid_vars)}")
    
    model = iTransformer(
        h=horizon,
        input_size=input_size,
        n_series=len(valid_vars),
        hidden_size=hidden_size,
        dropout=dropout,
        batch_size=batch_size,
        learning_rate=learning_rate,
        max_steps=max_steps,
        random_seed=random_seed,
        loss=MSE(),
    )
    
    nf = NeuralForecast(models=[model], freq=1)
    
    print(f"\n{'='*50}\nTraining Multivariate iTransformer\n{'='*50}")
    print(f"  Training variables: {len(valid_vars)}")
    print(f"  Target variables: {len(valid_targets)}")
    print(f"  Horizon: {horizon}")
    print(f"  Input size: {input_size}")
    print(f"  max_steps: {max_steps}")
    
    val_size = min(horizon*2, len(df_val)//2) if df_val is not None and not df_val.empty else 0
    
    print(f"  Training...")
    nf.fit(df=df_train, val_size=val_size)
    print(f"  Training completed")
    
    train_losses = []
    try:
        if hasattr(model, 'trainer') and hasattr(model.trainer, 'callback_metrics'):
            metrics = model.trainer.callback_metrics
            for key in metrics.keys():
                if 'train_loss' in key or 'loss' in key.lower():
                    train_losses.append(float(metrics[key].item()))
                    break
    except Exception as e:
        print(f"  Warning: Could not retrieve training losses: {e}")
    
    if not valid_targets:
        print(f"  ERROR: No target variables to predict!")
        return None, pd.DataFrame(), []
    
    last_ds = df_train['ds'].max()
    futr_timestamps = np.arange(last_ds + 1, last_ds + 1 + horizon)
    
    futr_dfs = []
    for var in valid_vars:
        var_futr = pd.DataFrame({
            'ds': futr_timestamps,
            'unique_id': var
        })
        
        for col in ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos']:
            if col in df_train.columns:
                if col == 'hour_sin':
                    hour = futr_timestamps % 24
                    var_futr[col] = np.sin(2*np.pi*hour/24)
                elif col == 'hour_cos':
                    hour = futr_timestamps % 24
                    var_futr[col] = np.cos(2*np.pi*hour/24)
                elif col == 'dow_sin':
                    dow = (futr_timestamps // 24) % 7
                    var_futr[col] = np.sin(2*np.pi*dow/7)
                elif col == 'dow_cos':
                    dow = (futr_timestamps // 24) % 7
                    var_futr[col] = np.cos(2*np.pi*dow/7)
        
        futr_dfs.append(var_futr)
    
    futr_df = pd.concat(futr_dfs, ignore_index=True)
    
    print(f"  futr_df shape: {futr_df.shape}")
    print(f"  Unique IDs in futr_df: {futr_df['unique_id'].unique()}")
    print(f"  DS range: {futr_df['ds'].min()} - {futr_df['ds'].max()}")
    print(f"  Expected rows: {len(valid_vars)} variables x {horizon} timestamps = {len(valid_vars) * horizon}")
    
    print(f"  Making predictions for {len(valid_vars)} variables (including copula)...")
    preds = nf.predict(futr_df=futr_df)
    
    if 'unique_id' not in preds.columns:
        preds['unique_id'] = valid_vars[0]
    
    pred_col = next((c for c in preds.columns if c not in ['ds', 'unique_id', 'cutoff']), None)
    if pred_col:
        preds = preds.rename(columns={pred_col: 'iTransformer'})
        print(f"  Predictions generated for {len(preds['unique_id'].unique())} variables")
    
    preds_targets = preds[preds['unique_id'].isin(valid_targets)].copy() if not preds.empty else pd.DataFrame()
    
    return nf, preds_targets, train_losses

def run_transformer_pipeline(
    df_train: pd.DataFrame,
    df_val: Optional[pd.DataFrame],
    existing_columns: List[str],
    target_vars: List[str],
    horizon: int,
    input_size: int,
    hidden_size: int,
    dropout: float,
    batch_size: int,
    learning_rate: float,
    max_steps: int,
    random_seed: int,
    verbose: bool = True,
) -> Dict:
    """Run MULTIVARIATE iTransformer training."""
    
    original_vars = [v for v in target_vars if v in df_train['unique_id'].unique()]
    copula_vars = [c for c in df_train['unique_id'].unique() if c.startswith('copula_')]
    
    if verbose:
        print(f"\n  Multivariate iTransformer:")
        print(f"     Original variables (target): {original_vars}")
        print(f"     Copula variables: {copula_vars}")
        print(f"     Total series: {len(original_vars) + len(copula_vars)}")
    
    if not original_vars:
        print(f"     ERROR: No target variables found!")
        print(f"     Expected: {target_vars}")
        print(f"     Available unique_ids: {df_train['unique_id'].unique()}")
        return {'success': False}
    
    n_train = len(df_train['ds'].unique())
    horizon = min(horizon or 24, max(24, n_train // 2))
    input_size = max(horizon, min(input_size or 96, n_train // 2))
    
    model, preds, losses = train_multivariate_transformer(
        df_train=df_train,
        df_val=df_val,
        target_vars=original_vars,
        copula_vars=copula_vars,
        horizon=horizon,
        input_size=input_size,
        hidden_size=hidden_size,
        dropout=dropout,
        batch_size=batch_size,
        learning_rate=learning_rate,
        max_steps=max_steps,
        random_seed=random_seed,
    )
    
    if model is None or preds.empty:
        return {'success': False}
    
    comparison = _create_comparison(df_val, preds) if df_val is not None and not preds.empty else pd.DataFrame()
    
    return {
        'success': True,
        'predictions': preds,
        'comparison': comparison,
        'losses_history': {f'multivariate': {'train_loss': losses, 'val_loss': [], 'steps': list(range(1, len(losses)+1))}} if losses else {},
        'models': {f'multivariate': model},
        'metadata': {
            'horizon': horizon, 
            'input_size': input_size, 
            'target_vars': original_vars,
            'copula_vars': copula_vars
        }
    }

def _create_comparison(df_val: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Create comparison DataFrame between real and predicted values."""
    if predictions.empty or df_val is None or df_val.empty:
        return pd.DataFrame()
    
    pred_col = next((c for c in predictions.columns if c not in ['ds', 'unique_id']), None)
    if not pred_col:
        return pd.DataFrame()
    
    df_comp = df_val.merge(
        predictions[['ds', 'unique_id', pred_col]],
        on=['ds', 'unique_id'],
        how='inner'
    )
    if df_comp.empty:
        return pd.DataFrame()
    
    df_comp = df_comp.rename(columns={'y': 'real', pred_col: 'prediction'})
    return df_comp.sort_values(['unique_id', 'ds']).reset_index(drop=True)