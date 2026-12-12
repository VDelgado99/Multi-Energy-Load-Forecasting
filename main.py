# main.py
import sys
import io
import os

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import torch
import numpy as np
import random
import pandas as pd
from typing import Dict
import json

from config import Config
from prepare import prepare_data, to_long_format
from transformer import run_transformer_pipeline
from copula_feature import prepare_copula_as_series
from metrics import calculate_metrics, get_avg_metrics
from plots import plot_comparison, plot_losses
from save_utils import (
    create_experiment_folder, save_predictions_wide, 
    save_metadata, capture_terminal_output
)

def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

def run_pipeline(config: Config) -> Dict:
    """Main pipeline execution - COPULA BEFORE TRANSFORMER."""
    
    experiment_folder = create_experiment_folder(config)
    print(f"Experiment folder: {experiment_folder}")
    
    tee = capture_terminal_output(experiment_folder)
    
    try:
        print("="*70)
        print(f"STARTING PIPELINE - {config.dataset.upper()}")
        print("="*70)
        print(f"Experiment: {experiment_folder}")
        print(f"Mode: COPULA BEFORE TRANSFORMER (copula features as series)")
        print(f"Copula type: {config.copula_feature_type}")
        print(f"Output variables: {config.output_vars}")
        print("="*70 + "\n")
        
        with open(os.path.join(experiment_folder, 'config.json'), 'w') as f:
            json.dump(config.to_dict(), f, indent=2)
        
        set_seed(config.random_seed)
        print(f"Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}\n")
        
        # 1. Prepare data
        print("1. Preparing data...")
        df_train, df_val, df_test, valid_vars, scalers = prepare_data(
            dataset_name=config.dataset,
            input_vars=config.input_vars,
            output_vars=config.output_vars,
            normalize=config.normalize_data,
            split_ratios=config.split_ratios
        )
        
        feature_cols = [c for c in df_train.columns if c not in config.output_vars + ['ds']]
        
        df_train_long = to_long_format(df_train, feature_cols, config.output_vars, 0)
        df_val_long = to_long_format(df_val, feature_cols, config.output_vars, len(df_train))
        df_test_long = to_long_format(df_test, feature_cols, config.output_vars, len(df_train) + len(df_val))
        
        print(f"  Training: {len(df_train_long)} rows")
        print(f"  Validation: {len(df_val_long)} rows")
        print(f"  Test: {len(df_test_long)} rows")
        
        # 2. Extract copula features as series
        print("\n2. Extracting copula features as SERIES for multivariate iTransformer...")
        print(f"   Copula type: {config.copula_feature_type}")
        
        df_train_copula, df_val_copula, df_test_copula, extractor = prepare_copula_as_series(
            df_train_long=df_train_long,
            df_val_long=df_val_long,
            df_test_long=df_test_long,
            output_vars=config.output_vars,
            copula_type=config.copula_feature_type
        )
        
        copula_series = [uid for uid in df_train_copula['unique_id'].unique() if uid.startswith('copula_')]
        
        # 3. Train multivariate iTransformer with copula features
        print("\n3. Training MULTIVARIATE iTransformer with copula features...")
        
        result_train = run_transformer_pipeline(
            df_train=df_train_copula,
            df_val=None,
            existing_columns=valid_vars,
            target_vars=config.output_vars,
            horizon=config.horizon,
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            dropout=config.dropout,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            max_steps=config.max_steps,
            random_seed=config.random_seed,
            verbose=True
        )
        
        if not result_train.get('success', False):
            return {'success': False}
        
        # 4. Validation predictions
        print("\n4. Validation predictions...")
        result_val = run_transformer_pipeline(
            df_train=df_train_copula,
            df_val=df_val_copula,
            existing_columns=valid_vars,
            target_vars=config.output_vars,
            horizon=config.horizon,
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            dropout=config.dropout,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            max_steps=config.max_steps,
            random_seed=config.random_seed,
            verbose=True
        )
        
        df_val_pred = result_val['predictions'].copy()
        pred_col_val = next((c for c in df_val_pred.columns if c not in ['ds', 'unique_id']), 'iTransformer')
        
        # 5. Test predictions (with copula)
        print("\n5. Test predictions (with copula features)...")
        df_train_full = pd.concat([df_train_copula, df_val_copula], ignore_index=True)
        
        result_test = run_transformer_pipeline(
            df_train=df_train_full,
            df_val=df_test_copula,
            existing_columns=valid_vars,
            target_vars=config.output_vars,
            horizon=config.horizon,
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            dropout=config.dropout,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            max_steps=config.max_steps,
            random_seed=config.random_seed,
            verbose=False
        )
        
        df_test_pred = result_test['predictions'].copy()
        pred_col_test = next((c for c in df_test_pred.columns if c not in ['ds', 'unique_id']), 'iTransformer')
        
        # 6. Baseline (without copula)
        print("\n6. Running baseline (without copula features)...")
        
        result_test_baseline = run_transformer_pipeline(
            df_train=pd.concat([df_train_long, df_val_long], ignore_index=True),
            df_val=df_test_long,
            existing_columns=valid_vars,
            target_vars=config.output_vars,
            horizon=config.horizon,
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            dropout=config.dropout,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            max_steps=config.max_steps,
            random_seed=config.random_seed,
            verbose=False
        )
        
        df_test_baseline = result_test_baseline['predictions'].copy()
        pred_col_base = next((c for c in df_test_baseline.columns if c not in ['ds', 'unique_id']), 'iTransformer')
        
        # 7. Create comparison DataFrames
        def create_comparison(df_pred, df_actual):
            pred_col_comp = next((c for c in df_pred.columns if c not in ['ds', 'unique_id']), None)
            if not pred_col_comp:
                return pd.DataFrame()
            
            df_comp = df_actual.merge(
                df_pred[['ds', 'unique_id', pred_col_comp]],
                on=['ds', 'unique_id'],
                how='inner'
            )
            if df_comp.empty:
                return pd.DataFrame()
            return df_comp.rename(columns={'y': 'real', pred_col_comp: 'prediction'}).sort_values(['unique_id', 'ds']).reset_index(drop=True)
        
        comp_val = create_comparison(df_val_pred, df_val_copula)
        comp_test = create_comparison(df_test_pred, df_test_copula)
        comp_test_baseline = create_comparison(df_test_baseline, df_test_long)
        
        # 8. Evaluate
        print("\n7. Evaluating...")
        metrics_val = calculate_metrics(comp_val, scalers)
        metrics_test = calculate_metrics(comp_test, scalers)
        metrics_baseline = calculate_metrics(comp_test_baseline, scalers)
        
        # 9. Generate plots
        print("\n8. Generating plots...")
        plot_comparison(
            df_corrected=comp_test,
            df_baseline=comp_test_baseline,
            scalers=scalers,
            filename=os.path.join(experiment_folder, f"evaluation_{config.dataset}_test.png")
        )
        
        if result_train.get('losses_history'):
            plot_losses(
                result_train['losses_history'],
                filename=os.path.join(experiment_folder, "losses_plot.png")
            )
        
        # 10. Save outputs
        print("\n9. Saving outputs...")
        save_predictions_wide(comp_val, config.dataset, experiment_folder, "_val")
        save_predictions_wide(comp_test, config.dataset, experiment_folder, "_test")
        save_predictions_wide(comp_test_baseline, config.dataset, experiment_folder, "_test_baseline")
        
        metrics_df = pd.DataFrame([
            {'variable': var, **m} for var, m in metrics_test.items()
        ])
        metrics_df.to_csv(os.path.join(experiment_folder, 'metrics.csv'), index=False)
        
        # 11. Final summary
        print("\n" + "="*70)
        print("FINAL SUMMARY")
        print("="*70)
        
        print(f"\nMode: COPULA BEFORE TRANSFORMER")
        print(f"Copula type: {config.copula_feature_type}")
        print(f"Copula features added: {len(copula_series)}")
        
        if copula_series:
            print(f"\nCopula features generated:")
            for col in copula_series[:10]:
                print(f"  - {col}")
            if len(copula_series) > 10:
                print(f"  ... and {len(copula_series) - 10} more")
        
        print("\nTEST METRICS:")
        print("-" * 70)
        print(f"{'Variable':<20} {'Baseline MAE':<15} {'Copula MAE':<15} {'Improvement':<15}")
        print("-" * 70)
        
        for var in config.output_vars:
            m_base = metrics_baseline.get(var, {})
            m_test = metrics_test.get(var, {})
            mae_base = m_base.get('MAE', np.nan)
            mae_test = m_test.get('MAE', np.nan)
            
            if not np.isnan(mae_base) and not np.isnan(mae_test) and mae_base > 0:
                improvement = (mae_base - mae_test) / mae_base * 100
                print(f"{var:<20} {mae_base:<15.4f} {mae_test:<15.4f} {improvement:>+14.1f}%")
            else:
                print(f"{var:<20} {mae_base if not np.isnan(mae_base) else 'N/A':<15} {mae_test if not np.isnan(mae_test) else 'N/A':<15} {'N/A':<15}")
        
        print("-" * 70)
        
        avg_base = get_avg_metrics(metrics_baseline)
        avg_test = get_avg_metrics(metrics_test)
        if avg_base and avg_test and avg_base.get('MAE', 0) > 0:
            imp = (avg_base['MAE'] - avg_test['MAE']) / avg_base['MAE'] * 100
            print(f"{'AVERAGE':<20} {avg_base['MAE']:<15.4f} {avg_test['MAE']:<15.4f} {imp:>+14.1f}%")
        
        if extractor is not None:
            print("\n" + "-" * 70)
            print("Copula Feature Extractor Info:")
            
            if hasattr(extractor, 'tau_matrix') and extractor.tau_matrix is not None:
                print(f"  Kendall's tau matrix ({len(config.output_vars)}x{len(config.output_vars)}):")
                for i in range(len(config.output_vars)):
                    for j in range(i+1, len(config.output_vars)):
                        tau = extractor.tau_matrix[i, j]
                        print(f"    {config.output_vars[i]} <-> {config.output_vars[j]}: tau={tau:.4f}")
            
            if hasattr(extractor, 'theta_matrix') and extractor.theta_matrix is not None:
                print(f"\n  theta parameters:")
                for i in range(len(config.output_vars)):
                    for j in range(i+1, len(config.output_vars)):
                        theta = extractor.theta_matrix[i, j]
                        print(f"    {config.output_vars[i]} <-> {config.output_vars[j]}: theta={theta:.4f}")
        
        save_metadata(config, metrics_test, config.dataset, experiment_folder)
        
        print("\n" + "="*70)
        print(f"PIPELINE COMPLETED - Results saved to: {experiment_folder}")
        print("="*70)
        
        return {
            'success': True,
            'experiment_folder': experiment_folder,
            'metrics_val': metrics_val,
            'metrics_baseline': metrics_baseline,
            'metrics_test': metrics_test,
            'comparison_val': comp_val,
            'comparison_baseline': comp_test_baseline,
            'comparison_test': comp_test,
            'copula_extractor': extractor,
            'copula_features': copula_series,
            'losses': result_train.get('losses_history', {})
        }
    
    finally:
        tee.close()
        print(f"Terminal output saved to: {os.path.join(experiment_folder, 'terminal_output.log')}")

if __name__ == "__main__":
    config = Config(
        use_copula_features=True,
        copula_feature_type='clayton',
        output_vars=["ele_load(kW)", "heat_load(kW)"],
        horizon=168,
        input_size=168,
        hidden_size=256,
        batch_size=128,
        max_steps=500,
        learning_rate=5e-5,
    )
    
    run_pipeline(config)