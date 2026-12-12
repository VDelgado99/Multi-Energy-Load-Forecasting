# models/copula_feature.py

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy import stats
from scipy.stats import norm, multivariate_normal
from scipy.optimize import root_scalar
from scipy.integrate import quad
from scipy.special import gamma


class CopulaFeatureExtractor:
    """Extract probabilistic copula features directly from copula density functions."""
    
    def __init__(self, copula_type: str = 'gaussian'):
        self.copula_type = copula_type.lower()
        self.is_fitted = False
        self.variable_names = None
        
        self.means = {}
        self.stds = {}
        self.marginal_cdfs = {}
        self.marginal_ppfs = {}
        
        self.correlation_matrix = None
        self.covariance_matrix = None
        self.inv_covariance = None
        self.theta_matrix = None
        self.tau_matrix = None
        
        self.var_indices = {}
        self.u_matrix = None
        self.z_matrix = None
        
        self.copula_params = {}
    
    def _copula_density_gaussian(self, u: np.ndarray, corr_matrix: np.ndarray) -> np.ndarray:
        z = norm.ppf(np.clip(u, 1e-10, 1-1e-10))
        rv = multivariate_normal(mean=np.zeros(len(corr_matrix)), cov=corr_matrix)
        pdf_z = rv.pdf(z)
        pdf_std = np.prod(norm.pdf(z), axis=1)
        return pdf_z / (pdf_std + 1e-10)
    
    def _copula_density_clayton(self, u: np.ndarray, theta: float) -> np.ndarray:
        u1, u2 = u[:, 0], u[:, 1]
        u1 = np.clip(u1, 1e-10, 1-1e-10)
        u2 = np.clip(u2, 1e-10, 1-1e-10)
        
        term1 = (1 + theta) * (u1 * u2) ** (-theta - 1)
        term2 = (u1 ** (-theta) + u2 ** (-theta) - 1) ** (-1/theta - 2)
        return term1 * term2
    
    def _copula_density_gumbel(self, u: np.ndarray, theta: float) -> np.ndarray:
        u1, u2 = u[:, 0], u[:, 1]
        u1 = np.clip(u1, 1e-10, 1-1e-10)
        u2 = np.clip(u2, 1e-10, 1-1e-10)
        
        ln_u1 = -np.log(u1)
        ln_u2 = -np.log(u2)
        A = ln_u1 ** theta + ln_u2 ** theta
        
        term1 = np.exp(-A ** (1/theta))
        term2 = (ln_u1 * ln_u2) ** (theta - 1) / (u1 * u2)
        term3 = A ** (1/theta - 2)
        term4 = theta - 1 + A ** (1/theta)
        return term1 * term2 * term3 * term4
    
    def _copula_density_frank(self, u: np.ndarray, theta: float) -> np.ndarray:
        u1, u2 = u[:, 0], u[:, 1]
        u1 = np.clip(u1, 1e-10, 1-1e-10)
        u2 = np.clip(u2, 1e-10, 1-1e-10)
        
        exp_theta = np.exp(-theta)
        exp_theta_u1 = np.exp(-theta * u1)
        exp_theta_u2 = np.exp(-theta * u2)
        
        num = theta * (1 - exp_theta) * np.exp(-theta * (u1 + u2))
        denom = (1 - exp_theta - (1 - exp_theta_u1) * (1 - exp_theta_u2)) ** 2
        return num / (denom + 1e-10)
    
    def _conditional_cdf_clayton(self, u1: float, u2: float, theta: float) -> float:
        u1 = np.clip(u1, 1e-10, 1-1e-10)
        u2 = np.clip(u2, 1e-10, 1-1e-10)
        return u1 ** (-theta - 1) * (u1 ** (-theta) + u2 ** (-theta) - 1) ** (-1/theta - 1)
    
    def _conditional_cdf_gumbel(self, u1: float, u2: float, theta: float) -> float:
        u1 = np.clip(u1, 1e-10, 1-1e-10)
        u2 = np.clip(u2, 1e-10, 1-1e-10)
        
        ln_u1 = -np.log(u1)
        ln_u2 = -np.log(u2)
        A = ln_u1 ** theta + ln_u2 ** theta
        
        return (1 / u1) * np.exp(-A ** (1/theta)) * (ln_u1) ** (theta - 1) * A ** (1/theta - 1)
    
    def _tau_to_theta_gaussian(self, tau: float) -> float:
        return np.sin(np.pi * tau / 2)
    
    def _tau_to_theta_clayton(self, tau: float) -> float:
        tau = np.clip(tau, 0.001, 0.999)
        return max(2 * tau / (1 - tau + 1e-10), 0.01)
    
    def _tau_to_theta_gumbel(self, tau: float) -> float:
        tau = np.clip(tau, 0.001, 0.999)
        return max(1 / (1 - tau + 1e-10), 1.01)
    
    def _tau_to_theta_frank(self, tau: float) -> float:
        tau = np.clip(tau, -0.999, 0.999)
        if abs(tau) < 0.01:
            return tau * 5
        
        def frank_tau(theta):
            if abs(theta) < 1e-10:
                return -tau
            def integrand(t):
                return t / (np.exp(t) - 1) if abs(t) > 1e-10 else 1.0
            try:
                integral, _ = quad(integrand, 0, abs(theta), limit=100)
                d1 = integral / abs(theta)
            except:
                d1 = 1 / abs(theta) if abs(theta) > 10 else 0.5
            tau_calc = 1 - (4/theta) * (1 - d1)
            return tau_calc - tau
        
        try:
            if tau > 0:
                theta_guess = max(2 * tau / (1 - tau), 0.5)
                bracket = [0.1, max(50, theta_guess * 3)]
            else:
                theta_guess = min(2 * tau / (1 + tau), -0.5)
                bracket = [max(-50, theta_guess * 3), -0.1]
            sol = root_scalar(frank_tau, bracket=bracket, method='bisect',
                            xtol=1e-8, rtol=1e-8, maxiter=100)
            if sol.converged:
                return sol.root
        except:
            pass
        return np.sign(tau) * min(abs(tau) * 10, 10)
    
    def _kendall_to_parameter(self, tau: float) -> float:
        if self.copula_type == 'gaussian':
            return self._tau_to_theta_gaussian(tau)
        elif self.copula_type == 'clayton':
            return self._tau_to_theta_clayton(tau)
        elif self.copula_type == 'gumbel':
            return self._tau_to_theta_gumbel(tau)
        elif self.copula_type == 'frank':
            return self._tau_to_theta_frank(tau)
        else:
            raise ValueError(f"Unknown copula type: {self.copula_type}")
    
    def fit(self, data_dict: Dict[str, np.ndarray]) -> 'CopulaFeatureExtractor':
        self.variable_names = list(data_dict.keys())
        n_vars = len(self.variable_names)
        
        min_len = min(len(v) for v in data_dict.values())
        aligned_data = {var: data_dict[var][:min_len] for var in self.variable_names}
        
        print(f"\nTraining CopulaFeatureExtractor ({self.copula_type.upper()})...")
        print(f"   Variables: {self.variable_names}")
        print(f"   Samples: {min_len}")
        
        for i, var in enumerate(self.variable_names):
            data = aligned_data[var]
            self.means[var] = np.mean(data)
            self.stds[var] = np.std(data) + 1e-10
            self.var_indices[var] = i
            self.marginal_cdfs[var] = self._empirical_cdf(data)
            self.marginal_ppfs[var] = self._empirical_ppf(data)
        
        u_matrix = np.zeros((min_len, n_vars))
        for i, var in enumerate(self.variable_names):
            data = aligned_data[var]
            cdf = self.marginal_cdfs[var]
            for j in range(min_len):
                u_val = cdf(data[j])
                if isinstance(u_val, np.ndarray):
                    u_val = u_val[0]
                u_matrix[j, i] = u_val
        
        self.u_matrix = u_matrix
        
        tau_matrix = np.zeros((n_vars, n_vars))
        for i in range(n_vars):
            for j in range(i+1, n_vars):
                tau, _ = stats.kendalltau(u_matrix[:, i], u_matrix[:, j])
                tau_matrix[i, j] = float(np.nan_to_num(tau, nan=0.0))
                tau_matrix[j, i] = tau_matrix[i, j]
        
        self.tau_matrix = tau_matrix
        print(f"\nKendall's tau matrix:")
        for i in range(n_vars):
            for j in range(i+1, n_vars):
                print(f"  {self.variable_names[i]} <-> {self.variable_names[j]}: tau={tau_matrix[i, j]:.4f}")
        
        if self.copula_type == 'gaussian':
            z_matrix = norm.ppf(np.clip(u_matrix, 1e-10, 1-1e-10))
            z_matrix = np.clip(z_matrix, -5, 5)
            self.z_matrix = z_matrix
            self.correlation_matrix = np.corrcoef(z_matrix.T)
            self.covariance_matrix = np.cov(z_matrix.T)
            self.inv_covariance = np.linalg.pinv(self.covariance_matrix + 1e-6 * np.eye(n_vars))
            self.theta_matrix = self.correlation_matrix
            
            print(f"\nCorrelation matrix:")
            for i in range(n_vars):
                for j in range(i+1, n_vars):
                    print(f"  {self.variable_names[i]} <-> {self.variable_names[j]}: rho={self.correlation_matrix[i, j]:.4f}")
        else:
            theta_matrix = np.zeros((n_vars, n_vars))
            for i in range(n_vars):
                for j in range(i+1, n_vars):
                    theta = self._kendall_to_parameter(tau_matrix[i, j])
                    theta_matrix[i, j] = theta
                    theta_matrix[j, i] = theta
                    self.copula_params[f"{self.variable_names[i]}_{self.variable_names[j]}"] = {
                        'tau': tau_matrix[i, j],
                        'theta': theta
                    }
            
            self.theta_matrix = theta_matrix
            print(f"\nParameters for {self.copula_type.upper()}:")
            for i in range(n_vars):
                for j in range(i+1, n_vars):
                    params = self.copula_params[f"{self.variable_names[i]}_{self.variable_names[j]}"]
                    print(f"  {self.variable_names[i]} <-> {self.variable_names[j]}: tau={params['tau']:.4f}, theta={params['theta']:.4f}")
        
        self.is_fitted = True
        print(f"\nCopulaFeatureExtractor fitted with {n_vars} variables")
        return self
    
    def extract_features(self, data_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        if not self.is_fitted:
            raise ValueError("CopulaFeatureExtractor not fitted yet")
        
        n_vars = len(self.variable_names)
        n_points = min(len(v) for v in data_dict.values())
        
        aligned_data = {var: data_dict[var][:n_points] for var in self.variable_names}
        
        u_matrix = np.zeros((n_points, n_vars))
        for i, var in enumerate(self.variable_names):
            data = aligned_data[var]
            cdf = self.marginal_cdfs[var]
            for j in range(n_points):
                u_val = cdf(data[j])
                if isinstance(u_val, np.ndarray):
                    u_val = u_val[0]
                u_matrix[j, i] = u_val
        
        features = {}
        
        if n_vars == 2:
            var_i, var_j = self.variable_names[0], self.variable_names[1]
            
            if self.copula_type == 'gaussian':
                corr = self.correlation_matrix[0, 1]
                corr_matrix = np.array([[1, corr], [corr, 1]])
                density = self._copula_density_gaussian(u_matrix, corr_matrix)
            elif self.copula_type == 'clayton':
                theta = self.theta_matrix[0, 1]
                density = self._copula_density_clayton(u_matrix, theta)
            elif self.copula_type == 'gumbel':
                theta = self.theta_matrix[0, 1]
                density = self._copula_density_gumbel(u_matrix, theta)
            elif self.copula_type == 'frank':
                theta = self.theta_matrix[0, 1]
                density = self._copula_density_frank(u_matrix, theta)
            else:
                density = np.ones(n_points)
            
            features[f'copula_density_{var_i}_{var_j}'] = density
            features[f'copula_log_density_{var_i}_{var_j}'] = np.log(density + 1e-10)
        
        if n_vars == 2:
            var_i, var_j = self.variable_names[0], self.variable_names[1]
            
            if self.copula_type == 'clayton':
                theta = self.theta_matrix[0, 1]
                cond_cdf = np.array([
                    self._conditional_cdf_clayton(u_matrix[i, 0], u_matrix[i, 1], theta)
                    for i in range(n_points)
                ])
            elif self.copula_type == 'gumbel':
                theta = self.theta_matrix[0, 1]
                cond_cdf = np.array([
                    self._conditional_cdf_gumbel(u_matrix[i, 0], u_matrix[i, 1], theta)
                    for i in range(n_points)
                ])
            elif self.copula_type == 'gaussian':
                corr = self.correlation_matrix[0, 1]
                z1 = norm.ppf(np.clip(u_matrix[:, 0], 1e-10, 1-1e-10))
                z2 = norm.ppf(np.clip(u_matrix[:, 1], 1e-10, 1-1e-10))
                cond_mean = corr * z1
                cond_std = np.sqrt(1 - corr**2)
                cond_cdf = norm.cdf(z2, loc=cond_mean, scale=cond_std)
            else:
                cond_cdf = np.ones(n_points)
            
            features[f'copula_cond_cdf_{var_i}_{var_j}'] = np.clip(cond_cdf, 1e-6, 1-1e-6)
        
        if self.tau_matrix is not None:
            for i in range(n_vars):
                for j in range(i+1, n_vars):
                    var_i = self.variable_names[i]
                    var_j = self.variable_names[j]
                    tau = self.tau_matrix[i, j]
                    features[f'copula_tau_{var_i}_{var_j}'] = np.full(n_points, tau)
        
        if n_vars == 2 and 'copula_density' in features:
            density = features[f'copula_density_{var_i}_{var_j}']
            cond_dep = density / (1 + density)
            features[f'copula_cond_dep_{var_i}_{var_j}'] = np.clip(cond_dep, 0, 1)
        
        if self.copula_type == 'gaussian':
            for i, var in enumerate(self.variable_names):
                z = norm.ppf(np.clip(u_matrix[:, i], 1e-10, 1-1e-10))
                features[f'copula_z_{var}'] = z
        
        if self.copula_type == 'clayton':
            for i in range(n_vars):
                for j in range(i+1, n_vars):
                    theta = self.theta_matrix[i, j]
                    lambda_L = 2 ** (-1 / (theta + 1e-10))
                    features[f'copula_tail_lower_{self.variable_names[i]}_{self.variable_names[j]}'] = np.full(n_points, lambda_L)
        elif self.copula_type == 'gumbel':
            for i in range(n_vars):
                for j in range(i+1, n_vars):
                    theta = self.theta_matrix[i, j]
                    lambda_U = 2 - 2 ** (1 / (theta + 1e-10))
                    features[f'copula_tail_upper_{self.variable_names[i]}_{self.variable_names[j]}'] = np.full(n_points, lambda_U)
        
        print(f"\nExtracted {len(features)} copula features:")
        for key, values in features.items():
            print(f"  {key}: shape={values.shape}, mean={np.mean(values):.4f}, std={np.std(values):.4f}")
        
        return features
    
    def _empirical_cdf(self, data: np.ndarray) -> callable:
        sorted_data = np.sort(data)
        n = len(sorted_data)
        def cdf(x):
            if isinstance(x, (int, float)):
                return np.searchsorted(sorted_data, x, side='right') / n
            x = np.asarray(x)
            if x.ndim == 0:
                return np.searchsorted(sorted_data, float(x), side='right') / n
            result = np.zeros(len(x))
            for i, val in enumerate(x):
                result[i] = np.searchsorted(sorted_data, float(val), side='right') / n
            return result
        return cdf
    
    def _empirical_ppf(self, data: np.ndarray) -> callable:
        sorted_data = np.sort(data)
        n = len(sorted_data)
        def ppf(u):
            if isinstance(u, (int, float)):
                u = np.clip(u, 1e-10, 1 - 1e-10)
                idx = int(u * n)
                idx = np.clip(idx, 0, n - 1)
                return sorted_data[idx]
            u = np.asarray(u)
            if u.ndim == 0:
                u = np.clip(float(u), 1e-10, 1 - 1e-10)
                idx = int(u * n)
                idx = np.clip(idx, 0, n - 1)
                return sorted_data[idx]
            u = np.clip(u, 1e-10, 1 - 1e-10)
            idx = (u * n).astype(int)
            idx = np.clip(idx, 0, n - 1)
            return sorted_data[idx]
        return ppf
    
    def transform_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        df_out = df.copy()
        
        data_dict = {}
        for var in self.variable_names:
            if var in df.columns:
                data_dict[var] = df[var].values
        
        if not data_dict:
            return df_out
        
        features = self.extract_features(data_dict)
        
        for key, values in features.items():
            if len(values) == len(df_out):
                df_out[key] = values
            else:
                if len(values) > len(df_out):
                    df_out[key] = values[:len(df_out)]
                else:
                    repeated = np.pad(values, (0, len(df_out) - len(values)),
                                    mode='edge', constant_values=values[-1] if len(values) > 0 else 0)
                    df_out[key] = repeated
        
        return df_out


def add_copula_features_to_long_format(
    df_long: pd.DataFrame,
    output_vars: List[str],
    copula_type: str = 'gaussian',
    fit_on_train: bool = True,
    df_train_long: Optional[pd.DataFrame] = None
) -> Tuple[pd.DataFrame, Optional[CopulaFeatureExtractor]]:
    df_wide = df_long.pivot(index='ds', columns='unique_id', values='y').reset_index()
    
    other_cols = [c for c in df_long.columns if c not in ['ds', 'unique_id', 'y']]
    
    for col in other_cols:
        if col not in df_wide.columns:
            try:
                df_col = df_long.pivot(index='ds', columns='unique_id', values=col)
                df_col = df_col.reset_index()
                for var in df_col.columns:
                    if var != 'ds':
                        df_wide[f"{col}_{var}"] = df_col[var]
            except Exception:
                try:
                    df_wide[col] = df_long.groupby('ds')[col].first().values
                except:
                    pass
    
    data_dict = {}
    for var in output_vars:
        if var in df_wide.columns:
            data_dict[var] = df_wide[var].values
    
    if not data_dict:
        return df_long, None
    
    if fit_on_train:
        extractor = CopulaFeatureExtractor(copula_type=copula_type)
        extractor.fit(data_dict)
    else:
        if df_train_long is not None:
            extractor = CopulaFeatureExtractor(copula_type=copula_type)
            df_train_wide = df_train_long.pivot(index='ds', columns='unique_id', values='y').reset_index()
            train_data = {var: df_train_wide[var].values for var in output_vars if var in df_train_wide.columns}
            extractor.fit(train_data)
        else:
            raise ValueError("df_train_long required when fit_on_train=False")
    
    df_wide_copula = extractor.transform_dataframe(df_wide)
    copula_cols = [c for c in df_wide_copula.columns if c.startswith('copula_')]
    
    result_parts = []
    for var in output_vars:
        if var not in df_wide_copula.columns:
            continue
        
        var_data = pd.DataFrame()
        var_data['ds'] = df_wide_copula['ds']
        var_data['unique_id'] = var
        var_data['y'] = df_wide_copula[var].values
        
        for col in copula_cols:
            if col in df_wide_copula.columns:
                var_data[col] = df_wide_copula[col].values
        
        for col in other_cols:
            if col not in ['ds', 'unique_id', 'y'] and col not in var_data.columns:
                col_var = f"{col}_{var}"
                if col_var in df_wide_copula.columns:
                    var_data[col] = df_wide_copula[col_var].values
                elif col in df_wide_copula.columns:
                    var_data[col] = df_wide_copula[col].values
        
        result_parts.append(var_data)
    
    if result_parts:
        result_df = pd.concat(result_parts, ignore_index=True)
        return result_df, extractor
    else:
        return df_long, None


def prepare_copula_as_series(
    df_train_long: pd.DataFrame,
    df_val_long: pd.DataFrame,
    df_test_long: pd.DataFrame,
    output_vars: List[str],
    copula_type: str = 'gaussian'
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Optional[CopulaFeatureExtractor]]:
    print("\n" + "="*70)
    print("EXTRACTING COPULA FEATURES AS SERIES (Multivariate iTransformer)")
    print("="*70)
    
    df_train_copula_cols, extractor = add_copula_features_to_long_format(
        df_long=df_train_long,
        output_vars=output_vars,
        copula_type=copula_type,
        fit_on_train=True,
        df_train_long=None
    )
    
    if df_val_long is not None and not df_val_long.empty:
        df_val_copula_cols, _ = add_copula_features_to_long_format(
            df_long=df_val_long,
            output_vars=output_vars,
            copula_type=copula_type,
            fit_on_train=False,
            df_train_long=df_train_long
        )
    else:
        df_val_copula_cols = df_val_long
    
    if df_test_long is not None and not df_test_long.empty:
        df_test_copula_cols, _ = add_copula_features_to_long_format(
            df_long=df_test_long,
            output_vars=output_vars,
            copula_type=copula_type,
            fit_on_train=False,
            df_train_long=df_train_long
        )
    else:
        df_test_copula_cols = df_test_long
    
    copula_cols = [c for c in df_train_copula_cols.columns if c.startswith('copula_')]
    print(f"\nFound {len(copula_cols)} copula features as columns")
    
    df_train_series = _convert_copula_columns_to_series(df_train_copula_cols, output_vars)
    df_val_series = _convert_copula_columns_to_series(df_val_copula_cols, output_vars) if df_val_copula_cols is not None else None
    df_test_series = _convert_copula_columns_to_series(df_test_copula_cols, output_vars) if df_test_copula_cols is not None else None
    
    print(f"\nCopula features converted to series:")
    print(f"   Train unique_ids: {df_train_series['unique_id'].unique()}")
    print(f"   Total series: {len(df_train_series['unique_id'].unique())}")
    print(f"   Columns: {df_train_series.columns.tolist()}")
    
    return df_train_series, df_val_series, df_test_series, extractor


def _convert_copula_columns_to_series(
    df_with_copula_cols: pd.DataFrame,
    output_vars: List[str]
) -> pd.DataFrame:
    if df_with_copula_cols is None or df_with_copula_cols.empty:
        return df_with_copula_cols
    
    original_unique_ids = [v for v in output_vars if v in df_with_copula_cols['unique_id'].unique()]
    copula_cols_local = [c for c in df_with_copula_cols.columns if c.startswith('copula_')]
    
    result_parts = []
    
    for var in original_unique_ids:
        if var in df_with_copula_cols['unique_id'].unique():
            var_data = df_with_copula_cols[df_with_copula_cols['unique_id'] == var].copy()
            if not var_data.empty:
                cols_to_keep = ['ds', 'unique_id', 'y'] + [c for c in ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos'] if c in var_data.columns]
                var_data = var_data[cols_to_keep]
                result_parts.append(var_data)
    
    for col in copula_cols_local:
        copula_by_ds = df_with_copula_cols.groupby('ds')[col].first().reset_index()
        
        copula_series = pd.DataFrame({
            'ds': copula_by_ds['ds'].values,
            'unique_id': col,
            'y': copula_by_ds[col].values
        })
        
        for exog_col in ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos']:
            if exog_col in df_with_copula_cols.columns:
                exog_by_ds = df_with_copula_cols.groupby('ds')[exog_col].first().reset_index()
                copula_series[exog_col] = exog_by_ds[exog_col].values
        
        result_parts.append(copula_series)
    
    if result_parts:
        return pd.concat(result_parts, ignore_index=True)
    else:
        return df_with_copula_cols