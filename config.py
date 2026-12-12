# config.py
from dataclasses import dataclass, asdict
from typing import List
import json

@dataclass
class Config:
    dataset: str = "germany"
    input_vars: List[str] = None
    output_vars: List[str] = None
    
    # Model
    model_type: str = "iTransformer"
    horizon: int = 168
    input_size: int = 168
    hidden_size: int = 256
    dropout: float = 0.1
    batch_size: int = 128
    learning_rate: float = 5e-5
    max_steps: int = 500
    
    # Copula feature extraction (BEFORE transformer)
    use_copula_features: bool = True
    copula_feature_type: str = "gaussian"  # 'gaussian', 'frank', 'gumbel', 'clayton'
    
    # Data
    normalize_data: bool = True
    random_seed: int = 42
    split_ratios: tuple = (0.6, 0.2, 0.2)
    
    def to_dict(self):
        return asdict(self)
    
    def to_json(self, indent=2):
        return json.dumps(self.to_dict(), indent=indent)
    
    def __post_init__(self):
        if self.input_vars is None:
            self.input_vars = ["solarRadiation(W/m-2)", "windSpeed(m/s)", "temperature(C)", 
                              "hour_sin", "hour_cos", "dow_sin", "dow_cos"]
        if self.output_vars is None:
            self.output_vars = ["ele_load(kW)", "heat_load(kW)"]