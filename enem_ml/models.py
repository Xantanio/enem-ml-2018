"""Modelos comparados e seus espaços de busca de hiperparâmetros."""

import lightgbm as lgb
from catboost import CatBoostRegressor
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from .config import RANDOM_STATE


def definir_modelos() -> dict[str, dict]:
    return {
        "LinearRegression": {
            "model": LinearRegression(),
            "encoding": "linear",
            "search": "grid",
            "params": {"fit_intercept": [True], "positive": [False]},
        },
        "RandomForest": {
            "model": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            "encoding": "tree",
            "search": "random",
            "params": {
                "n_estimators": randint(200, 400),
                "max_depth": [None, 10, 20, 30],
                "min_samples_leaf": randint(1, 5),
                "max_features": ["sqrt", "log2"],
            },
        },
        "LightGBM": {
            "model": lgb.LGBMRegressor(
                objective="regression",
                random_state=RANDOM_STATE,
                n_jobs=1,
                verbose=-1,
            ),
            "encoding": "tree",
            "search": "random",
            "params": {
                "n_estimators": randint(200, 500),
                "learning_rate": uniform(0.01, 0.1),
                "num_leaves": randint(20, 100),
                "max_depth": randint(-1, 20),
                "subsample": uniform(0.6, 0.4),
                "colsample_bytree": uniform(0.6, 0.4),
            },
        },
        "CatBoost": {
            "model": CatBoostRegressor(
                loss_function="RMSE",
                random_state=RANDOM_STATE,
                verbose=0,
                allow_writing_files=False,
            ),
            "encoding": "tree",
            "search": "grid",
            "params": {
                "iterations": [500, 1000],
                "learning_rate": [0.03, 0.05, 0.1],
                "depth": [4, 6, 8],
                "l2_leaf_reg": [1, 3, 5, 7],
            },
        },
    }
