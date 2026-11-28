"""Scikit-learn preprocessing and model pipelines.

Every object that learns from data (imputers, scalers, encoders) is created *inside*
a Pipeline, so it is fitted only on the training fold of every CV split.  This is what
prevents preprocessing leakage.
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    """Median-impute + scale numeric columns; mode-impute + one-hot categoricals.

    ``add_indicator=True`` preserves the "this value was missing" signal, which matters
    for structurally missing 5G-only KPIs while the phone is on 4G.
    """
    num_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, list(num_cols)),
            ("cat", cat_pipe, list(cat_cols)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(model, num_cols, cat_cols, log_target: bool = False) -> Pipeline:
    """Preprocessor + regressor.  Optionally model log1p(target)."""
    pipe = Pipeline(
        [
            ("pre", build_preprocessor(num_cols, cat_cols)),
            ("model", model),
        ]
    )
    if log_target:
        pipe = TransformedTargetRegressor(
            regressor=pipe, func=np.log1p, inverse_func=np.expm1
        )
    return pipe


def default_histgb(**overrides) -> HistGradientBoostingRegressor:
    """Sensible HistGB starting point (early stopping on an internal split)."""
    params = dict(
        max_iter=500,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=0,
    )
    params.update(overrides)
    return HistGradientBoostingRegressor(**params)


def default_lightgbm(**overrides):
    """LightGBM with an L2 objective (the 'plain' booster baseline)."""
    from lightgbm import LGBMRegressor

    params = dict(
        n_estimators=800,
        learning_rate=0.04,
        num_leaves=63,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=0,
        verbose=-1,
    )
    params.update(overrides)
    return LGBMRegressor(**params)


def default_tweedie(power: float = 1.5, **overrides):
    """LightGBM Tweedie objective for a non-negative, heavy-tailed rate target.

    Tweedie (1 < p < 2) is a compound Poisson-Gamma distribution: it has an atom at
    zero and a continuous positive, right-skewed tail.  That is exactly the shape of
    downlink throughput (17.6 % exact stalls, then a long right tail), so the loss
    matches the data-generating process better than squared error.
    """
    from lightgbm import LGBMRegressor

    params = dict(
        objective="tweedie",
        tweedie_variance_power=power,
        n_estimators=900,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=0,
        verbose=-1,
    )
    params.update(overrides)
    return LGBMRegressor(**params)
