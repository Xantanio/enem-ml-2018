"""Interpretabilidade com SHAP (TreeExplainer para árvores, LinearExplainer para lineares)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import shap

from . import config


def shap_beeswarm(
    nome: str,
    modelo,
    encoding: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    arquivo: str,
    max_amostras: int = 5000,
) -> None:
    X_amostra = X_test.sample(
        n=min(max_amostras, len(X_test)), random_state=config.RANDOM_STATE
    )

    if encoding == "tree":
        explainer = shap.TreeExplainer(modelo)
        valores = explainer(X_amostra)
    else:
        explainer = shap.LinearExplainer(modelo, X_train.astype(float))
        valores = explainer(X_amostra.astype(float))

    shap.plots.beeswarm(valores, max_display=15, show=False)
    plt.title(f"SHAP — {nome}")
    plt.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(config.FIGURES_DIR / arquivo, dpi=120, bbox_inches="tight")
    plt.close()
