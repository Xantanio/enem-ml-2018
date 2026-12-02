"""Métricas de regressão usadas no artigo."""

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)


def calcular_metricas(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    abs_res = np.abs(y_true - y_pred)
    p50, p75, p90, p95 = np.percentile(abs_res, [50, 75, 90, 95])

    return {
        "r2": r2_score(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": mean_absolute_error(y_true, y_pred),
        "medae": median_absolute_error(y_true, y_pred),
        "smape_pct": float(
            100 * np.mean(2 * abs_res / (np.abs(y_true) + np.abs(y_pred) + 1e-8))
        ),
        "max_error": float(abs_res.max()),
        "p50": float(p50),
        "p75": float(p75),
        "p90": float(p90),
        "p95": float(p95),
        "erro_grave_pct": float((abs_res > 150).mean() * 100),
        "acc_25_pct": float((abs_res <= 25).mean() * 100),
        "acc_50_pct": float((abs_res <= 50).mean() * 100),
        "acc_100_pct": float((abs_res <= 100).mean() * 100),
        "acc_150_pct": float((abs_res <= 150).mean() * 100),
    }


def imprimir_relatorio(nome: str, m: dict[str, float], mae_baseline: float) -> None:
    print("\n" + "=" * 60)
    print(f"Avaliação do modelo: {nome}")
    print("=" * 60)
    print(f"R²     : {m['r2']:.4f}")
    print(f"RMSE   : {m['rmse']:.2f} pontos")
    print(f"MAE    : {m['mae']:.2f} pontos (baseline prevendo a média: {mae_baseline:.2f})")
    print(f"MedAE  : {m['medae']:.2f} pontos")
    print(f"sMAPE  : {m['smape_pct']:.2f}%")
    print(f"Erro máximo: {m['max_error']:.0f} pontos")
    print(
        f"\nErro absoluto  P50={m['p50']:.1f}  P75={m['p75']:.1f}  "
        f"P90={m['p90']:.1f}  P95={m['p95']:.1f}"
    )
    print(f"Erro grave (>150 pts): {m['erro_grave_pct']:.2f}%")
    print(
        f"Acurácia por tolerância: ±25={m['acc_25_pct']:.1f}%  ±50={m['acc_50_pct']:.1f}%  "
        f"±100={m['acc_100_pct']:.1f}%  ±150={m['acc_150_pct']:.1f}%"
    )
