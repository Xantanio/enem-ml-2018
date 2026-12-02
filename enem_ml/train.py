"""Etapa 3: busca de hiperparâmetros, avaliação, gráficos e SHAP."""

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, ParameterGrid, RandomizedSearchCV

from . import config, explain, plots
from .evaluate import calcular_metricas, imprimir_relatorio
from .features import carregar, preparar
from .models import definir_modelos


def buscar_hiperparametros(cfg: dict, split, cv: int, n_iter: int, n_jobs: int, rapido: bool):
    comum = dict(
        estimator=cfg["model"],
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=n_jobs,
    )
    # No modo rápido, grades grandes viram busca aleatória com n_iter combinações.
    grade_grande = cfg["search"] == "grid" and len(ParameterGrid(cfg["params"])) > n_iter
    if cfg["search"] == "random" or (rapido and grade_grande):
        busca = RandomizedSearchCV(
            param_distributions=cfg["params"],
            n_iter=n_iter,
            random_state=config.RANDOM_STATE,
            **comum,
        )
    else:
        busca = GridSearchCV(param_grid=cfg["params"], **comum)

    busca.fit(split.X_train, split.y_train)
    return busca


def _casos_extremos(df_erro: pd.DataFrame) -> dict:
    colunas = ["y_real", "y_pred", "erro", "TP_DEPENDENCIA_ADM_ESC",
               "TP_LOCALIZACAO_ESC", "TP_FAIXA_ETARIA", "Q001", "Q006", "Q010"]
    sub = df_erro.loc[df_erro["erro"].idxmax(), colunas]
    sup = df_erro.loc[df_erro["erro"].idxmin(), colunas]
    print("\nCaso de maior SUBESTIMAÇÃO (modelo previu muito abaixo):")
    print(sub.to_string())
    print("\nCaso de maior SUPERESTIMAÇÃO (modelo previu muito acima):")
    print(sup.to_string())
    return {"subestimado": sub.astype(str).to_dict(), "superestimado": sup.astype(str).to_dict()}


def treinar(
    sample_frac: float = 0.2,
    modelos_escolhidos: list[str] | None = None,
    cv: int = 3,
    n_iter: int = 10,
    n_jobs: int = 2,
    rapido: bool = False,
    shap_amostras: int = 5000,
) -> dict:
    data = carregar(sample_frac)
    mae_baseline = float((data[config.TARGET] - data[config.TARGET].mean()).abs().mean())
    print(f"Nota média: {data[config.TARGET].mean():.2f} | MAE prevendo a média: {mae_baseline:.2f}")

    splits = preparar(data)

    modelos = definir_modelos()
    if modelos_escolhidos:
        modelos = {k: v for k, v in modelos.items() if k in modelos_escolhidos}

    resultados = {}
    for nome, cfg in modelos.items():
        print(f"\nTreinando {nome}...")
        inicio = time.time()
        split = splits[cfg["encoding"]]
        busca = buscar_hiperparametros(cfg, split, cv, n_iter, n_jobs, rapido)
        modelo = busca.best_estimator_
        y_pred = modelo.predict(split.X_test)

        resultados[nome] = {
            "modelo": modelo,
            "encoding": cfg["encoding"],
            "y_pred": y_pred,
            "cv_rmse": float(-busca.best_score_),
            "best_params": {k: (v.item() if hasattr(v, "item") else v)
                            for k, v in busca.best_params_.items()},
            "teste": calcular_metricas(split.y_test, y_pred),
        }
        print(f"  RMSE (CV): {resultados[nome]['cv_rmse']:.2f} | "
              f"MAE (teste): {resultados[nome]['teste']['mae']:.2f} | "
              f"{time.time() - inicio:.0f}s")

    ranking = sorted(resultados, key=lambda n: resultados[n]["cv_rmse"])
    melhor, pior = ranking[0], ranking[-1]
    r = resultados[melhor]
    split = splits[r["encoding"]]

    print("\nComparativo (ordenado por RMSE na validação cruzada):")
    tabela = pd.DataFrame({
        n: {"RMSE CV": resultados[n]["cv_rmse"], **{
            k.upper(): resultados[n]["teste"][k] for k in ("r2", "rmse", "mae", "medae")}}
        for n in ranking
    }).T
    print(tabela.round(4).to_string())

    imprimir_relatorio(melhor, r["teste"], mae_baseline)

    # Gráficos do melhor modelo
    plots.graficos_diagnostico(melhor, split.y_test, r["y_pred"])
    plots.importancia_features(melhor, r["modelo"], list(split.X_test.columns))

    df_erro = data.loc[split.X_test.index].copy()
    df_erro["y_real"] = split.y_test
    df_erro["y_pred"] = r["y_pred"]
    df_erro["erro"] = df_erro["y_real"] - df_erro["y_pred"]
    df_erro["erro_abs"] = np.abs(df_erro["erro"])
    plots.erro_por_grupo(melhor, df_erro)
    extremos = _casos_extremos(df_erro)

    # SHAP do melhor e do pior modelo
    if shap_amostras > 0:
        for rotulo, nome in (("melhor", melhor), ("pior", pior)):
            print(f"\nCalculando SHAP ({rotulo} modelo: {nome})...")
            s = splits[resultados[nome]["encoding"]]
            explain.shap_beeswarm(
                nome, resultados[nome]["modelo"], resultados[nome]["encoding"],
                s.X_train, s.X_test, f"shap_{rotulo}_modelo.png", shap_amostras,
            )

    # Artefatos
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(r["modelo"], config.MODELS_DIR / f"{melhor}.joblib")

    relatorio = {
        "amostra": {"sample_frac": sample_frac, "linhas": len(data),
                    "mae_baseline_media": mae_baseline},
        "melhor_modelo": melhor,
        "modelos": {
            n: {"cv_rmse": resultados[n]["cv_rmse"],
                "best_params": resultados[n]["best_params"],
                "teste": resultados[n]["teste"]}
            for n in ranking
        },
        "casos_extremos": extremos,
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(relatorio, f, indent=2, ensure_ascii=False, default=str)

    print(f"\nModelo salvo em {config.MODELS_DIR / (melhor + '.joblib')}")
    print(f"Métricas em {config.REPORTS_DIR / 'metrics.json'}")
    print(f"Gráficos em {config.FIGURES_DIR}")
    return relatorio


if __name__ == "__main__":
    treinar()
