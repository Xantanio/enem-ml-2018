"""Gráficos de diagnóstico do modelo, salvos em reports/figures/."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # salva em arquivo, sem abrir janelas

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats

from . import config


def _salvar(nome_arquivo: str) -> Path:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    caminho = config.FIGURES_DIR / nome_arquivo
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(caminho, dpi=120)
    plt.close()
    return caminho


def _barras(serie: pd.Series, titulo: str, xlabel: str, ylabel: str, arquivo: str) -> None:
    plt.figure(figsize=(7, 5))
    serie.plot(kind="bar", edgecolor="black", alpha=0.85)
    plt.title(titulo)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=0)
    _salvar(arquivo)


def graficos_diagnostico(nome: str, y_true: pd.Series, y_pred: np.ndarray) -> None:
    residuos = y_true.to_numpy() - y_pred

    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.2, s=4)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    plt.plot(lims, lims, linestyle="--", color="black")
    plt.xlabel("Nota real")
    plt.ylabel("Nota predita")
    plt.title(f"{nome} — Real vs Predito")
    _salvar("real_vs_predito.png")

    plt.figure(figsize=(6, 5))
    plt.scatter(y_pred, residuos, alpha=0.2, s=4)
    plt.axhline(0, linestyle="--", color="black")
    plt.xlabel("Nota predita")
    plt.ylabel("Resíduo")
    plt.title(f"{nome} — Resíduos vs Predito")
    _salvar("residuos_vs_predito.png")

    plt.figure(figsize=(6, 5))
    plt.hist(residuos, bins=40, edgecolor="black", alpha=0.8)
    plt.xlabel("Resíduo")
    plt.ylabel("Frequência")
    plt.title(f"{nome} — Distribuição dos Resíduos")
    _salvar("distribuicao_residuos.png")

    plt.figure(figsize=(6, 5))
    stats.probplot(residuos, plot=plt)
    plt.title(f"{nome} — QQ-Plot dos Resíduos")
    _salvar("qqplot_residuos.png")

    faixas = pd.cut(
        y_true,
        bins=[200, 400, 600, 800, 1000],
        labels=["200–400", "400–600", "600–800", "800–1000"],
        include_lowest=True,
    )
    erro_faixa = pd.Series(np.abs(residuos), index=y_true.index).groupby(
        faixas, observed=True
    ).mean()
    _barras(
        erro_faixa,
        f"{nome} — Erro Médio por Faixa de Nota",
        "Faixa de nota real",
        "Erro absoluto médio (pontos)",
        "erro_por_faixa_de_nota.png",
    )

    tolerancias = [25, 50, 100, 150]
    acuracias = [(np.abs(residuos) <= t).mean() * 100 for t in tolerancias]
    plt.figure(figsize=(7, 5))
    plt.bar([f"±{t}" for t in tolerancias], acuracias, edgecolor="black", alpha=0.85)
    for i, v in enumerate(acuracias):
        plt.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=10)
    plt.ylim(0, 100)
    plt.xlabel("Tolerância de erro (pontos)")
    plt.ylabel("Acurácia (%)")
    plt.title(f"{nome} — Acurácia por Tolerância")
    _salvar("acuracia_por_tolerancia.png")


def importancia_features(nome: str, modelo, colunas: list[str], top: int = 15) -> None:
    if hasattr(modelo, "feature_importances_"):
        importancias = modelo.feature_importances_
    elif hasattr(modelo, "coef_"):
        importancias = np.abs(modelo.coef_).ravel()
    else:
        return

    serie = pd.Series(importancias, index=colunas).nlargest(top).sort_values()
    plt.figure(figsize=(7, 6))
    serie.plot(kind="barh", edgecolor="black", alpha=0.85)
    plt.title(f"{nome} — Importância das Features")
    plt.xlabel("Importância")
    _salvar("importancia_features.png")


def erro_por_grupo(nome: str, df_erro: pd.DataFrame) -> None:
    grupos = {
        "Q006": ("Faixa de renda familiar (Q006)", "mae_por_renda.png"),
        "Q024": ("Computadores em casa (Q024)", "mae_por_computadores.png"),
        "TP_DEPENDENCIA_ADM_ESC": (
            "Tipo de escola (1=Federal 2=Estadual 3=Municipal 4=Privada)",
            "mae_por_tipo_escola.png",
        ),
    }
    for coluna, (rotulo, arquivo) in grupos.items():
        mae = df_erro.groupby(coluna)["erro_abs"].mean().sort_index()
        mae.index = [int(v) if isinstance(v, float) and v.is_integer() else v
                     for v in mae.index]
        _barras(mae, f"{nome} — MAE por {rotulo.split(' (')[0].lower()}", rotulo,
                "MAE (pontos)", arquivo)
