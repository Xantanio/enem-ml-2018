"""Etapa 2: carrega o Parquet e monta as matrizes de features.

Dois encodings, um para cada família de modelos:
- árvores: label encoding em todas as colunas categóricas;
- lineares: ordinais viram inteiros e nominais viram one-hot.
"""

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


@dataclass
class Split:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def carregar(sample_frac: float = 0.2) -> pd.DataFrame:
    data = pd.read_parquet(config.PROCESSED_PARQUET)
    data = data.sample(frac=sample_frac, random_state=config.RANDOM_STATE)

    print(f"Amostra: {len(data):,} linhas ({sample_frac:.0%} da base processada)")
    data = data.dropna(subset=[config.TARGET])
    data = data[data[config.TARGET] > config.NOTA_MINIMA].copy()
    print(f"Após remover notas <= {config.NOTA_MINIMA}: {len(data):,} linhas")
    return data


def _eh_categorica(serie: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(serie)


def _label_encode(serie: pd.Series) -> pd.Series:
    """Converte categorias em inteiros seguindo a ordem alfabética.

    No questionário do INEP as respostas vão de 'A' (menos) até 'Q' (mais),
    então a ordem alfabética preserva a ordem natural das faixas.
    """
    serie = serie.astype("string").fillna("MISSING")
    categorias = sorted(serie.unique())
    return serie.map({c: i for i, c in enumerate(categorias)}).astype("int64")


def encoding_arvore(data: pd.DataFrame) -> pd.DataFrame:
    X = data[config.FEATURES].copy()
    for col in X.columns:
        if _eh_categorica(X[col]):
            X[col] = _label_encode(X[col])
        else:
            X[col] = X[col].fillna(-1)
    return X


def encoding_linear(data: pd.DataFrame) -> pd.DataFrame:
    X = data[config.FEATURES].copy()

    # Ordinais numéricas (ex.: faixa etária 1..20) ficam como estão;
    # ordinais em letra viram inteiros na ordem A < B < C ...
    for col in config.FEATURES_ORDINAIS:
        if _eh_categorica(X[col]):
            X[col] = _label_encode(X[col])

    X = pd.get_dummies(
        X,
        columns=config.FEATURES_NOMINAIS,
        drop_first=True,
        dtype=float,
    )
    return X.fillna(X.mean())


def dividir(X: pd.DataFrame, y: pd.Series) -> Split:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    return Split(X_train, X_test, y_train, y_test)


def preparar(data: pd.DataFrame) -> dict[str, Split]:
    y = data[config.TARGET]
    return {
        "tree": dividir(encoding_arvore(data), y),
        "linear": dividir(encoding_linear(data), y),
    }
