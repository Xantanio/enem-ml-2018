"""Etapa 1: limpa os microdados brutos (5,5 mi de linhas) com Polars e salva em Parquet.

Usa a API lazy do Polars, então o CSV de ~3 GB nunca é carregado inteiro na memória.
"""

from pathlib import Path

import polars as pl

from . import config

COLUNAS_DESCARTADAS = [
    "NU_INSCRICAO", "NU_ANO",
    # identificação da escola
    "CO_MUNICIPIO_ESC", "NO_MUNICIPIO_ESC", "CO_UF_ESC", "SG_UF_ESC",
    # localização da prova
    "CO_MUNICIPIO_PROVA", "NO_MUNICIPIO_PROVA", "CO_UF_PROVA", "SG_UF_PROVA",
    # dados da prova
    "TP_PRESENCA_CN", "TP_PRESENCA_CH", "TP_PRESENCA_LC", "TP_PRESENCA_MT",
    "CO_PROVA_CN", "CO_PROVA_CH", "CO_PROVA_LC", "CO_PROVA_MT",
    "TP_STATUS_REDACAO",
    # vetores de respostas e gabaritos
    "TX_RESPOSTAS_CN", "TX_RESPOSTAS_CH", "TX_RESPOSTAS_LC", "TX_RESPOSTAS_MT",
    "TX_GABARITO_CN", "TX_GABARITO_CH", "TX_GABARITO_LC", "TX_GABARITO_MT",
    # competências da redação (a nota final da redação é mantida)
    "NU_NOTA_COMP1", "NU_NOTA_COMP2", "NU_NOTA_COMP3", "NU_NOTA_COMP4", "NU_NOTA_COMP5",
    # alta proporção de nulos
    "TP_SIT_FUNC_ESC", "TP_ENSINO",
]

NOTAS = ["NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC", "NU_NOTA_MT", "NU_NOTA_REDACAO"]


def construir_pipeline(csv_path: Path) -> pl.LazyFrame:
    df = pl.scan_csv(
        csv_path,
        separator=";",
        has_header=True,
        infer_schema_length=10000,
        encoding="utf8-lossy",
    )

    df = df.drop(COLUNAS_DESCARTADAS, strict=False)

    df = (
        df
        # estado civil ausente vira categoria própria
        .with_columns(pl.col("TP_ESTADO_CIVIL").cast(pl.String).fill_null("DESCONHECIDO"))
        # apenas 4 linhas sem Q026
        .drop_nulls(subset=["Q026"])
        # mantém só quem informou a escola de ensino médio
        .drop_nulls(subset=["TP_DEPENDENCIA_ADM_ESC", "TP_LOCALIZACAO_ESC"])
        # redação ausente é tratada como zero
        .with_columns(pl.col("NU_NOTA_REDACAO").fill_null(0))
    )

    # variável alvo: média simples das 5 notas (prova ausente conta como zero)
    df = df.with_columns(
        (pl.sum_horizontal([pl.col(c).fill_null(0) for c in NOTAS]) / len(NOTAS))
        .alias(config.TARGET)
    ).drop(NOTAS)

    return df


def processar(
    csv_path: Path = config.RAW_CSV,
    saida: Path = config.PROCESSED_PARQUET,
) -> Path:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV não encontrado em {csv_path}. Rode `python main.py download` "
            "ou baixe os microdados manualmente (veja o README)."
        )

    saida.parent.mkdir(parents=True, exist_ok=True)
    df = construir_pipeline(csv_path)

    print(f"Processando {csv_path.name}...")
    df.sink_parquet(saida)

    resumo = pl.scan_parquet(saida)
    linhas = resumo.select(pl.len()).collect().item()
    colunas = resumo.collect_schema().len()
    print(f"Parquet salvo em {saida} ({linhas:,} linhas x {colunas} colunas)")
    return saida


if __name__ == "__main__":
    processar()
