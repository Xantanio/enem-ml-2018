"""Ponto de entrada do pipeline.

Exemplos:
    python main.py download
    python main.py preprocess
    python main.py train --sample-frac 0.2
    python main.py train --quick
    python main.py all
"""

import argparse
import sys

from enem_ml.models import definir_modelos

MODELOS = list(definir_modelos())


def _args_treino(p: argparse.ArgumentParser) -> None:
    p.add_argument("--sample-frac", type=float, default=0.2,
                   help="fração da base processada usada no treino (padrão: 0.2, como no artigo)")
    p.add_argument("--models", nargs="+", choices=MODELOS, default=None,
                   help="modelos a treinar (padrão: todos)")
    p.add_argument("--cv", type=int, default=3, help="folds da validação cruzada")
    p.add_argument("--n-iter", type=int, default=10, help="iterações do RandomizedSearchCV")
    p.add_argument("--n-jobs", type=int, default=2, help="processos paralelos na busca")
    p.add_argument("--shap-samples", type=int, default=5000,
                   help="amostras do teste usadas no SHAP (0 desativa)")
    p.add_argument("--quick", action="store_true",
                   help="execução rápida: 5%% dos dados, cv=2 e busca aleatória com 3 iterações")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ENEM 2018 — predição da nota média com ML")
    sub = parser.add_subparsers(dest="comando", required=True)

    sub.add_parser("download", help="baixa os microdados do INEP")
    sub.add_parser("preprocess", help="gera o Parquet processado a partir do CSV bruto")
    _args_treino(sub.add_parser("train", help="treina, avalia e gera gráficos"))
    _args_treino(sub.add_parser("all", help="download + preprocess + train"))

    args = parser.parse_args(argv)

    if args.comando in ("download", "all"):
        from enem_ml.download import baixar
        baixar()

    if args.comando in ("preprocess", "all"):
        from enem_ml.preprocess import processar
        processar()

    if args.comando in ("train", "all"):
        from enem_ml.train import treinar
        if args.quick:
            args.sample_frac, args.cv, args.n_iter = 0.05, 2, 3
        treinar(
            sample_frac=args.sample_frac,
            modelos_escolhidos=args.models,
            cv=args.cv,
            n_iter=args.n_iter,
            n_jobs=args.n_jobs,
            rapido=args.quick,
            shap_amostras=args.shap_samples,
        )


if __name__ == "__main__":
    sys.exit(main())
