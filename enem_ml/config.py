"""Caminhos e constantes do projeto."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT / "models"

RAW_CSV = RAW_DIR / "MICRODADOS_ENEM_2018.csv"
PROCESSED_PARQUET = PROCESSED_DIR / "alunos_enem_2018_processado.parquet"

INEP_URL = "https://download.inep.gov.br/microdados/microdados_enem_2018.zip"

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "nota_media"

# Notas médias iguais ou abaixo deste valor são descartadas no treino
# (em geral, candidatos que faltaram a uma ou mais provas).
NOTA_MINIMA = 200

FEATURES = [
    # Participante
    "TP_FAIXA_ETARIA", "TP_SEXO", "TP_ESTADO_CIVIL", "TP_COR_RACA",
    "TP_NACIONALIDADE", "TP_ST_CONCLUSAO", "TP_ANO_CONCLUIU",
    "TP_ESCOLA", "IN_TREINEIRO", "TP_LINGUA",
    # Escola
    "TP_DEPENDENCIA_ADM_ESC", "TP_LOCALIZACAO_ESC",
    # Questionário socioeconômico
    "Q001", "Q002", "Q003", "Q004", "Q005", "Q006",
    "Q007", "Q008", "Q009", "Q010", "Q011", "Q012",
    "Q013", "Q014", "Q015", "Q016", "Q017", "Q018",
    "Q019", "Q020", "Q021", "Q022", "Q023", "Q024",
    "Q025", "Q026", "Q027",
]

# Variáveis com ordem natural (faixas de renda, escolaridade, quantidade de bens...).
FEATURES_ORDINAIS = [
    "TP_FAIXA_ETARIA", "TP_ANO_CONCLUIU",
    "Q001", "Q002", "Q005", "Q006", "Q008", "Q009", "Q010",
    "Q011", "Q012", "Q013", "Q014", "Q015", "Q016", "Q017",
    "Q019", "Q022", "Q024", "Q025",
]

FEATURES_NOMINAIS = [c for c in FEATURES if c not in FEATURES_ORDINAIS]
