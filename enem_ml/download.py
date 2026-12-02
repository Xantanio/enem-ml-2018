"""Baixa os microdados do ENEM 2018 do portal do INEP e extrai o CSV principal."""

import shutil
import urllib.request
import zipfile
from pathlib import Path

from . import config


def baixar(url: str = config.INEP_URL, destino: Path = config.RAW_DIR) -> Path:
    destino.mkdir(parents=True, exist_ok=True)

    if config.RAW_CSV.exists():
        print(f"CSV já existe em {config.RAW_CSV}, nada a fazer.")
        return config.RAW_CSV

    zip_path = destino / "microdados_enem_2018.zip"
    if not zip_path.exists():
        print(f"Baixando {url} (~600 MB, pode demorar)...")
        # Baixa para um arquivo temporário: se cair no meio, não fica um zip corrompido.
        tmp_path = zip_path.with_suffix(".part")
        with urllib.request.urlopen(url) as resp, open(tmp_path, "wb") as f:
            shutil.copyfileobj(resp, f, length=1024 * 1024)
        tmp_path.rename(zip_path)

    print("Extraindo MICRODADOS_ENEM_2018.csv...")
    with zipfile.ZipFile(zip_path) as zf:
        membro = next(
            n for n in zf.namelist()
            if n.upper().endswith("MICRODADOS_ENEM_2018.CSV")
        )
        with zf.open(membro) as src, open(config.RAW_CSV, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)

    print(f"Pronto: {config.RAW_CSV}")
    return config.RAW_CSV


if __name__ == "__main__":
    baixar()
