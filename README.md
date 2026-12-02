# Predição da nota do ENEM 2018 a partir de dados socioeconômicos

![Python](https://img.shields.io/badge/Python-3.10_ou_superior-3776AB?logo=python&logoColor=white)
![Polars](https://img.shields.io/badge/Polars-lazy-CD792C)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B)
![SHAP](https://img.shields.io/badge/SHAP-interpretabilidade-8A2BE2)

Até que ponto a renda da família, a escolaridade dos pais e o acesso a bens e à tecnologia permitem prever a nota de um estudante no ENEM? Este projeto usa os **microdados do ENEM 2018** (5,5 milhões de inscritos, 78 variáveis) para treinar e comparar modelos de regressão. Depois usa **SHAP** para mostrar quais fatores socioeconômicos mais pesam na nota prevista.

> 📄 O estudo completo está no artigo [docs/artigo_ml_enem_2018.pdf](docs/artigo_ml_enem_2018.pdf).

---

## Motivação

O ENEM é a principal porta de entrada para o ensino superior no Brasil (SiSU e ProUni). Todo inscrito responde a um questionário socioeconômico, e o INEP publica esses dados abertamente todo ano. Isso faz da base uma das fontes mais ricas para a **Mineração de Dados Educacionais**.

O objetivo é medir, com modelos de aprendizado de máquina, **quanto da desigualdade de desempenho é explicada por fatores que estão fora do controle do aluno**. A ideia não é prever a nota de uma pessoa específica. Também queremos entender **quais** fatores mais pesam, um tipo de evidência que pode apoiar políticas públicas em educação.

Perguntas que guiaram o projeto:

- Modelos de *ensemble* de árvores superam uma regressão linear neste problema?
- Qual o ganho real em relação a um baseline que sempre prevê a média?
- Quais variáveis (renda, escolaridade dos pais, tipo de escola, acesso a computador...) mais influenciam a predição?
- Para quais perfis de candidato o modelo erra mais?

## Resultados

Resultados da execução descrita no artigo: amostra de 20% da base processada (289.762 candidatos), 80/20 treino/teste e validação cruzada com 3 folds.

| Modelo            | RMSE (validação cruzada) |
|-------------------|-------------------------:|
| **CatBoost**      | **77,68**                |
| LightGBM          | 77,77                    |
| Random Forest     | 78,16                    |
| Regressão Linear  | 79,84                    |

Desempenho do melhor modelo (**CatBoost**: `depth=8`, `iterations=1000`, `learning_rate=0.03`, `l2_leaf_reg=7`) no conjunto de teste:

| Métrica | Valor |
|---|---:|
| R² | 0,381 |
| RMSE | 77,63 pontos |
| MAE | **58,30 pontos** (baseline prevendo a média: 76,8) |
| MedAE | 45,46 pontos |
| sMAPE | 11,79% |
| Acurácia ±50 / ±100 pontos | 54,1% / 83,9% |
| Erros graves (> 150 pontos) | 6,0% |

**Principais conclusões**

- Os dados socioeconômicos explicam cerca de **38% da variância** da nota média, e o erro cai 24% em relação ao baseline.
- No SHAP, a **faixa etária** tem o maior impacto: candidatos mais velhos, em geral afastados da escola há mais tempo, recebem notas previstas menores. Em seguida vêm **renda familiar (Q006)**, **computador em casa (Q024)**, **tipo de escola** (federal e privada acima das demais), **escolaridade da mãe (Q002)** e a **língua estrangeira** escolhida (inglês acima de espanhol).
- O modelo erra pouco na faixa de 400–600 pontos (~43 pontos) e muito nos extremos (200–400 e 800–1000), onde fatores individuais não capturados pelo questionário pesam mais.
- A diferença pequena entre os *ensembles* e a regressão linear sugere que boa parte da relação entre os fatores socioeconômicos e a nota é aproximadamente monotônica.

### Gráficos

Os gráficos abaixo vêm da execução rápida (`python main.py train --quick`, 5% da base), cujas métricas ficaram praticamente iguais às do artigo (R² 0,379, MAE 58,0).

**Impacto de cada variável na nota prevista (SHAP, CatBoost).** Cada ponto é um candidato. A cor indica o valor da variável (vermelho = alto) e a posição horizontal mostra quanto ela aumentou ou reduziu a nota prevista.

<p align="center"><img src="reports/figures/shap_melhor_modelo.png" width="600" alt="Gráfico SHAP do CatBoost"></p>

<table>
  <tr>
    <td><img src="reports/figures/erro_por_faixa_de_nota.png" alt="Erro médio por faixa de nota"></td>
    <td><img src="reports/figures/acuracia_por_tolerancia.png" alt="Acurácia por tolerância de erro"></td>
  </tr>
  <tr>
    <td align="center">O erro é menor na faixa de 400–600 pontos e dispara nos extremos.</td>
    <td align="center">84% das previsões ficam a até 100 pontos da nota real.</td>
  </tr>
</table>

## Pipeline

```
 Microdados INEP (CSV ~3 GB, 5,5 mi linhas)
          │
          ▼
 [1] preprocess  ─ Polars (lazy) ─ remove colunas de identificação/gabarito,
          │                         trata nulos, cria alvo `nota_media`
          ▼
 Parquet processado (~1,45 mi linhas x 40 colunas)
          │
          ▼
 [2] features    ─ amostragem, filtro nota > 200,
          │         label encoding (árvores) | ordinal + one-hot (linear)
          ▼
 [3] train       ─ GridSearchCV / RandomizedSearchCV (RMSE) em 4 modelos
          │
          ▼
 [4] avaliação   ─ métricas, resíduos, erro por faixa/grupo, casos extremos
          │
          ▼
 [5] SHAP        ─ TreeExplainer / LinearExplainer do melhor e do pior modelo
```

**Variável alvo:** `nota_media`, a média simples das notas de Ciências da Natureza, Ciências Humanas, Linguagens, Matemática e Redação.

**Features (39):** 10 do participante (faixa etária, sexo, cor/raça, situação de conclusão...), 2 da escola (dependência administrativa e localização) e as 27 questões do questionário socioeconômico (Q001–Q027). O significado de cada código está em [docs/dicionario_microdados_enem_2018.xlsx](docs/dicionario_microdados_enem_2018.xlsx).

## Stack tecnológica

| Etapa | Ferramentas |
|---|---|
| Processamento de dados em larga escala | **Polars** (API lazy + `sink_parquet`), **PyArrow** / Parquet |
| Manipulação e análise | **pandas**, **NumPy**, **SciPy** |
| Modelagem | **scikit-learn** (Regressão Linear, Random Forest, Grid/Randomized Search), **LightGBM**, **CatBoost** |
| Interpretabilidade | **SHAP** |
| Visualização | **Matplotlib** |
| Persistência do modelo | **joblib** |

## Como executar

### Pré-requisitos

- Python 3.10 ou superior
- ~4 GB livres em disco para os microdados
- 8 GB de RAM ou mais (o pré-processamento roda em modo *streaming*, mas o treino carrega a amostra na memória)

### 1. Clonar e instalar

```bash
git clone https://github.com/<seu-usuario>/enem-ml-2018.git
cd enem-ml-2018

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Obter os dados

Automático (baixa ~600 MB do INEP e extrai o CSV):

```bash
python main.py download
```

Ou manual: baixe `microdados_enem_2018.zip` no [portal de microdados do INEP](https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/enem) e coloque o arquivo `DADOS/MICRODADOS_ENEM_2018.csv` em `data/raw/`.

### 3. Rodar o pipeline

```bash
# Gera data/processed/alunos_enem_2018_processado.parquet
python main.py preprocess

# Execução rápida para testar (5% dos dados, poucas combinações): alguns minutos
python main.py train --quick

# Execução completa, como no artigo (20% dos dados): pode levar horas
python main.py train

# Tudo de uma vez
python main.py all
```

Opções úteis do `train`:

| Opção | Padrão | Descrição |
|---|---|---|
| `--sample-frac` | `0.2` | Fração da base processada usada no treino |
| `--models` | todos | Ex.: `--models CatBoost LightGBM` |
| `--cv` | `3` | Folds da validação cruzada |
| `--n-iter` | `10` | Combinações testadas no `RandomizedSearchCV` |
| `--n-jobs` | `2` | Processos paralelos na busca |
| `--shap-samples` | `5000` | Amostras do teste usadas no SHAP (`0` desativa) |
| `--quick` | — | Atalho para `--sample-frac 0.05 --cv 2 --n-iter 3` |

### Saídas

| Caminho | Conteúdo |
|---|---|
| `reports/metrics.json` | Métricas de teste e melhores hiperparâmetros de cada modelo |
| `reports/figures/` | Real vs. predito, resíduos, QQ-plot, erro por faixa de nota, acurácia por tolerância, MAE por renda/computador/tipo de escola, importância das features e SHAP |
| `models/<Modelo>.joblib` | Melhor modelo treinado |

## Estrutura do projeto

```
enem-ml-2018/
├── main.py                 # CLI: download | preprocess | train | all
├── requirements.txt
├── enem_ml/
│   ├── config.py           # caminhos, features e constantes
│   ├── download.py         # download dos microdados do INEP
│   ├── preprocess.py       # limpeza com Polars → Parquet
│   ├── features.py         # amostragem, encodings e split treino/teste
│   ├── models.py           # modelos e espaços de hiperparâmetros
│   ├── train.py            # busca, avaliação e geração de artefatos
│   ├── evaluate.py         # métricas (R², RMSE, MAE, MedAE, sMAPE, percentis...)
│   ├── plots.py            # gráficos de diagnóstico
│   └── explain.py          # SHAP
├── data/
│   ├── raw/                # CSV do INEP (não versionado)
│   └── processed/          # Parquet gerado (não versionado)
└── docs/
    ├── artigo_ml_enem_2018.pdf
    ├── dicionario_microdados_enem_2018.xlsx
    └── referencias/
```

## Decisões e limitações

- **Recorte da base:** só entram candidatos que informaram a escola de ensino médio (em geral, concluintes em 2018), o que resulta em ~1,45 mi de registros. Notas médias ≤ 200 são descartadas, pois em geral indicam ausência em alguma prova.
- **Amostragem de 20%:** foi adotada por custo computacional. No estudo, os resultados foram equivalentes aos obtidos com a base completa.
- **Dois encodings:** label encoding para árvores, já que as respostas A→Q do questionário são ordenadas. Para o modelo linear, as variáveis ordinais viram inteiros e as nominais viram one-hot.
- **Uso dos resultados:** com R² ≈ 0,38, o modelo serve para **análise de fatores em nível populacional**, não para prever a nota de um indivíduo.

## Origem

Este projeto começou como um conjunto de notebooks no Google Colab, feito para um trabalho da disciplina de Aprendizagem de Máquina do Departamento de Computação da Universidade Federal do Ceará (UFC). Depois foi reorganizado como um pacote Python executável pela linha de comando.

**Autores:** Paulo J. dos Santos Jr., Andrey H. de Abreu Carneiro e Clara A. de Aguiar.

## Referências

- INEP. *Microdados do ENEM 2018*. Disponível no portal de dados abertos do INEP.
- Ke, G. et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS, 2017.
- Prokhorenkova, L. et al. *CatBoost: unbiased boosting with categorical features*. NeurIPS, 2018.
- Lundberg, S. & Lee, S.-I. *A Unified Approach to Interpreting Model Predictions*. NeurIPS, 2017.

As demais referências estão no [artigo](docs/artigo_ml_enem_2018.pdf) e em [docs/referencias/](docs/referencias/).
