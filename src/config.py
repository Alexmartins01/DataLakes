import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Diretoria dos ficheiros de log (criada automaticamente)
LOG_DIR = os.path.join(BASE_DIR, "log")
os.makedirs(LOG_DIR, exist_ok=True)

# Caminhos das zonas do lago
RAW_PATH      = os.path.join(BASE_DIR, "data/raw")
CURATED_PATH  = os.path.join(BASE_DIR, "data/curated")
ANALYTICS_PATH= os.path.join(BASE_DIR, "data/analytics")

# Volume de dados (ajusta conforme o teu hardware)
N_CLIENTES   = 100_000
N_PRODUTOS   = 10_000
N_TRANSACOES = 1_000_000   # batch histórico
N_REVIEWS    = 200_000
STREAM_EVENTS_PER_BATCH = 5_000   # eventos por micro-batch simulado
N_STREAM_BATCHES = 20             # total de batches simulados

# Regiões (skew intencional: Lisboa e Porto dominam)
REGIOES = ["Lisboa", "Porto", "Braga", "Coimbra", "Faro",
           "Setúbal", "Aveiro", "Leiria", "Évora", "Viana"]
REGIAO_WEIGHTS = [0.30, 0.25, 0.12, 0.08, 0.07,
                  0.06, 0.05, 0.04, 0.02, 0.01]

# Categorias de produto (skew: Electrónica domina)
CATEGORIAS = ["Electrónica", "Moda", "Casa", "Desporto",
              "Alimentação", "Livros", "Beleza", "Brinquedos"]
CATEGORIA_WEIGHTS = [0.35, 0.20, 0.15, 0.10,
                     0.08, 0.06, 0.04, 0.02]

DELTA_VERSION = "3.2.0"
SPARK_VERSION = "3.5.1"


# ═══════════════════════════════════════════════════════════════
# CONFIGURACAO DE EXECUCAO (lida pelo menu e pelos scripts)
# ═══════════════════════════════════════════════════════════════

# ── Conjuntos de dados a usar ────────────────────────────────
# Opcoes: "all" (todos) ou lista de nomes especificos.
# Datasets validos: normal, bt_g1, bt_g2, bt_g3, bt_g4
DATASETS_DISPONIVEIS = ["normal", "bt_g1", "bt_g2", "bt_g3", "bt_g4"]
DATASETS_ATIVOS = "normal"          # "all"  ou  ex: ["normal", "bt_g1"]

# ── Motor de execucao do benchmark ───────────────────────────
# "cpu" = DuckDB (multi-core CPU)
# "gpu" = RAPIDS cuDF (requer GPU NVIDIA + CUDA)
# "auto" = tenta GPU, cai para CPU se indisponivel
MOTOR_BENCHMARK = "auto"         # "cpu" | "gpu" | "auto"

# Comparar CPU vs GPU na mesma execucao (resultado adicional da tese).
# Se True, corre cada query em ambos os motores e regista os dois tempos.
COMPARAR_CPU_GPU = False

# ── Volume de dados a gerar ──────────────────────────────────
# Numero de registos por dataset (batch). O menu pode sobrepor este valor.
N_REGISTOS = 1_000_000           # registos de transacoes por dataset
N_REGISTOS_STREAMING = 150_000   # eventos de streaming por dataset
N_REGISTOS_REVIEWS = 200_000     # reviews por dataset

# ── Estudo de escalabilidade (multiplos volumes) ─────────────
# Multiplicadores aplicados ao volume base (N_REGISTOS e as outras 2 fontes
# em simultaneo, mantendo as proporcoes). Cada multiplicador gera um dataset
# proprio, identificado por sufixo no nome (ex.: "normal_1x", "normal_5x").
# Com o volume base acima (1.0M + 150k + 200k = 1.35M registos), os
# multiplicadores 1/5/25 produzem ~1.35M, ~6.75M e ~33.75M registos.
VOLUME_MULTIPLICADORES = [1, 5, 25]

# Dataset base sobre o qual o estudo de escalabilidade e feito.
VOLUME_DATASET_BASE = "normal"


def volumes_a_processar():
    """
    Resolve os multiplicadores de volume numa lista de tuplos
    (nome_dataset, n_batch, n_streaming, n_reviews), um por multiplicador.
    O nome leva o sufixo do multiplicador (ex.: "normal_5x").
    """
    out = []
    for m in VOLUME_MULTIPLICADORES:
        nome = f"{VOLUME_DATASET_BASE}_{m}x"
        out.append((
            nome,
            int(N_REGISTOS * m),
            int(N_REGISTOS_STREAMING * m),
            int(N_REGISTOS_REVIEWS * m),
        ))
    return out

# ── Parametros do benchmark ──────────────────────────────────
N_RUNS = 10                      # repeticoes por query (para a media)


def datasets_a_processar():
    """Resolve DATASETS_ATIVOS para uma lista concreta de nomes.

    Pode ser sobreposto pela variavel de ambiente DL_DATASETS_OVERRIDE
    (lista separada por virgulas), usada pela orquestracao de volumes do
    menu para gerar datasets com sufixo (ex.: 'normal_5x') sem editar o
    config a cada passo.
    """
    override = os.environ.get("DL_DATASETS_OVERRIDE")
    if override:
        return [s.strip() for s in override.split(",") if s.strip()]
    if DATASETS_ATIVOS == "all":
        return list(DATASETS_DISPONIVEIS)
    if isinstance(DATASETS_ATIVOS, str):
        return [DATASETS_ATIVOS]
    return list(DATASETS_ATIVOS)


def gpu_disponivel():
    """Verifica se ha GPU NVIDIA com cuDF instalado e funcional."""
    try:
        import cudf  # noqa
        import cupy  # noqa
        # Confirmar que ha pelo menos um device CUDA
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def motor_efetivo():
    """
    Resolve MOTOR_BENCHMARK para o motor que sera realmente usado,
    tendo em conta a disponibilidade de GPU.
    Devolve "cpu" ou "gpu".
    """
    if MOTOR_BENCHMARK == "cpu":
        return "cpu"
    if MOTOR_BENCHMARK == "gpu":
        if gpu_disponivel():
            return "gpu"
        raise RuntimeError(
            "MOTOR_BENCHMARK='gpu' mas nenhuma GPU NVIDIA/cuDF foi detetada. "
            "Instala rapids-cudf ou usa 'cpu'/'auto'."
        )
    # auto
    return "gpu" if gpu_disponivel() else "cpu"


# ── Modo de estudo ───────────────────────────────────────────
# Quando True, o benchmark usa apenas a indexacao baseline (I1_ZoneMaps)
# e foca-se na comparacao entre tecnicas de PARTICIONAMENTO.
# Util para reproduzir um setup focado so no particionamento.
SO_PARTICIONAMENTO = True       # True = ignora I2..I5, usa so I1 baseline

# Indexacao baseline usada quando SO_PARTICIONAMENTO = True
INDEXACAO_BASELINE = "I1_ZoneMaps"

# Construir a Gold SEM qualquer tecnica de indexacao.
# Quando True, o script de matrizes cria apenas as 9 tecnicas de
# particionamento (escrita Parquet simples, sem bloom/bitmap/sidecars),
# em vez das 45 combinacoes P×I. Util para a primeira fase do estudo,
# focada exclusivamente no particionamento.
SEM_INDEXACAO = True
