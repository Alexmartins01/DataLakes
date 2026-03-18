import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Caminhos das zonas do lago
RAW_PATH      = os.path.join(BASE_DIR, "data/raw")
CURATED_PATH  = os.path.join(BASE_DIR, "data/curated")
ANALYTICS_PATH= os.path.join(BASE_DIR, "data/analytics")

# Volume de dados (ajusta conforme o teu hardware)
N_CLIENTES   = 100_000
N_PRODUTOS   = 10_000
N_TRANSACOES = 1_000_000   # batch histórico
N_REVIEWS    = 200_000
STREAM_EVENTS_PER_BATCH = 50   # eventos por micro-batch simulado
N_STREAM_BATCHES = 5             # total de batches simulados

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
