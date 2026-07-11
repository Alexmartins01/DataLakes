"""
10c_gerar_nao_estruturado.py
Gera a fonte NAO ESTRUTURADA (reviews de produtos) para os 5 datasets na Bronze.
Schema variavel: campos opcionais presentes em 10-60% dos registos.
Testa o schema enforcement e a normalizacao na Silver.

Saida: data/bronze/<dataset>/nao_estruturado/*.jsonl
"""
import os
import sys
import json
import time
import logging
import random
from datetime import datetime

import numpy as np
from faker import Faker

from config import BASE_DIR, N_REGISTOS_REVIEWS
from config import datasets_a_processar as cfg_datasets
from config import LOG_DIR

BRONZE_PATH = os.path.join(BASE_DIR, "data", "bronze")
DATASETS = ["normal", "bt_g1", "bt_g2", "bt_g3", "bt_g4"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(),
              logging.FileHandler(os.path.join(LOG_DIR, "gerar_nao_estrut.log"), encoding="utf-8")],
)
log = logging.getLogger("gerar_nao_estrut")

fake = Faker("pt_PT")
Faker.seed(42)
random.seed(42)
np.random.seed(42)

N_REVIEWS  = int(os.environ.get("DL_N_REVIEWS", N_REGISTOS_REVIEWS))
CHUNK_SIZE = min(50_000, max(1, int(os.environ.get("DL_N_REVIEWS", N_REGISTOS_REVIEWS))))

CATEGORIAS = ["Electronica", "Moda", "Casa", "Desporto",
              "Alimentacao", "Livros", "Beleza", "Brinquedos"]
REGIOES = ["Lisboa", "Porto", "Braga", "Coimbra", "Faro",
           "Setubal", "Aveiro", "Leiria", "Evora", "Viana"]
SENTIMENTOS = ["positivo", "neutro", "negativo"]
TAGS_POOL = ["qualidade", "preco", "entrega", "embalagem",
             "atendimento", "durabilidade", "design", "recomendo"]
FRASES = [
    "Muito satisfeito com a compra.", "Nao corresponde as expectativas.",
    "Entrega rapida e produto conforme descrito.", "Qualidade razoavel pelo preco.",
    "Voltarei a comprar.", "Demorou mais do que o esperado.",
    "Excelente relacao qualidade-preco.", "Produto com defeito a chegada.",
]

CONFIG = {
    "normal": {"seed": 20},
    "bt_g1":  {"seed": 120},
    "bt_g2":  {"seed": 220},
    "bt_g3":  {"seed": 320},
    "bt_g4":  {"seed": 420},
}

def gerar_reviews(n, chunk_id, seed):
    """
    Gera reviews com schema variavel.
    Campos obrigatorios: review_id, produto_id, rating, texto, timestamp
    Campos opcionais (proporcao):
      titulo (40%), tags (30%),
      cliente_regiao (50%), categoria (60%)
    """
    rng = np.random.RandomState(42 + chunk_id + seed)
    reviews = []
    offset = chunk_id * n
    for i in range(n):
        ano = int(rng.choice([2022, 2023, 2024], p=[0.25, 0.35, 0.40]))
        mes = int(rng.randint(1, 13))
        dia = int(rng.randint(1, 29))
        ts  = datetime(ano, mes, dia, int(rng.randint(0, 24)), int(rng.randint(0, 60)))

        rev = {
            "review_id":  f"REV{offset + i:010d}",
            "produto_id": f"PRD{int(rng.randint(0, 10_000)):07d}",
            "rating":     int(rng.randint(1, 6)),
            "texto":      str(rng.choice(FRASES)),
            "timestamp":  str(ts),
            "ano":        ano,
            "mes":        mes,
            "dia":        dia,
        }
        # Campos opcionais (schema variavel)
        if rng.random() < 0.40:
            rev["titulo"] = fake.sentence(nb_words=4)
        if rng.random() < 0.30:
            n_tags = int(rng.randint(1, 4))
            rev["tags"] = list(rng.choice(TAGS_POOL, size=n_tags, replace=False))
        if rng.random() < 0.50:
            rev["cliente_regiao"] = str(rng.choice(REGIOES))
        if rng.random() < 0.60:
            rev["categoria"] = str(rng.choice(CATEGORIAS))
        reviews.append(rev)
    return reviews

def _cfg_base(nome):
    """Resolve CONFIG aceitando sufixos de volume (ex.: 'normal_5x' -> 'normal')."""
    if nome in CONFIG:
        return CONFIG[nome]
    base = nome.rsplit("_", 1)[0]
    if base in CONFIG:
        return CONFIG[base]
    raise KeyError(f"dataset desconhecido: {nome} (base '{base}' nao esta em CONFIG)")


def gerar_dataset(nome):
    cfg = _cfg_base(nome)
    path = os.path.join(BRONZE_PATH, nome, "nao_estruturado")
    os.makedirs(path, exist_ok=True)
    for f in os.listdir(path):
        if f.endswith(".jsonl"):
            os.remove(os.path.join(path, f))

    n_chunks = N_REVIEWS // CHUNK_SIZE
    total = 0
    for i in range(n_chunks):
        reviews = gerar_reviews(CHUNK_SIZE, i, cfg["seed"])
        out = os.path.join(path, f"reviews_{i:04d}.jsonl")
        with open(out, "w", encoding="utf-8") as fh:
            for rev in reviews:
                fh.write(json.dumps(rev, ensure_ascii=False) + "\n")
        total += len(reviews)
    mb = sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path) if f.endswith(".jsonl")) / 1e6
    log.info(f"  [{nome}/nao_estruturado] {total:,} reviews · {mb:.0f} MB")
    return total

if __name__ == "__main__":
    print("=" * 60)
    print(f"  Gerador NAO ESTRUTURADO — {N_REVIEWS:,} reviews × {len(cfg_datasets())} datasets ativos")
    print("=" * 60)
    t0 = time.perf_counter()
    ativos = cfg_datasets()
    for nome in ativos:
        log.info(f"\n[{nome.upper()}] nao estruturado...")
        gerar_dataset(nome)
    log.info(f"\n[DONE] nao estruturado gerado em {time.perf_counter()-t0:.0f}s")
    print("  Proximo: python 10d_silver.py")
