"""
10a_gerar_batch.py
Gera a fonte BATCH (transacoes) para os 5 datasets na camada Bronze.
Cada dataset tem a sua caracteristica de bottleneck aplicada.

Saida: data/bronze/<dataset>/batch/*.parquet
"""
import os
import sys
import time
import logging
import random
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from faker import Faker

from config import BASE_DIR, N_REGISTOS
from config import datasets_a_processar as cfg_datasets
from config import LOG_DIR

BRONZE_PATH = os.path.join(BASE_DIR, "data", "bronze")
DATASETS = ["normal", "bt_g1", "bt_g2", "bt_g3", "bt_g4"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(),
              logging.FileHandler(os.path.join(LOG_DIR, "gerar_batch.log"), encoding="utf-8")],
)
log = logging.getLogger("gerar_batch")

fake = Faker("pt_PT")
Faker.seed(42)
random.seed(42)
np.random.seed(42)

N          = int(os.environ.get("DL_N_REGISTOS", N_REGISTOS))
CHUNK_SIZE = min(250_000, max(1, int(os.environ.get("DL_N_REGISTOS", N_REGISTOS))))

REGIOES    = ["Lisboa", "Porto", "Braga", "Coimbra", "Faro",
              "Setubal", "Aveiro", "Leiria", "Evora", "Viana"]
CATEGORIAS = ["Electronica", "Moda", "Casa", "Desporto",
              "Alimentacao", "Livros", "Beleza", "Brinquedos"]
ESTADOS    = ["Concluida", "Cancelada", "Devolvida"]
PAGAMENTOS = ["MBWay", "Cartao", "MB", "PayPal"]

W_REGIAO  = [0.30, 0.25, 0.12, 0.08, 0.07, 0.06, 0.05, 0.04, 0.02, 0.01]
W_ESTADO  = [0.88, 0.08, 0.04]
W_CAT     = [0.35, 0.20, 0.15, 0.10, 0.08, 0.06, 0.04, 0.02]
W_PAG     = [0.35, 0.30, 0.20, 0.15]

N_CLIENTES        = 100_000
N_PRODUTOS_NORMAL = 10_000
N_PRODUTOS_BT_G3  = 50_000

# Configuracao por dataset
CONFIG = {
    "normal": {"w_mes": None,                            "n_prod": N_PRODUTOS_NORMAL, "seed": 0},
    "bt_g1":  {"w_mes": [0.02]*10 + [0.40, 0.40],        "n_prod": N_PRODUTOS_NORMAL, "seed": 100},
    "bt_g2":  {"w_mes": None,                            "n_prod": N_PRODUTOS_NORMAL, "seed": 200},
    "bt_g3":  {"w_mes": None,                            "n_prod": N_PRODUTOS_BT_G3,  "seed": 300},
    "bt_g4":  {"w_mes": None,                            "n_prod": N_PRODUTOS_NORMAL, "seed": 400},
}

def gerar_chunk(n, chunk_id, w_mes, n_prod, seed):
    rng = np.random.RandomState(42 + chunk_id + seed)
    anos = rng.choice([2022, 2023, 2024], size=n, p=[0.25, 0.35, 0.40])
    meses = rng.choice(range(1, 13), size=n, p=w_mes) if w_mes else rng.randint(1, 13, size=n)
    dias  = rng.randint(1, 29, size=n)
    horas = rng.randint(0, 24, size=n)
    mins  = rng.randint(0, 60, size=n)
    regioes    = rng.choice(REGIOES,    size=n, p=W_REGIAO)
    categorias = rng.choice(CATEGORIAS, size=n, p=W_CAT)
    estados    = rng.choice(ESTADOS,    size=n, p=W_ESTADO)
    pagamentos = rng.choice(PAGAMENTOS, size=n, p=W_PAG)
    precos     = np.round(rng.uniform(5, 1500, size=n), 2)
    qtds       = rng.randint(1, 6, size=n)
    descontos  = rng.choice([0.0, 0.05, 0.10, 0.15, 0.20], size=n, p=[0.60, 0.15, 0.12, 0.08, 0.05])
    offset = chunk_id * n
    clientes = [f"CLI{i % N_CLIENTES:08d}" for i in rng.randint(0, N_CLIENTES, size=n)]
    produtos = [f"PRD{i:07d}" for i in rng.randint(0, n_prod, size=n)]
    txids    = [f"TRX{offset + i:010d}" for i in range(n)]
    ts = [str(datetime(int(a), int(m), int(d), int(h), int(mi)))
          for a, m, d, h, mi in zip(anos, meses, dias, horas, mins)]

    return pd.DataFrame({
        "transacao_id": txids, "cliente_id": clientes, "produto_id": produtos,
        "regiao": regioes, "categoria": categorias, "estado": estados,
        "metodo_pagamento": pagamentos,
        "valor_total": np.round(precos * qtds * (1 - descontos), 2),
        "quantidade": qtds, "preco_unitario": precos, "desconto": descontos,
        "timestamp": ts, "ano": anos.astype(int), "mes": meses.astype(int),
        "dia": dias.astype(int), "_fonte": "batch",
    })

def _cfg_base(nome):
    """
    Resolve a entrada de CONFIG para um nome de dataset, aceitando sufixos
    de volume (ex.: 'normal_5x' usa a config de 'normal'). Permite o estudo
    de escalabilidade reutilizar as caracteristicas do dataset base.
    """
    if nome in CONFIG:
        return CONFIG[nome]
    base = nome.rsplit("_", 1)[0]   # remove sufixo tipo "_5x"
    if base in CONFIG:
        return CONFIG[base]
    raise KeyError(f"dataset desconhecido: {nome} (base '{base}' nao esta em CONFIG)")


def gerar_dataset(nome):
    cfg  = _cfg_base(nome)
    path = os.path.join(BRONZE_PATH, nome, "batch")
    os.makedirs(path, exist_ok=True)
    for f in os.listdir(path):
        if f.endswith(".parquet"):
            os.remove(os.path.join(path, f))

    n_chunks = N // CHUNK_SIZE
    total = 0
    for i in range(n_chunks):
        df = gerar_chunk(CHUNK_SIZE, i, cfg["w_mes"], cfg["n_prod"], cfg["seed"])
        df.to_parquet(os.path.join(path, f"batch_{i:04d}.parquet"), index=False)
        total += len(df)
    mb = sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path) if f.endswith(".parquet")) / 1e6
    log.info(f"  [{nome}/batch] {total:,} linhas · {mb:.0f} MB")
    return total

if __name__ == "__main__":
    print("=" * 60)
    print(f"  Gerador BATCH — {N:,} transacoes × {len(cfg_datasets())} datasets ativos")
    print("=" * 60)
    t0 = time.perf_counter()
    ativos = cfg_datasets()
    for nome in ativos:
        log.info(f"\n[{nome.upper()}] batch...")
        gerar_dataset(nome)
    log.info(f"\n[DONE] batch gerado em {time.perf_counter()-t0:.0f}s")
    print("  Proximo: python 10b_gerar_streaming.py")
