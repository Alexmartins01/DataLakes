"""
10b_gerar_streaming.py
Gera a fonte STREAMING (eventos) para os 5 datasets na camada Bronze.
Eventos em formato JSON (uma linha por evento) com 5% late arrivals.
Schema parcialmente diferente do batch — testa o schema enforcement na Silver.

Saida: data/bronze/<dataset>/streaming/*.jsonl
"""
import os
import sys
import json
import time
import logging
import random
from datetime import datetime, timedelta

import numpy as np
from faker import Faker

from config import BASE_DIR, N_REGISTOS_STREAMING
from config import datasets_a_processar as cfg_datasets
from config import LOG_DIR

BRONZE_PATH = os.path.join(BASE_DIR, "data", "bronze")
DATASETS = ["normal", "bt_g1", "bt_g2", "bt_g3", "bt_g4"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(),
              logging.FileHandler(os.path.join(LOG_DIR, "gerar_streaming.log"), encoding="utf-8")],
)
log = logging.getLogger("gerar_streaming")

Faker.seed(42)
random.seed(42)
np.random.seed(42)

N_STREAM   = int(os.environ.get("DL_N_STREAMING", N_REGISTOS_STREAMING))
CHUNK_SIZE = min(50_000, max(1, int(os.environ.get("DL_N_STREAMING", N_REGISTOS_STREAMING))))

REGIOES = ["Lisboa", "Porto", "Braga", "Coimbra", "Faro",
           "Setubal", "Aveiro", "Leiria", "Evora", "Viana"]
CANAIS  = ["web", "app_ios", "app_android", "loja_fisica"]
CATEGORIAS = ["Electronica", "Moda", "Casa", "Desporto",
              "Alimentacao", "Livros", "Beleza", "Brinquedos"]
ESTADOS = ["Concluida", "Cancelada", "Devolvida"]
PAGAMENTOS = ["MBWay", "Cartao", "MB", "PayPal"]

W_REGIAO = [0.30, 0.25, 0.12, 0.08, 0.07, 0.06, 0.05, 0.04, 0.02, 0.01]

CONFIG = {
    "normal": {"w_mes": None,                     "seed": 10},
    "bt_g1":  {"w_mes": [0.02]*10 + [0.40, 0.40], "seed": 110},
    "bt_g2":  {"w_mes": None,                     "seed": 210},
    "bt_g3":  {"w_mes": None,                     "seed": 310},
    "bt_g4":  {"w_mes": None,                     "seed": 410},
}

def gerar_eventos(n, chunk_id, w_mes, seed):
    """
    Gera eventos de streaming. Schema do stream:
      evento_id, cliente_id, produto_id, regiao, canal, valor,
      categoria, estado, timestamp, is_late_arrival
    Nota: usa 'valor' (nao 'valor_total'), tem 'canal' extra,
    nao tem 'quantidade'/'preco_unitario'/'desconto'.
    """
    rng = np.random.RandomState(42 + chunk_id + seed)
    eventos = []
    offset = chunk_id * n
    for i in range(n):
        ano = int(rng.choice([2022, 2023, 2024], p=[0.25, 0.35, 0.40]))
        mes = int(rng.choice(range(1, 13), p=w_mes)) if w_mes else int(rng.randint(1, 13))
        dia = int(rng.randint(1, 29))
        ts  = datetime(ano, mes, dia, int(rng.randint(0, 24)), int(rng.randint(0, 60)))
        is_late = bool(rng.random() < 0.05)
        ev = {
            "evento_id":       f"EVT{offset + i:010d}",
            "cliente_id":      f"CLI{int(rng.randint(0, 100_000)):08d}",
            "produto_id":      f"PRD{int(rng.randint(0, 10_000)):07d}",
            "regiao":          str(rng.choice(REGIOES, p=W_REGIAO)),
            "canal":           str(rng.choice(CANAIS)),
            "valor":           round(float(rng.uniform(5, 1500)), 2),
            "categoria":       str(rng.choice(CATEGORIAS)),
            "estado":          str(rng.choice(ESTADOS, p=[0.88, 0.08, 0.04])),
            "metodo_pagamento": str(rng.choice(PAGAMENTOS)),
            "timestamp":       str(ts),
            "ano":             ano,
            "mes":             mes,
            "dia":             dia,
            "is_late_arrival": is_late,
        }
        eventos.append(ev)
    return eventos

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
    path = os.path.join(BRONZE_PATH, nome, "streaming")
    os.makedirs(path, exist_ok=True)
    for f in os.listdir(path):
        if f.endswith(".jsonl"):
            os.remove(os.path.join(path, f))

    n_chunks = N_STREAM // CHUNK_SIZE
    total = 0
    for i in range(n_chunks):
        eventos = gerar_eventos(CHUNK_SIZE, i, cfg["w_mes"], cfg["seed"])
        out = os.path.join(path, f"stream_{i:04d}.jsonl")
        with open(out, "w", encoding="utf-8") as fh:
            for ev in eventos:
                fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
        total += len(eventos)
    mb = sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path) if f.endswith(".jsonl")) / 1e6
    log.info(f"  [{nome}/streaming] {total:,} eventos · {mb:.0f} MB")
    return total

if __name__ == "__main__":
    print("=" * 60)
    print(f"  Gerador STREAMING — {N_STREAM:,} eventos × {len(cfg_datasets())} datasets ativos")
    print("=" * 60)
    t0 = time.perf_counter()
    ativos = cfg_datasets()
    for nome in ativos:
        log.info(f"\n[{nome.upper()}] streaming...")
        gerar_dataset(nome)
    log.info(f"\n[DONE] streaming gerado em {time.perf_counter()-t0:.0f}s")
    print("  Proximo: python 10c_gerar_nao_estruturado.py")
