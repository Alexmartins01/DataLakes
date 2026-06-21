"""
10d_silver.py
Camada Silver: para cada dataset, junta as 3 fontes (batch + streaming +
nao estruturado) da Bronze numa tabela unificada de transacoes, com:
  - schema enforcement (esquema canonico)
  - normalizacao de campos (valor/valor_total, etc.)
  - quarentena de registos invalidos

Saida: data/silver/<dataset>/transacoes/*.parquet
       data/silver/<dataset>/_quarentena/*.parquet
"""
import os
import sys
import glob
import json
import time
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import duckdb

from config import BASE_DIR

BRONZE_PATH = os.path.join(BASE_DIR, "data", "bronze")
SILVER_PATH = os.path.join(BASE_DIR, "data", "silver")
DATASETS = ["normal", "bt_g1", "bt_g2", "bt_g3", "bt_g4"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(),
              logging.FileHandler(os.path.join(BASE_DIR, "silver.log"), encoding="utf-8")],
)
log = logging.getLogger("silver")

# ── Schema canonico da Silver ────────────────────────────────
# Todas as fontes sao normalizadas para este esquema.
SCHEMA_CANONICO = {
    "registo_id":       "string",   # transacao_id / evento_id / review_id
    "cliente_id":       "string",
    "produto_id":       "string",
    "regiao":           "string",
    "categoria":        "string",
    "estado":           "string",
    "metodo_pagamento": "string",
    "valor_total":      "float64",
    "quantidade":       "int32",     # batch
    "preco_unitario":   "float64",   # batch
    "desconto":         "float64",   # batch
    "timestamp":        "string",
    "ano":              "int32",
    "mes":              "int32",
    "dia":              "int32",
    "_fonte":           "string",    # batch / streaming / nao_estruturado
    # ── Campos especificos do STREAMING ──
    "canal":            "string",    # web / app_ios / app_android / loja_fisica
    "is_late_arrival":  "boolean",   # evento chegou atrasado
    # ── Campos especificos das REVIEWS (nao estruturado) ──
    "rating":           "int32",     # 1-5 estrelas
    "texto":            "string",    # texto livre da review
    "titulo":           "string",    # opcional (40% das reviews)
    "sentiment_score":  "float64",   # opcional (20%) -1 a 1
    "tags":             "string",    # opcional (30%) — lista serializada
}

# ═══════════════════════════════════════════════════════════════
# NORMALIZACAO POR FONTE
# ═══════════════════════════════════════════════════════════════

def normalizar_batch(df):
    """Fonte batch — ja tem o esquema mais proximo do canonico."""
    df = df.copy()
    df["registo_id"] = df["transacao_id"]
    df["_fonte"] = "batch"
    # Campos de outras fontes ficam nulos
    df["canal"] = None
    df["is_late_arrival"] = None
    df["rating"] = None
    df["texto"] = None
    df["titulo"] = None
    df["sentiment_score"] = None
    df["tags"] = None
    return df

def normalizar_streaming(df):
    """
    Fonte streaming — usa 'valor' em vez de 'valor_total', tem 'canal' e
    'is_late_arrival' extra. Normaliza para o esquema canonico.
    """
    df = df.copy()
    df["registo_id"] = df["evento_id"]
    df["valor_total"] = pd.to_numeric(df.get("valor"), errors="coerce")
    df["_fonte"] = "streaming"
    # Preservar campos especificos do streaming
    df["canal"] = df.get("canal")
    df["is_late_arrival"] = df.get("is_late_arrival")
    # Campos de batch e reviews ficam nulos
    df["quantidade"] = None
    df["preco_unitario"] = None
    df["desconto"] = None
    df["rating"] = None
    df["texto"] = None
    df["titulo"] = None
    df["sentiment_score"] = None
    df["tags"] = None
    return df

def normalizar_nao_estruturado(df):
    """
    Fonte nao estruturada (reviews) — schema muito variavel.
    Preserva os campos proprios das reviews (rating, texto, titulo,
    sentiment_score, tags). Campos em falta ficam nulos.
    """
    df = df.copy()
    df["registo_id"] = df["review_id"]
    # Reviews nao tem valor_total, cliente_id nem campos de transacao
    df["valor_total"] = np.nan
    df["cliente_id"]  = None
    df["regiao"]      = df.get("cliente_regiao", pd.Series([None]*len(df)))
    df["estado"]      = None
    df["metodo_pagamento"] = None
    df["quantidade"] = None
    df["preco_unitario"] = None
    df["desconto"] = None
    df["canal"] = None
    df["is_late_arrival"] = None
    df["_fonte"] = "nao_estruturado"
    # Preservar campos proprios das reviews
    df["rating"]          = pd.to_numeric(df.get("rating"), errors="coerce")
    df["texto"]           = df.get("texto")
    df["titulo"]          = df.get("titulo")
    df["sentiment_score"] = pd.to_numeric(df.get("sentiment_score"), errors="coerce")
    # tags e uma lista — serializar para string separada por virgulas
    if "tags" in df.columns:
        df["tags"] = df["tags"].apply(
            lambda x: ",".join(x) if isinstance(x, list) else None
        )
    else:
        df["tags"] = None
    return df

# ═══════════════════════════════════════════════════════════════
# LEITURA DAS FONTES
# ═══════════════════════════════════════════════════════════════

def ler_batch(dataset):
    pasta = os.path.join(BRONZE_PATH, dataset, "batch")
    fns = glob.glob(os.path.join(pasta, "*.parquet"))
    if not fns:
        return pd.DataFrame()
    pasta_norm = pasta.replace("\\", "/")
    con = duckdb.connect()
    df = con.execute(f"SELECT * FROM read_parquet('{pasta_norm}/*.parquet')").df()
    con.close()
    return df

def ler_jsonl(pasta):
    fns = glob.glob(os.path.join(pasta, "*.jsonl"))
    if not fns:
        return pd.DataFrame()
    registos = []
    for fn in fns:
        with open(fn, encoding="utf-8") as fh:
            for linha in fh:
                linha = linha.strip()
                if linha:
                    try:
                        registos.append(json.loads(linha))
                    except json.JSONDecodeError:
                        pass  # linha malformada — ignorada (poderia ir p/ quarentena)
    return pd.DataFrame(registos)

def ler_streaming(dataset):
    return ler_jsonl(os.path.join(BRONZE_PATH, dataset, "streaming"))

def ler_nao_estruturado(dataset):
    return ler_jsonl(os.path.join(BRONZE_PATH, dataset, "nao_estruturado"))

# ═══════════════════════════════════════════════════════════════
# SCHEMA ENFORCEMENT + QUARENTENA
# ═══════════════════════════════════════════════════════════════

def aplicar_schema(df):
    """
    Aplica o schema canonico: selecciona colunas, converte tipos.
    Devolve (df_valido, df_quarentena).
    Regras de quarentena:
      - registo_id em falta
      - timestamp invalido
      - ano fora de [2020, 2030]
    """
    # Garantir que todas as colunas canonicas existem
    for col in SCHEMA_CANONICO:
        if col not in df.columns:
            df[col] = None

    df = df[list(SCHEMA_CANONICO.keys())].copy()

    # Conversao de tipos
    df["valor_total"] = pd.to_numeric(df["valor_total"], errors="coerce")
    for col in ["ano", "mes", "dia"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    # Regras de validacao
    motivos = pd.Series([""] * len(df), index=df.index)
    invalido = pd.Series([False] * len(df), index=df.index)

    sem_id = df["registo_id"].isna() | (df["registo_id"].astype(str).str.len() == 0)
    motivos = motivos.where(~sem_id, "registo_id em falta")
    invalido = invalido | sem_id

    ts_invalido = pd.to_datetime(df["timestamp"], errors="coerce").isna()
    motivos = motivos.where(~(ts_invalido & ~invalido), "timestamp invalido")
    invalido = invalido | ts_invalido

    ano_invalido = (df["ano"] < 2020) | (df["ano"] > 2030) | df["ano"].isna()
    motivos = motivos.where(~(ano_invalido & ~invalido), "ano fora do intervalo")
    invalido = invalido | ano_invalido

    df_valido = df[~invalido].copy()
    df_quar   = df[invalido].copy()
    if len(df_quar) > 0:
        df_quar["_motivo_quarentena"] = motivos[invalido].values
        df_quar["_timestamp_rejeicao"] = str(datetime.now())

    return df_valido, df_quar

def escrever_silver(dataset, df_valido, df_quar):
    silver_dir = os.path.join(SILVER_PATH, dataset, "transacoes")
    quar_dir   = os.path.join(SILVER_PATH, dataset, "_quarentena")
    os.makedirs(silver_dir, exist_ok=True)
    os.makedirs(quar_dir, exist_ok=True)

    for d in (silver_dir, quar_dir):
        for f in glob.glob(os.path.join(d, "*.parquet")):
            os.remove(f)

    # Converter colunas Int64 para int32 normal (compatibilidade Parquet)
    for col in ["ano", "mes", "dia"]:
        if col in df_valido.columns:
            df_valido[col] = df_valido[col].fillna(0).astype("int32")

    # Campos numericos nullable das fontes — manter como float (permite NaN)
    for col in ["quantidade", "preco_unitario", "desconto", "rating", "sentiment_score"]:
        if col in df_valido.columns:
            df_valido[col] = pd.to_numeric(df_valido[col], errors="coerce")

    # is_late_arrival booleano nullable — converter para string (evita problemas Parquet)
    if "is_late_arrival" in df_valido.columns:
        df_valido["is_late_arrival"] = df_valido["is_late_arrival"].map(
            {True: "true", False: "false"}
        ).where(df_valido["is_late_arrival"].notna(), None)

    # Garantir que colunas de texto sao string ou None
    for col in ["canal", "texto", "titulo", "tags"]:
        if col in df_valido.columns:
            df_valido[col] = df_valido[col].astype("object").where(
                df_valido[col].notna(), None
            )

    # Schema PyArrow explicito — garante tipos identicos em todos os chunks,
    # mesmo quando uma coluna e toda nulos num chunk (evita tipo NULL inferido)
    schema_pa = pa.schema([
        pa.field("registo_id",       pa.string()),
        pa.field("cliente_id",       pa.string()),
        pa.field("produto_id",       pa.string()),
        pa.field("regiao",           pa.string()),
        pa.field("categoria",        pa.string()),
        pa.field("estado",           pa.string()),
        pa.field("metodo_pagamento", pa.string()),
        pa.field("valor_total",      pa.float64()),
        pa.field("quantidade",       pa.float64()),
        pa.field("preco_unitario",   pa.float64()),
        pa.field("desconto",         pa.float64()),
        pa.field("timestamp",        pa.string()),
        pa.field("ano",              pa.int32()),
        pa.field("mes",              pa.int32()),
        pa.field("dia",              pa.int32()),
        pa.field("_fonte",           pa.string()),
        pa.field("canal",            pa.string()),
        pa.field("is_late_arrival",  pa.string()),
        pa.field("rating",           pa.float64()),
        pa.field("texto",            pa.string()),
        pa.field("titulo",           pa.string()),
        pa.field("sentiment_score",  pa.float64()),
        pa.field("tags",             pa.string()),
    ])

    # Escrever em chunks de 250k com schema explicito
    chunk = 250_000
    ordem_cols = [f.name for f in schema_pa]
    for i, start in enumerate(range(0, len(df_valido), chunk)):
        sub = df_valido.iloc[start:start + chunk][ordem_cols]
        table = pa.Table.from_pandas(sub, schema=schema_pa, preserve_index=False)
        pq.write_table(
            table,
            os.path.join(silver_dir, f"transacoes_{i:04d}.parquet"),
            compression="snappy",
            write_statistics=True,
        )

    if len(df_quar) > 0:
        df_quar.to_parquet(os.path.join(quar_dir, "quarentena.parquet"), index=False)

    mb = sum(os.path.getsize(os.path.join(silver_dir, f))
             for f in os.listdir(silver_dir) if f.endswith(".parquet")) / 1e6
    return mb

# ═══════════════════════════════════════════════════════════════
# PROCESSAR UM DATASET
# ═══════════════════════════════════════════════════════════════

def processar_dataset(dataset):
    log.info(f"\n[{dataset.upper()}]")

    # Ler e normalizar as 3 fontes
    df_batch  = ler_batch(dataset)
    df_stream = ler_streaming(dataset)
    df_review = ler_nao_estruturado(dataset)
    log.info(f"  Bronze: batch={len(df_batch):,} | stream={len(df_stream):,} | reviews={len(df_review):,}")

    frames = []
    if not df_batch.empty:
        frames.append(normalizar_batch(df_batch))
    if not df_stream.empty:
        frames.append(normalizar_streaming(df_stream))
    if not df_review.empty:
        frames.append(normalizar_nao_estruturado(df_review))

    if not frames:
        log.warning(f"  [{dataset}] sem dados na Bronze")
        return

    # Unir as 3 fontes
    df_unido = pd.concat(frames, ignore_index=True, sort=False)
    log.info(f"  Unido: {len(df_unido):,} registos")

    # Schema enforcement + quarentena
    df_valido, df_quar = aplicar_schema(df_unido)
    log.info(f"  Valido: {len(df_valido):,} | Quarentena: {len(df_quar):,}")

    if len(df_quar) > 0:
        motivos = df_quar["_motivo_quarentena"].value_counts().to_dict()
        log.info(f"  Motivos quarentena: {motivos}")

    # Escrever Silver
    mb = escrever_silver(dataset, df_valido, df_quar)
    log.info(f"  Silver escrita: {mb:.0f} MB")

    # Distribuicao por fonte na Silver
    dist = df_valido["_fonte"].value_counts().to_dict()
    log.info(f"  Distribuicao por fonte: {dist}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all")
    args = parser.parse_args()

    datasets = DATASETS if args.dataset == "all" else [args.dataset]

    print("=" * 60)
    print(f"  Silver — unificacao de 3 fontes × {len(datasets)} dataset(s)")
    print("=" * 60)

    t0 = time.perf_counter()
    for nome in datasets:
        processar_dataset(nome)
    log.info(f"\n[DONE] Silver concluida em {time.perf_counter()-t0:.0f}s")
    print(f"\n  Proximo: python 11_construir_matrices.py")
