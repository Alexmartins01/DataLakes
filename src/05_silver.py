"""
05_silver.py
Bronze -> Silver: schema enforcement, validacao, quarentena.
Define schemas PyArrow explícitos para cada dataset.
Registos invalidos sao movidos para data/quarentena/ com motivo.
"""
import os
import sys
import glob
import json
import logging
from datetime import datetime

import math
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from config import BASE_DIR

# ── Caminhos ────────────────────────────────────────────────
BRONZE_PATH     = os.path.join(BASE_DIR, "data", "bronze")
SILVER_PATH     = os.path.join(BASE_DIR, "data", "silver")
QUARENTENA_PATH = os.path.join(BASE_DIR, "data", "quarentena")
SCHEMA_PATH     = os.path.join(BASE_DIR, "schemas")

for p in [SILVER_PATH, QUARENTENA_PATH, SCHEMA_PATH]:
    os.makedirs(p, exist_ok=True)

# ── Logging ─────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            os.path.join(BASE_DIR, "silver_pipeline.log"), encoding="utf-8"
        ),
    ],
)
log = logging.getLogger("silver")

# ── Definicao de Schemas ────────────────────────────────────

SCHEMAS = {
    "transacoes": pa.schema([
        pa.field("transacao_id",     pa.string(),        nullable=False),
        pa.field("cliente_id",       pa.string(),        nullable=False),
        pa.field("produto_id",       pa.string(),        nullable=False),
        pa.field("regiao",           pa.string(),        nullable=False),
        pa.field("categoria",        pa.string(),        nullable=False),
        pa.field("quantidade",       pa.int32(),         nullable=False),
        pa.field("preco_unitario",   pa.float64(),       nullable=False),
        pa.field("desconto",         pa.float64(),       nullable=True),
        pa.field("valor_total",      pa.float64(),       nullable=False),
        pa.field("timestamp",        pa.timestamp("ms"), nullable=False),
        pa.field("ano",              pa.int32(),         nullable=False),
        pa.field("mes",              pa.int32(),         nullable=False),
        pa.field("dia",              pa.int32(),         nullable=True),
        pa.field("metodo_pagamento", pa.string(),        nullable=True),
        pa.field("estado",           pa.string(),        nullable=True),
    ]),

    "clientes": pa.schema([
        pa.field("cliente_id",   pa.string(), nullable=False),
        pa.field("nome",         pa.string(), nullable=False),
        pa.field("email",        pa.string(), nullable=False),
        pa.field("regiao",       pa.string(), nullable=False),
        pa.field("cidade",       pa.string(), nullable=True),
        pa.field("data_registo", pa.string(), nullable=True),
        pa.field("segmento",     pa.string(), nullable=True),
        pa.field("idade",        pa.int32(),  nullable=True),
    ]),

    "produtos": pa.schema([
        pa.field("produto_id",  pa.string(),  nullable=False),
        pa.field("nome",        pa.string(),  nullable=False),
        pa.field("categoria",   pa.string(),  nullable=False),
        pa.field("preco",       pa.float64(), nullable=False),
        pa.field("stock",       pa.int32(),   nullable=True),
        pa.field("fornecedor",  pa.string(),  nullable=True),
        pa.field("data_adicao", pa.string(),  nullable=True),
    ]),

    "reviews": pa.schema([
        pa.field("review_id",       pa.string(), nullable=False),
        pa.field("produto_id",      pa.string(), nullable=False),
        pa.field("cliente_id",      pa.string(), nullable=False),
        pa.field("categoria",       pa.string(), nullable=False),
        pa.field("rating",          pa.int32(),  nullable=False),
        pa.field("data",            pa.string(), nullable=True),
        pa.field("texto",           pa.string(), nullable=True),
        pa.field("ano",             pa.int32(),  nullable=True),
        # Campos opcionais -- schema evolution ready
        pa.field("titulo",          pa.string(),  nullable=True),
        pa.field("sentiment_score", pa.float64(), nullable=True),
        pa.field("sentiment",       pa.string(),  nullable=True),
    ]),

    "stream_eventos": pa.schema([
        pa.field("evento_id",       pa.string(),  nullable=False),
        pa.field("cliente_id",      pa.string(),  nullable=False),
        pa.field("produto_id",      pa.string(),  nullable=False),
        pa.field("regiao",          pa.string(),  nullable=False),
        pa.field("categoria",       pa.string(),  nullable=False),
        pa.field("valor",           pa.float64(), nullable=False),
        pa.field("quantidade",      pa.int32(),   nullable=True),
        pa.field("timestamp",       pa.string(),  nullable=False),
        pa.field("canal",           pa.string(),  nullable=True),
        pa.field("is_late_arrival", pa.bool_(),   nullable=True),
    ]),
}

# Regras de negocio por dataset
REGRAS_NEGOCIO = {
    "transacoes": [
        ("valor_total > 0",  lambda df: df["valor_total"] > 0,    "valor_total deve ser positivo"),
        ("quantidade > 0",   lambda df: df["quantidade"] > 0,     "quantidade deve ser positiva"),
        ("mes entre 1-12",   lambda df: df["mes"].between(1, 12), "mes fora do intervalo valido"),
        ("ano >= 2020",      lambda df: df["ano"] >= 2020,        "ano improvavel"),
    ],
    "clientes": [
        ("idade 0-120",      lambda df: df["idade"].between(0, 120), "idade fora do intervalo valido"),
    ],
    "produtos": [
        ("preco > 0",        lambda df: df["preco"] > 0,          "preco deve ser positivo"),
    ],
    "reviews": [
        ("rating 1-5",       lambda df: df["rating"].between(1, 5), "rating fora do intervalo valido"),
    ],
}

# ── Schema Evolution ─────────────────────────────────────────

def guardar_schema_json(nome, schema):
    schema_dict = {
        "versao": 1,
        "dataset": nome,
        "criado_em": datetime.now().isoformat(),
        "campos": [
            {"nome": f.name, "tipo": str(f.type), "nullable": f.nullable}
            for f in schema
        ],
    }
    path = os.path.join(SCHEMA_PATH, f"{nome}_schema.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(schema_dict, fh, indent=2, ensure_ascii=False)

def verificar_schema_evolution(nome, schema_actual):
    path = os.path.join(SCHEMA_PATH, f"{nome}_schema.json")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        schema_antigo = json.load(fh)
    campos_antigos = {c["nome"] for c in schema_antigo["campos"]}
    campos_actuais = {f.name for f in schema_actual}
    novos    = campos_actuais - campos_antigos
    removidos= campos_antigos - campos_actuais
    if novos:
        log.info(f"  [Schema Evolution] {nome}: campos novos: {novos}")
    if removidos:
        log.warning(f"  [Schema Evolution] {nome}: campos removidos: {removidos}")

# ── Validacao e Quarentena ───────────────────────────────────

def validar_e_separar(df, nome, schema):
    """
    Valida o DataFrame contra o schema e regras de negocio.
    Devolve (df_valido, df_invalido_com_motivo).
    """
    mask_invalido = pd.Series(False, index=df.index)
    motivos       = pd.Series("", index=df.index)

    # 1. Campos obrigatorios nulos
    for field in schema:
        if not field.nullable and field.name in df.columns:
            mask = df[field.name].isna()
            mask_invalido |= mask
            motivos[mask] += f"campo obrigatorio nulo: {field.name}; "

    # 2. Cast de tipos
    for field in schema:
        if field.name not in df.columns:
            continue
        try:
            if pa.types.is_integer(field.type):
                converted = pd.to_numeric(df[field.name], errors="coerce").astype("Int64")
                if not field.nullable:
                    mask = converted.isna() & ~df[field.name].isna()
                    mask_invalido |= mask
                    motivos[mask] += f"tipo incompativel: {field.name}; "
                df[field.name] = converted
            elif pa.types.is_floating(field.type):
                df[field.name] = pd.to_numeric(df[field.name], errors="coerce")
        except Exception as e:
            log.warning(f"  Cast falhou para {field.name}: {e}")

    # 3. Regras de negocio
    for _, condicao_fn, mensagem in REGRAS_NEGOCIO.get(nome, []):
        try:
            mask = ~condicao_fn(df).fillna(False)
            mask_invalido |= mask
            motivos[mask] += f"regra: {mensagem}; "
        except Exception:
            pass

    df_valido   = df[~mask_invalido].copy()
    df_invalido = df[mask_invalido].copy()
    df_invalido["_motivo_quarentena"]  = motivos[mask_invalido]
    df_invalido["_dataset"]            = nome
    df_invalido["_timestamp_rejeicao"] = datetime.now().isoformat()

    return df_valido, df_invalido

def guardar_quarentena(df_invalido, nome):
    if df_invalido.empty:
        return
    pasta = os.path.join(QUARENTENA_PATH, nome)
    os.makedirs(pasta, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(pasta, f"quarentena_{ts}.parquet")
    df_invalido.to_parquet(path, index=False)
    log.warning(f"  [Quarentena] {len(df_invalido):,} rejeitados -> {os.path.basename(path)}")

def escrever_silver(df_valido, nome, schema, partition_cols, row_group_size=50_000):
    cols_presentes = [f.name for f in schema if f.name in df_valido.columns]
    df_out   = df_valido[cols_presentes].copy()
    schema_r = pa.schema([f for f in schema if f.name in cols_presentes])

    # Converter colunas para string quando o schema define pa.string()
    # Necessario quando pandas tem datetime.date ou outros tipos nao-string
    import datetime as dt
    for field in schema_r:
        if pa.types.is_string(field.type) and field.name in df_out.columns:
            df_out[field.name] = df_out[field.name].apply(
                lambda x: x.isoformat() if isinstance(x, (dt.date, dt.datetime))
                else (str(x) if x is not None and not (isinstance(x, float) and math.isnan(x)) else None)
            )

    out      = os.path.join(SILVER_PATH, nome)
    table    = pa.Table.from_pandas(df_out, schema=schema_r, safe=False)
    pq.write_to_dataset(
        table, root_path=out,
        partition_cols=partition_cols,
        compression="snappy",
        write_statistics=True,
        row_group_size=row_group_size,
    )
    guardar_schema_json(nome, schema)

# ── Processamento por Dataset ────────────────────────────────

def processar_transacoes():
    log.info("[Silver] Transacoes...")
    ficheiros = glob.glob(os.path.join(BRONZE_PATH, "transacoes", "*.parquet"))
    if not ficheiros:
        log.warning("  Sem ficheiros na Bronze/transacoes.")
        return
    df = pd.concat([pd.read_parquet(f) for f in ficheiros], ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["ano"] = df["timestamp"].dt.year.astype("Int64")
    df["mes"] = df["timestamp"].dt.month.astype("Int64")
    df = df.drop_duplicates(subset=["transacao_id"])
    log.info(f"  Lidos: {len(df):,}")

    schema = SCHEMAS["transacoes"]
    verificar_schema_evolution("transacoes", schema)
    df_valido, df_invalido = validar_e_separar(df, "transacoes", schema)
    guardar_quarentena(df_invalido, "transacoes")
    escrever_silver(df_valido, "transacoes", schema, ["ano", "mes"])
    log.info(f"  [OK] {len(df_valido):,} validos | {len(df_invalido):,} quarentena")

def processar_clientes():
    log.info("[Silver] Clientes...")
    path = os.path.join(BRONZE_PATH, "clientes", "clientes.parquet")
    if not os.path.exists(path):
        log.warning("  Sem ficheiro na Bronze/clientes.")
        return
    df = pd.read_parquet(path).drop_duplicates(subset=["cliente_id"])
    log.info(f"  Lidos: {len(df):,}")

    schema = SCHEMAS["clientes"]
    verificar_schema_evolution("clientes", schema)
    df_valido, df_invalido = validar_e_separar(df, "clientes", schema)
    guardar_quarentena(df_invalido, "clientes")
    escrever_silver(df_valido, "clientes", schema, ["regiao"])
    log.info(f"  [OK] {len(df_valido):,} validos | {len(df_invalido):,} quarentena")

def processar_produtos():
    log.info("[Silver] Produtos...")
    path = os.path.join(BRONZE_PATH, "produtos", "produtos.parquet")
    if not os.path.exists(path):
        log.warning("  Sem ficheiro na Bronze/produtos.")
        return
    df = pd.read_parquet(path).drop_duplicates(subset=["produto_id"])
    log.info(f"  Lidos: {len(df):,}")

    schema = SCHEMAS["produtos"]
    verificar_schema_evolution("produtos", schema)
    df_valido, df_invalido = validar_e_separar(df, "produtos", schema)
    guardar_quarentena(df_invalido, "produtos")
    escrever_silver(df_valido, "produtos", schema, ["categoria"])
    log.info(f"  [OK] {len(df_valido):,} validos | {len(df_invalido):,} quarentena")

def processar_reviews():
    log.info("[Silver] Reviews...")
    ficheiros = glob.glob(os.path.join(BRONZE_PATH, "reviews", "*.jsonl"))
    if not ficheiros:
        log.warning("  Sem ficheiros na Bronze/reviews.")
        return
    df = pd.concat([pd.read_json(f, lines=True) for f in ficheiros], ignore_index=True)
    df["data"] = pd.to_datetime(df["data"], errors="coerce")
    df["ano"]  = df["data"].dt.year.astype("Int64")
    df = df.drop_duplicates(subset=["review_id"])
    log.info(f"  Lidos: {len(df):,}")

    schema = SCHEMAS["reviews"]
    verificar_schema_evolution("reviews", schema)
    df_valido, df_invalido = validar_e_separar(df, "reviews", schema)
    guardar_quarentena(df_invalido, "reviews")
    escrever_silver(df_valido, "reviews", schema, ["ano", "categoria"], row_group_size=25_000)
    log.info(f"  [OK] {len(df_valido):,} validos | {len(df_invalido):,} quarentena")

def processar_stream():
    log.info("[Silver] Stream eventos...")
    # Tenta Delta primeiro, depois JSON raw
    ficheiros = glob.glob(
        os.path.join(BRONZE_PATH, "stream_delta", "**", "*.parquet"), recursive=True
    )
    if ficheiros:
        df = pd.concat([pd.read_parquet(f) for f in ficheiros], ignore_index=True)
    else:
        ficheiros = glob.glob(os.path.join(BRONZE_PATH, "stream_input", "*.json"))
        if not ficheiros:
            log.warning("  Sem dados de stream na Bronze.")
            return
        df = pd.concat([pd.read_json(f, lines=True) for f in ficheiros], ignore_index=True)

    df = df.drop_duplicates(subset=["evento_id"])
    log.info(f"  Lidos: {len(df):,}")

    schema = SCHEMAS["stream_eventos"]
    verificar_schema_evolution("stream_eventos", schema)
    df_valido, df_invalido = validar_e_separar(df, "stream_eventos", schema)
    guardar_quarentena(df_invalido, "stream_eventos")

    # Adicionar coluna canal se nao existir (stream pode ter schema variavel)
    if "regiao" not in df_valido.columns:
        df_valido["regiao"] = "desconhecido"
    if "canal" not in df_valido.columns:
        df_valido["canal"] = "desconhecido"

    escrever_silver(df_valido, "stream_eventos", schema, ["regiao", "canal"])
    log.info(f"  [OK] {len(df_valido):,} validos | {len(df_invalido):,} quarentena")

# ── Relatorio Final ──────────────────────────────────────────

def relatorio_final():
    log.info("\n--- RELATORIO SILVER ---")
    datasets = ["transacoes", "clientes", "produtos", "reviews", "stream_eventos"]
    for nome in datasets:
        path_s = os.path.join(SILVER_PATH, nome)
        path_q = os.path.join(QUARENTENA_PATH, nome)
        n_v = sum(
            pq.read_metadata(f).num_rows
            for f in glob.glob(os.path.join(path_s, "**", "*.parquet"), recursive=True)
            if os.path.exists(path_s)
        ) if os.path.exists(path_s) else 0
        n_q = sum(
            pq.read_metadata(f).num_rows
            for f in glob.glob(os.path.join(path_q, "*.parquet"))
            if os.path.exists(path_q)
        ) if os.path.exists(path_q) else 0
        total  = n_v + n_q
        pct_ok = (n_v / total * 100) if total > 0 else 0
        log.info(f"  {nome:<20}: {n_v:>8,} validos | {n_q:>6,} quarentena | {pct_ok:.1f}% qualidade")

# ── MAIN ─────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  Silver -- Schema Enforcement + Quarentena")
    print("=" * 55)

    # Suporte a data/raw/ como Bronze (compatibilidade com scripts anteriores)
    if not os.path.exists(BRONZE_PATH):
        raw_path = os.path.join(BASE_DIR, "data", "raw")
        if os.path.exists(raw_path):
            log.info("  Bronze nao encontrada. A usar data/raw/ como Bronze.")
            BRONZE_PATH = raw_path
        else:
            log.error("  Sem dados na Bronze. Corre primeiro os scripts 02, 03 e 04.")
            sys.exit(1)

    processar_transacoes()
    processar_clientes()
    processar_produtos()
    processar_reviews()
    processar_stream()
    relatorio_final()

    print("\n  [DONE] Silver completa.")
    print("  Proximo passo: python 06_gold.py")