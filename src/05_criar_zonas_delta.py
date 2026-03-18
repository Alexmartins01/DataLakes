"""
05_criar_zonas_delta.py
Processa raw → curated → analytics usando PyArrow + DuckDB.
Substitui Delta Lake (incompatível com Windows sem hadoop.dll correcto).
Demonstra as mesmas tecnicas: particionamento, indexacao, compressao.
"""
import os
import sys
import glob
import json
import time

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import duckdb

from config import (RAW_PATH, CURATED_PATH, ANALYTICS_PATH)

# ── Utilitario: tamanho de pasta ────────────────────────────

def tamanho_pasta_mb(path):
    total = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, files in os.walk(path)
        for f in files
    )
    return total / 1e6

# ── RAW → CURATED: Transacoes ───────────────────────────────

def raw_para_curated_transacoes():
    print("  [Curated] Transacoes: Parquet raw → particionado por ano/mes...")
    t0 = time.time()

    ficheiros = glob.glob(os.path.join(RAW_PATH, "transacoes", "*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in ficheiros], ignore_index=True)

    # Limpeza
    df = df[df["valor_total"] > 0].drop_duplicates(subset=["transacao_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["ano"] = df["timestamp"].dt.year
    df["mes"] = df["timestamp"].dt.month

    out = os.path.join(CURATED_PATH, "transacoes")
    os.makedirs(out, exist_ok=True)

    # Escrever com particionamento por ano e mes (range partitioning)
    table = pa.Table.from_pandas(df)
    pq.write_to_dataset(
        table,
        root_path=out,
        partition_cols=["ano", "mes"],
        compression="snappy",
        use_dictionary=True,
        write_statistics=True,       # estatisticas min/max por coluna (indexacao)
        row_group_size=50_000,
    )

    n_parts = len(glob.glob(os.path.join(out, "**", "*.parquet"), recursive=True))
    mb = tamanho_pasta_mb(out)
    print(f"  [OK] {len(df):,} linhas → {n_parts} ficheiros particionados")
    print(f"       Tamanho: {mb:.1f} MB  |  Tempo: {time.time()-t0:.1f}s")
    return out

# ── RAW → CURATED: Reviews ──────────────────────────────────

def raw_para_curated_reviews():
    print("  [Curated] Reviews: JSONL → particionado por ano/categoria...")
    t0 = time.time()

    ficheiros = glob.glob(os.path.join(RAW_PATH, "reviews", "*.jsonl"))
    dfs = []
    for f in ficheiros:
        df_chunk = pd.read_json(f, lines=True)
        dfs.append(df_chunk)
    df = pd.concat(dfs, ignore_index=True)

    # Normalizar campos
    df["data"] = pd.to_datetime(df["data"], errors="coerce")
    df["ano"]  = df["data"].dt.year.astype("Int64")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").astype("Int64")

    # Manter só colunas essenciais (schema inconsistente — seleccionar o que existe)
    cols = ["review_id", "produto_id", "cliente_id", "categoria",
            "rating", "data", "texto", "ano"]
    for col in ["titulo", "sentiment_score", "sentiment"]:
        if col in df.columns:
            cols.append(col)
    df = df[[c for c in cols if c in df.columns]].dropna(subset=["review_id"])

    out = os.path.join(CURATED_PATH, "reviews")
    os.makedirs(out, exist_ok=True)

    table = pa.Table.from_pandas(df)
    pq.write_to_dataset(
        table,
        root_path=out,
        partition_cols=["ano", "categoria"],
        compression="snappy",
        write_statistics=True,
        row_group_size=25_000,
    )

    n_parts = len(glob.glob(os.path.join(out, "**", "*.parquet"), recursive=True))
    mb = tamanho_pasta_mb(out)
    print(f"  [OK] {len(df):,} reviews → {n_parts} ficheiros particionados")
    print(f"       Tamanho: {mb:.1f} MB  |  Tempo: {time.time()-t0:.1f}s")
    return out

# ── CURATED → ANALYTICS (com DuckDB) ────────────────────────

def curated_para_analytics(path_transacoes):
    print("  [Analytics] A criar tabelas de factos com DuckDB...")
    t0 = time.time()

    os.makedirs(ANALYTICS_PATH, exist_ok=True)
    con = duckdb.connect()

    # Registar dataset particionado
    con.execute(f"""
        CREATE VIEW transacoes AS
        SELECT * FROM read_parquet('{path_transacoes}/**/*.parquet',
                                    hive_partitioning=true)
    """)

    # Fact: vendas mensais por regiao e categoria
    print("  [Analytics] fact_vendas_mensal...")
    df_vendas = con.execute("""
        SELECT
            ano, mes, regiao, categoria,
            COUNT(*)                    AS n_transacoes,
            SUM(valor_total)            AS volume_vendas,
            AVG(valor_total)            AS ticket_medio,
            SUM(quantidade)             AS unidades_vendidas
        FROM transacoes
        WHERE estado = 'Concluida'
        GROUP BY ano, mes, regiao, categoria
        ORDER BY ano, mes
    """).df()

    out_vendas = os.path.join(ANALYTICS_PATH, "fact_vendas_mensal")
    os.makedirs(out_vendas, exist_ok=True)
    table = pa.Table.from_pandas(df_vendas)
    pq.write_to_dataset(table, root_path=out_vendas,
                        partition_cols=["ano", "mes"], compression="snappy")
    print(f"  [OK] fact_vendas_mensal: {len(df_vendas):,} linhas")

    # Fact: performance por produto
    print("  [Analytics] fact_performance_produto...")
    df_prod = con.execute("""
        SELECT
            produto_id, categoria, ano,
            COUNT(*)        AS n_vendas,
            SUM(valor_total) AS receita,
            AVG(desconto)   AS desconto_medio
        FROM transacoes
        WHERE estado = 'Concluida'
        GROUP BY produto_id, categoria, ano
        ORDER BY receita DESC
    """).df()

    out_prod = os.path.join(ANALYTICS_PATH, "fact_performance_produto")
    os.makedirs(out_prod, exist_ok=True)
    table = pa.Table.from_pandas(df_prod)
    pq.write_to_dataset(table, root_path=out_prod,
                        partition_cols=["ano", "categoria"], compression="snappy")
    print(f"  [OK] fact_performance_produto: {len(df_prod):,} linhas")

    con.close()
    print(f"       Tempo total analytics: {time.time()-t0:.1f}s")

# ── RESUMO FINAL ─────────────────────────────────────────────

def mostrar_resumo():
    print("\n--- RESUMO DO LAGO ---")
    zonas = [
        ("Raw",       RAW_PATH),
        ("Curated",   CURATED_PATH),
        ("Analytics", ANALYTICS_PATH),
    ]
    for nome, path in zonas:
        if os.path.exists(path):
            mb = tamanho_pasta_mb(path)
            n  = sum(1 for dp, _, fs in os.walk(path)
                     for f in fs if f.endswith(".parquet"))
            print(f"  {nome:<12}: {mb:>8.1f} MB  |  {n} ficheiros Parquet")
        else:
            print(f"  {nome:<12}: (vazio)")

    print("\n  Stack utilizado:")
    print("  - Storage:      Parquet particionado (PyArrow)")
    print("  - Compressao:   Snappy")
    print("  - Indexacao:    Estatisticas min/max por row group")
    print("  - Analytics:    DuckDB (SQL sobre Parquet)")
    print("\n  [DONE] Lago pronto para benchmarks!")
    print("  Proximo passo: python 06_benchmark_queries.py")

# ── MAIN ─────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  Lago de Dados — Raw → Curated → Analytics")
    print("  (PyArrow + DuckDB — sem dependencias nativas)")
    print("=" * 55)

    for path in [CURATED_PATH, ANALYTICS_PATH]:
        os.makedirs(path, exist_ok=True)

    print("\n--- RAW → CURATED ---")
    path_trx = raw_para_curated_transacoes()
    raw_para_curated_reviews()

    print("\n--- CURATED → ANALYTICS ---")
    curated_para_analytics(path_trx)

    mostrar_resumo()