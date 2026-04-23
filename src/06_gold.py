"""
06_gold.py
Silver -> Gold: tabelas de factos com upsert continuo.
Os dados sao actualizados incrementalmente -- novos registos sao
inseridos e registos existentes sao actualizados se mudarem.
As tecnicas avancadas de particao e indexacao serao aplicadas
aqui numa fase posterior (07_tecnicas_avancadas.py).
"""
import os
import sys
import glob
import logging
from datetime import datetime

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import duckdb

from config import BASE_DIR

# ── Caminhos ────────────────────────────────────────────────
SILVER_PATH = os.path.join(BASE_DIR, "data", "silver")
GOLD_PATH   = os.path.join(BASE_DIR, "data", "gold")

os.makedirs(GOLD_PATH, exist_ok=True)

# ── Logging ─────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            os.path.join(BASE_DIR, "gold_pipeline.log"), encoding="utf-8"
        ),
    ],
)
log = logging.getLogger("gold")

# ── Upsert via DuckDB ────────────────────────────────────────

def ler_silver(nome, **kwargs):
    """Le todos os Parquet de uma tabela Silver via DuckDB com hive_partitioning."""
    pasta = os.path.join(SILVER_PATH, nome)
    ficheiros = glob.glob(os.path.join(pasta, "**", "*.parquet"), recursive=True)
    if not ficheiros:
        log.warning(f"  Sem dados Silver para {nome}.")
        return pd.DataFrame()
    # Usar DuckDB com hive_partitioning para recuperar colunas de particao
    # (ano, mes, regiao, etc. ficam codificadas no caminho das pastas)
    # Normalizar caminho para DuckDB (barras para a frente, mesmo no Windows)
    pasta_norm = pasta.replace("\\", "/").replace("\\", "/")
    con = duckdb.connect()
    try:
        df = con.execute(f"""
            SELECT * FROM read_parquet('{pasta_norm}/**/*.parquet',
                                        hive_partitioning=true)
        """).df()
        log.info(f"  {nome}: {len(df):,} linhas lidas (hive partitioning)")
    except Exception as e:
        log.warning(f"  Hive partitioning falhou ({e}), a usar leitura directa...")
        df = pd.concat([pd.read_parquet(f) for f in ficheiros], ignore_index=True)
    finally:
        con.close()
    return df

def upsert_parquet(df_novo, pasta_gold, chave, partition_cols=None,
                   row_group_size=50_000):
    """
    Upsert de df_novo na tabela Gold em pasta_gold.
    Logica:
      1. Le dados existentes (se existirem)
      2. Faz merge com df_novo pela chave
      3. Registos novos sao inseridos
      4. Registos existentes sao actualizados (o novo substitui o antigo)
      5. Reescreve a tabela completa (por particao afectada)
    """
    os.makedirs(pasta_gold, exist_ok=True)
    ficheiros_existentes = glob.glob(
        os.path.join(pasta_gold, "**", "*.parquet"), recursive=True
    )

    if ficheiros_existentes:
        df_existente = pd.concat(
            [pd.read_parquet(f) for f in ficheiros_existentes], ignore_index=True
        )
        n_antes = len(df_existente)

        # Upsert: remover registos antigos que existem no novo batch
        chaves_novas = set(df_novo[chave].astype(str))
        df_manter    = df_existente[~df_existente[chave].astype(str).isin(chaves_novas)]
        df_final     = pd.concat([df_manter, df_novo], ignore_index=True)

        n_inseridos  = len(df_novo) - (n_antes - len(df_manter))
        n_actualizados = n_antes - len(df_manter)
        log.info(f"    Upsert: {n_inseridos:,} inseridos | {n_actualizados:,} actualizados")
    else:
        df_final = df_novo.copy()
        log.info(f"    Carga inicial: {len(df_final):,} registos")

    df_final["_gold_updated_at"] = datetime.now().isoformat()

    table = pa.Table.from_pandas(df_final, preserve_index=False)
    write_kwargs = dict(
        compression="snappy",
        write_statistics=True,
        row_group_size=row_group_size,
    )
    if partition_cols:
        pq.write_to_dataset(
            table, root_path=pasta_gold,
            partition_cols=partition_cols,
            existing_data_behavior="overwrite_or_ignore",
            **write_kwargs,
        )
    else:
        pq.write_table(
            table,
            os.path.join(pasta_gold, "data.parquet"),
            **write_kwargs,
        )

    return len(df_final)

# ── Tabelas Gold ─────────────────────────────────────────────

def gold_fact_vendas_mensal():
    """
    Agrega transacoes por ano/mes/regiao/categoria.
    Actualizada via upsert quando chegam novas transacoes.
    Chave: ano + mes + regiao + categoria (chave composta).
    """
    log.info("[Gold] fact_vendas_mensal...")

    df = ler_silver("transacoes")
    if df.empty:
        return

    # Usar DuckDB para agregar eficientemente
    con = duckdb.connect()
    con.register("transacoes", df)

    df_agg = con.execute("""
        SELECT
            ano,
            mes,
            regiao,
            categoria,
            COUNT(*)                AS n_transacoes,
            SUM(valor_total)        AS volume_vendas,
            AVG(valor_total)        AS ticket_medio,
            SUM(quantidade)         AS unidades_vendidas,
            COUNT(DISTINCT cliente_id) AS clientes_unicos,
            SUM(CASE WHEN estado = 'Cancelada' THEN 1 ELSE 0 END) AS n_canceladas,
            SUM(CASE WHEN estado = 'Devolvida' THEN 1 ELSE 0 END) AS n_devolvidas
        FROM transacoes
        WHERE valor_total > 0
        GROUP BY ano, mes, regiao, categoria
        ORDER BY ano, mes
    """).df()
    con.close()

    # Chave composta para upsert
    df_agg["_chave"] = (
        df_agg["ano"].astype(str) + "_" +
        df_agg["mes"].astype(str) + "_" +
        df_agg["regiao"] + "_" +
        df_agg["categoria"]
    )

    pasta = os.path.join(GOLD_PATH, "fact_vendas_mensal")
    n = upsert_parquet(df_agg, pasta, "_chave", partition_cols=["ano", "mes"])
    log.info(f"  [OK] fact_vendas_mensal: {n:,} linhas na Gold")

def gold_fact_performance_produto():
    """
    Performance por produto e ano.
    Chave: produto_id + ano.
    """
    log.info("[Gold] fact_performance_produto...")

    df = ler_silver("transacoes")
    if df.empty:
        return

    con = duckdb.connect()
    con.register("transacoes", df)

    df_agg = con.execute("""
        SELECT
            produto_id,
            categoria,
            ano,
            COUNT(*)            AS n_vendas,
            SUM(valor_total)    AS receita_total,
            AVG(valor_total)    AS preco_medio_venda,
            AVG(desconto)       AS desconto_medio,
            SUM(quantidade)     AS unidades_vendidas,
            COUNT(DISTINCT cliente_id) AS clientes_unicos
        FROM transacoes
        WHERE estado = 'Concluida'
        GROUP BY produto_id, categoria, ano
        ORDER BY receita_total DESC
    """).df()
    con.close()

    df_agg["_chave"] = df_agg["produto_id"] + "_" + df_agg["ano"].astype(str)

    pasta = os.path.join(GOLD_PATH, "fact_performance_produto")
    n = upsert_parquet(df_agg, pasta, "_chave", partition_cols=["ano", "categoria"])
    log.info(f"  [OK] fact_performance_produto: {n:,} linhas na Gold")

def gold_dim_clientes():
    """
    Dimensao clientes enriquecida com metricas de comportamento.
    Chave: cliente_id (upsert por cliente).
    """
    log.info("[Gold] dim_clientes...")

    df_clientes   = ler_silver("clientes")
    df_transacoes = ler_silver("transacoes")
    if df_clientes.empty:
        return

    if not df_transacoes.empty:
        con = duckdb.connect()
        con.register("clientes", df_clientes)
        con.register("transacoes", df_transacoes)

        df_enriquecido = con.execute("""
            SELECT
                c.cliente_id,
                c.nome,
                c.email,
                c.regiao,
                c.cidade,
                c.segmento,
                c.idade,
                COUNT(t.transacao_id)   AS total_transacoes,
                SUM(t.valor_total)      AS valor_total_gasto,
                AVG(t.valor_total)      AS ticket_medio,
                MAX(t.timestamp)        AS ultima_compra,
                MIN(t.timestamp)        AS primeira_compra
            FROM clientes c
            LEFT JOIN transacoes t ON c.cliente_id = t.cliente_id
                AND t.estado = 'Concluida'
            GROUP BY c.cliente_id, c.nome, c.email, c.regiao,
                     c.cidade, c.segmento, c.idade
        """).df()
        con.close()
    else:
        df_enriquecido = df_clientes.copy()

    pasta = os.path.join(GOLD_PATH, "dim_clientes")
    n = upsert_parquet(df_enriquecido, pasta, "cliente_id", partition_cols=["regiao"])
    log.info(f"  [OK] dim_clientes: {n:,} linhas na Gold")

def gold_fact_sentiment_reviews():
    """
    Agrega sentimento das reviews por produto e mes.
    Chave: produto_id + ano + mes.
    """
    log.info("[Gold] fact_sentiment_reviews...")

    df = ler_silver("reviews")
    if df.empty:
        return

    con = duckdb.connect()
    con.register("reviews", df)

    df_agg = con.execute("""
        SELECT
            produto_id,
            categoria,
            ano,
            CAST(strftime(data::TIMESTAMP, '%m') AS INTEGER) AS mes,
            COUNT(*)                    AS n_reviews,
            AVG(rating)                 AS rating_medio,
            SUM(CASE WHEN rating >= 4 THEN 1 ELSE 0 END) AS n_positivas,
            SUM(CASE WHEN rating <= 2 THEN 1 ELSE 0 END) AS n_negativas,
            AVG(sentiment_score)        AS sentiment_medio
        FROM reviews
        WHERE produto_id IS NOT NULL
        GROUP BY produto_id, categoria, ano,
                 CAST(strftime(data::TIMESTAMP, '%m') AS INTEGER)
        ORDER BY ano, mes
    """).df()
    con.close()

    df_agg["_chave"] = (
        df_agg["produto_id"] + "_" +
        df_agg["ano"].astype(str) + "_" +
        df_agg["mes"].astype(str)
    )

    pasta = os.path.join(GOLD_PATH, "fact_sentiment_reviews")
    n = upsert_parquet(df_agg, pasta, "_chave", partition_cols=["ano", "categoria"])
    log.info(f"  [OK] fact_sentiment_reviews: {n:,} linhas na Gold")

# ── Relatorio Final ──────────────────────────────────────────

def relatorio_final():
    log.info("\n--- RELATORIO GOLD ---")
    tabelas = [
        "fact_vendas_mensal",
        "fact_performance_produto",
        "dim_clientes",
        "fact_sentiment_reviews",
    ]
    total_mb = 0
    for nome in tabelas:
        pasta = os.path.join(GOLD_PATH, nome)
        if not os.path.exists(pasta):
            continue
        ficheiros = glob.glob(os.path.join(pasta, "**", "*.parquet"), recursive=True)
        if not ficheiros:
            continue
        n_rows = sum(pq.read_metadata(f).num_rows for f in ficheiros)
        mb = sum(os.path.getsize(f) for f in ficheiros) / 1e6
        total_mb += mb
        log.info(f"  {nome:<30}: {n_rows:>8,} linhas | {mb:>6.1f} MB")
    log.info(f"  {'TOTAL Gold':<30}: {total_mb:>6.1f} MB")
    log.info(f"\n  Pronto para tecnicas avancadas em 07_tecnicas_avancadas.py")

# ── MAIN ─────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  Gold -- Tabelas de Factos com Upsert")
    print("=" * 55)

    if not os.path.exists(SILVER_PATH):
        log.error("  Sem dados na Silver. Corre primeiro o script 05_silver.py.")
        sys.exit(1)

    gold_fact_vendas_mensal()
    gold_fact_performance_produto()
    gold_dim_clientes()
    gold_fact_sentiment_reviews()
    relatorio_final()

    print("\n  [DONE] Gold completa.")
    print("  Proximo passo: python 07_tecnicas_avancadas.py")