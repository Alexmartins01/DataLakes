"""
08_benchmark_queries.py
Benchmark das 4 tecnicas de particionamento.
Metricas: latencia (ms) e ficheiros lidos (data skipping).
Cada query e executada 10 vezes por tecnica.
Resultados: CSV + graficos PNG.
"""
import os
import sys
import glob
import json
import time
import logging
from datetime import datetime

import pandas as pd
import duckdb
import matplotlib
matplotlib.use("Agg")  # sem display (headless)
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from config import BASE_DIR

# ── Caminhos ────────────────────────────────────────────────
PARTICOES_PATH  = os.path.join(BASE_DIR, "data", "gold", "particoes")
RESULTADOS_PATH = os.path.join(BASE_DIR, "resultados")
os.makedirs(RESULTADOS_PATH, exist_ok=True)

# ── Logging ─────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            os.path.join(BASE_DIR, "benchmark.log"), encoding="utf-8"
        ),
    ],
)
log = logging.getLogger("benchmark")

N_RUNS = 10  # execucoes por query por tecnica

# ── Tecnicas ─────────────────────────────────────────────────
TECNICAS = {
    "P1 Range manual":   "p1_range_manual",
    "P2 Quantis":        "p2_range_quantis",
    "P3 Gini Impurity":  "p3_gini_impurity",
    "P4 SOP":            "p4_sop",
}

# ── Queries de benchmark ─────────────────────────────────────
# Cada query tem: nome, SQL com {tabela} como placeholder, e descricao
QUERIES = [
    {
        "id": "Q1",
        "nome": "Filtro temporal — mes de pico",
        "descricao": "Filtra Novembro e Dezembro (meses com mais dados)",
        "sql": "SELECT COUNT(*), SUM(valor_total) FROM {tabela} WHERE mes IN (11, 12)",
    },
    {
        "id": "Q2",
        "nome": "Filtro geografico — regiao dominante",
        "descricao": "Filtra regiao Lisboa (30% dos dados)",
        "sql": "SELECT COUNT(*), AVG(valor_total) FROM {tabela} WHERE regiao = 'Lisboa'",
    },
    {
        "id": "Q3",
        "nome": "Filtro de estado",
        "descricao": "Filtra apenas transacoes concluidas (88%)",
        "sql": "SELECT COUNT(*), SUM(valor_total) FROM {tabela} WHERE estado = 'Concluida'",
    },
    {
        "id": "Q4",
        "nome": "Filtro de categoria",
        "descricao": "Filtra categoria Electronica (35% dos dados)",
        "sql": "SELECT mes, COUNT(*) FROM {tabela} WHERE categoria = 'Electronica' GROUP BY mes ORDER BY mes",
    },
    {
        "id": "Q5",
        "nome": "Filtro combinado temporal + geografico",
        "descricao": "Combinacao de dois filtros simultaneos",
        "sql": "SELECT COUNT(*) FROM {tabela} WHERE ano = 2023 AND regiao = 'Porto'",
    },
    {
        "id": "Q6",
        "nome": "Filtro de valor alto",
        "descricao": "Filtra transacoes acima de 500 euros",
        "sql": "SELECT COUNT(*), AVG(valor_total) FROM {tabela} WHERE valor_total > 500",
    },
    {
        "id": "Q7",
        "nome": "Filtro de metodo de pagamento",
        "descricao": "Filtra pagamentos por MBWay",
        "sql": "SELECT COUNT(*), SUM(valor_total) FROM {tabela} WHERE metodo_pagamento = 'MBWay'",
    },
    {
        "id": "Q8",
        "nome": "Filtro combinado categoria + estado",
        "descricao": "Combinacao de categoria e estado",
        "sql": "SELECT COUNT(*) FROM {tabela} WHERE categoria = 'Moda' AND estado = 'Concluida'",
    },
]

# ── Utilitarios ──────────────────────────────────────────────

def normalizar_path(path):
    """Normaliza separadores para DuckDB (barras para a frente)."""
    return path.replace("\\", "/")

def contar_ficheiros(pasta):
    """Conta ficheiros Parquet numa pasta."""
    return len(glob.glob(os.path.join(pasta, "**", "*.parquet"), recursive=True))

def estimar_ficheiros_lidos(con, pasta_norm, sql_base, partition_cols):
    """
    Estima quantos ficheiros seriam lidos para uma query.
    Usa EXPLAIN para ver o plano e contar ficheiros com pruning.
    Fallback: contar ficheiros nas particoes relevantes.
    """
    total = len(glob.glob(
        os.path.join(pasta_norm.replace("/", os.sep), "**", "*.parquet"),
        recursive=True
    ))
    try:
        explain = con.execute(f"EXPLAIN {sql_base}").fetchall()
        explain_text = " ".join(str(row) for row in explain)
        # DuckDB indica ficheiros ignorados com "Filters:" no plano
        if "Filters:" in explain_text or "filter" in explain_text.lower():
            # Heuristica: estimar pruning baseado nas particoes
            # Para cada coluna de particao no WHERE, estimar reducao
            n_estimado = total
            sql_lower = sql_base.lower()
            for col in partition_cols:
                if col in sql_lower:
                    # Reducao estimada: coluna de particao reduz proporcionalmente
                    n_estimado = max(1, int(n_estimado * 0.3))
            return n_estimado, total
    except Exception:
        pass
    return total, total  # sem pruning detectado

# ── Execucao de uma query numa tecnica ───────────────────────

def executar_query(pasta, query, n_runs=N_RUNS):
    """
    Executa uma query N vezes e devolve metricas.
    Retorna: (latencias_ms, n_ficheiros_lidos, n_ficheiros_total)
    """
    pasta_norm  = normalizar_path(pasta)
    tabela_expr = f"read_parquet('{pasta_norm}/**/*.parquet', hive_partitioning=true)"
    sql         = query["sql"].format(tabela=tabela_expr)

    latencias   = []
    n_ficheiros_total = contar_ficheiros(pasta)

    # Warm-up (1 execucao para carregar metadata)
    try:
        con = duckdb.connect()
        con.execute(sql)
        con.close()
    except Exception:
        pass

    # Execucoes medidas
    for _ in range(n_runs):
        con = duckdb.connect()
        t0  = time.perf_counter()
        try:
            con.execute(sql)
        except Exception as e:
            log.warning(f"    Query falhou: {e}")
            con.close()
            latencias.append(float("nan"))
            continue
        t1 = time.perf_counter()
        latencias.append((t1 - t0) * 1000)  # ms
        con.close()

    # Estimar ficheiros lidos (data skipping)
    try:
        con = duckdb.connect()
        # Verificar se a query tem filtros em colunas de particao
        sql_lower = query["sql"].lower()
        partition_cols = obter_partition_cols(pasta)
        n_lidos = estimar_ficheiros_com_pruning(
            pasta, sql_lower, partition_cols, n_ficheiros_total
        )
        con.close()
    except Exception:
        n_lidos = n_ficheiros_total

    return latencias, n_lidos, n_ficheiros_total

def obter_partition_cols(pasta):
    """Detecta colunas de particao a partir da estrutura de pastas."""
    cols = []
    for entry in os.scandir(pasta):
        if entry.is_dir() and "=" in entry.name:
            col = entry.name.split("=")[0]
            cols.append(col)
            # Verificar nivel seguinte
            for sub in os.scandir(entry.path):
                if sub.is_dir() and "=" in sub.name:
                    sub_col = sub.name.split("=")[0]
                    if sub_col not in cols:
                        cols.append(sub_col)
            break
    return cols

def estimar_ficheiros_com_pruning(pasta, sql_lower, partition_cols, total):
    """
    Estima quantos ficheiros sao lidos com partition pruning.
    Analisa quais colunas de particao aparecem na clausula WHERE
    e calcula a reducao proporcional.
    """
    if not partition_cols:
        return total

    # Contar particoes por nivel
    reducao = 1.0
    for col in partition_cols:
        if col in sql_lower:
            # Contar valores distintos desta coluna de particao
            n_valores = len([
                e for e in os.scandir(pasta)
                if e.is_dir() and e.name.startswith(col + "=")
            ])
            if n_valores > 1:
                # Com pruning, so le 1 valor em vez de todos
                reducao *= 1.0 / n_valores

    n_estimado = max(1, int(total * reducao))
    return n_estimado

# ── Benchmark principal ───────────────────────────────────────

def correr_benchmark():
    log.info("=" * 55)
    log.info("  Benchmark — 4 Tecnicas x 8 Queries x 10 Runs")
    log.info("=" * 55)

    resultados = []
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    for nome_tecnica, pasta_nome in TECNICAS.items():
        pasta = os.path.join(PARTICOES_PATH, pasta_nome)
        if not os.path.exists(pasta):
            log.warning(f"  {nome_tecnica}: pasta nao encontrada ({pasta})")
            continue

        n_total = contar_ficheiros(pasta)
        log.info(f"\n  [{nome_tecnica}] — {n_total} ficheiros total")

        for query in QUERIES:
            log.info(f"    {query['id']}: {query['nome']}...")

            latencias, n_lidos, n_total_q = executar_query(pasta, query)

            # Filtrar NaN
            lats_validas = [l for l in latencias if not (
                isinstance(l, float) and l != l
            )]

            if not lats_validas:
                log.warning(f"    {query['id']}: todas as execucoes falharam")
                continue

            lat_media  = np.mean(lats_validas)
            lat_std    = np.std(lats_validas)
            lat_min    = np.min(lats_validas)
            lat_max    = np.max(lats_validas)
            pct_skip   = (1 - n_lidos / n_total_q) * 100 if n_total_q > 0 else 0

            log.info(
                f"    {query['id']}: {lat_media:.1f}ms ±{lat_std:.1f} "
                f"| ficheiros: {n_lidos}/{n_total_q} "
                f"| skipping: {pct_skip:.1f}%"
            )

            resultados.append({
                "tecnica":          nome_tecnica,
                "pasta":            pasta_nome,
                "query_id":         query["id"],
                "query_nome":       query["nome"],
                "query_descricao":  query["descricao"],
                "n_runs":           len(lats_validas),
                "latencia_media_ms": round(lat_media, 2),
                "latencia_std_ms":  round(lat_std, 2),
                "latencia_min_ms":  round(lat_min, 2),
                "latencia_max_ms":  round(lat_max, 2),
                "ficheiros_lidos":  n_lidos,
                "ficheiros_total":  n_total_q,
                "pct_skipping":     round(pct_skip, 1),
                "latencias_raw":    str([round(l, 2) for l in lats_validas]),
            })

    return pd.DataFrame(resultados), ts

# ── Guardar CSV ───────────────────────────────────────────────

def guardar_csv(df, ts):
    path = os.path.join(RESULTADOS_PATH, f"benchmark_{ts}.csv")
    df.to_csv(path, index=False, encoding="utf-8")
    log.info(f"\n  CSV guardado: {path}")
    return path

# ── Graficos ──────────────────────────────────────────────────

CORES = {
    "P1 Range manual":  "#888780",
    "P2 Quantis":       "#E07B2A",
    "P3 Gini Impurity": "#534AB7",
    "P4 SOP":           "#0F6E56",
}

def grafico_latencia_por_query(df, ts):
    """Grafico de barras: latencia media por query e tecnica."""
    fig, ax = plt.subplots(figsize=(14, 6))

    queries    = df["query_id"].unique()
    tecnicas   = list(TECNICAS.keys())
    n_queries  = len(queries)
    n_tecnicas = len(tecnicas)
    x          = np.arange(n_queries)
    width      = 0.2

    for i, tecnica in enumerate(tecnicas):
        df_t = df[df["tecnica"] == tecnica]
        lats = []
        errs = []
        for q in queries:
            row = df_t[df_t["query_id"] == q]
            if not row.empty:
                lats.append(row["latencia_media_ms"].values[0])
                errs.append(row["latencia_std_ms"].values[0])
            else:
                lats.append(0)
                errs.append(0)

        offset = (i - n_tecnicas / 2 + 0.5) * width
        bars = ax.bar(
            x + offset, lats, width,
            label=tecnica,
            color=CORES.get(tecnica, "#333"),
            yerr=errs, capsize=3, alpha=0.9,
        )

    ax.set_xlabel("Query", fontsize=12)
    ax.set_ylabel("Latência média (ms)", fontsize=12)
    ax.set_title("Latência por query e técnica de particionamento", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(queries)
    ax.legend(loc="upper right", fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f ms"))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    path = os.path.join(RESULTADOS_PATH, f"latencia_por_query_{ts}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Grafico guardado: {path}")
    return path

def grafico_skipping_por_query(df, ts):
    """Grafico de barras: percentagem de data skipping por query e tecnica."""
    fig, ax = plt.subplots(figsize=(14, 6))

    queries    = df["query_id"].unique()
    tecnicas   = list(TECNICAS.keys())
    n_queries  = len(queries)
    n_tecnicas = len(tecnicas)
    x          = np.arange(n_queries)
    width      = 0.2

    for i, tecnica in enumerate(tecnicas):
        df_t   = df[df["tecnica"] == tecnica]
        skips  = []
        for q in queries:
            row = df_t[df_t["query_id"] == q]
            skips.append(row["pct_skipping"].values[0] if not row.empty else 0)

        offset = (i - n_tecnicas / 2 + 0.5) * width
        ax.bar(
            x + offset, skips, width,
            label=tecnica,
            color=CORES.get(tecnica, "#333"),
            alpha=0.9,
        )

    ax.set_xlabel("Query", fontsize=12)
    ax.set_ylabel("Ficheiros ignorados (%)", fontsize=12)
    ax.set_title("Data skipping por query e técnica (% ficheiros não lidos)", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(queries)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    path = os.path.join(RESULTADOS_PATH, f"skipping_por_query_{ts}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Grafico guardado: {path}")
    return path

def grafico_latencia_media_tecnica(df, ts):
    """Grafico de barras horizontal: latencia media global por tecnica."""
    fig, ax = plt.subplots(figsize=(8, 5))

    tecnicas   = list(TECNICAS.keys())
    medias     = [df[df["tecnica"] == t]["latencia_media_ms"].mean() for t in tecnicas]
    cores      = [CORES.get(t, "#333") for t in tecnicas]

    bars = ax.barh(tecnicas, medias, color=cores, alpha=0.9)
    ax.bar_label(bars, fmt="%.1f ms", padding=4, fontsize=10)
    ax.set_xlabel("Latência média global (ms)", fontsize=12)
    ax.set_title("Latência média global por técnica\n(média de todas as queries)", fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()
    fig.tight_layout()

    path = os.path.join(RESULTADOS_PATH, f"latencia_media_tecnica_{ts}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Grafico guardado: {path}")
    return path

def grafico_skipping_medio_tecnica(df, ts):
    """Grafico de barras horizontal: data skipping medio global por tecnica."""
    fig, ax = plt.subplots(figsize=(8, 5))

    tecnicas  = list(TECNICAS.keys())
    medias    = [df[df["tecnica"] == t]["pct_skipping"].mean() for t in tecnicas]
    cores     = [CORES.get(t, "#333") for t in tecnicas]

    bars = ax.barh(tecnicas, medias, color=cores, alpha=0.9)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=10)
    ax.set_xlabel("Data skipping médio (%)", fontsize=12)
    ax.set_title("Data skipping médio por técnica\n(média de todas as queries)", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()
    fig.tight_layout()

    path = os.path.join(RESULTADOS_PATH, f"skipping_medio_tecnica_{ts}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Grafico guardado: {path}")
    return path

def grafico_boxplot_latencias(df, ts):
    """Boxplot das distribuicoes de latencia por tecnica."""
    fig, ax = plt.subplots(figsize=(10, 6))

    tecnicas = list(TECNICAS.keys())
    dados    = []
    for t in tecnicas:
        # Reconstruir lista de latencias a partir da coluna raw
        lats = []
        for raw in df[df["tecnica"] == t]["latencias_raw"]:
            try:
                lats.extend(eval(raw))
            except Exception:
                pass
        dados.append(lats)

    bp = ax.boxplot(
        dados,
        labels=[t.replace(" ", "\n") for t in tecnicas],
        patch_artist=True,
        notch=False,
    )
    for patch, tecnica in zip(bp["boxes"], tecnicas):
        patch.set_facecolor(CORES.get(tecnica, "#333"))
        patch.set_alpha(0.7)

    ax.set_ylabel("Latência (ms)", fontsize=12)
    ax.set_title("Distribuição de latências por técnica\n(todas as queries e runs)", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    path = os.path.join(RESULTADOS_PATH, f"boxplot_latencias_{ts}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Grafico guardado: {path}")
    return path

# ── Relatorio de texto ────────────────────────────────────────

def relatorio_texto(df, ts):
    log.info("\n" + "=" * 55)
    log.info("  RESUMO DO BENCHMARK")
    log.info("=" * 55)

    # Melhor tecnica por latencia
    media_por_tecnica = df.groupby("tecnica")["latencia_media_ms"].mean()
    melhor_lat = media_por_tecnica.idxmin()
    log.info(f"\n  Melhor latencia global:    {melhor_lat} ({media_por_tecnica[melhor_lat]:.1f} ms)")

    # Melhor tecnica por skipping
    skip_por_tecnica = df.groupby("tecnica")["pct_skipping"].mean()
    melhor_skip = skip_por_tecnica.idxmax()
    log.info(f"  Melhor data skipping:      {melhor_skip} ({skip_por_tecnica[melhor_skip]:.1f}%)")

    # Tabela resumo
    log.info("\n  Resumo por tecnica:")
    log.info(f"  {'Tecnica':<22} {'Lat. media (ms)':>16} {'Skipping medio':>15}")
    log.info("  " + "-" * 55)
    for t in TECNICAS.keys():
        df_t = df[df["tecnica"] == t]
        if df_t.empty:
            continue
        lat  = df_t["latencia_media_ms"].mean()
        skip = df_t["pct_skipping"].mean()
        log.info(f"  {t:<22} {lat:>16.1f} {skip:>14.1f}%")

    # Melhor tecnica por query
    log.info("\n  Melhor tecnica por query:")
    for q in df["query_id"].unique():
        df_q     = df[df["query_id"] == q]
        melhor   = df_q.loc[df_q["latencia_media_ms"].idxmin()]
        log.info(f"  {q}: {melhor['tecnica']} ({melhor['latencia_media_ms']:.1f} ms)")

# ── MAIN ─────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  Benchmark — Tecnicas de Particionamento")
    print(f"  {len(QUERIES)} queries x {N_RUNS} runs x {len(TECNICAS)} tecnicas")
    print("=" * 55)

    # Verificar que as particoes existem
    disponiveis = []
    for nome, pasta_nome in TECNICAS.items():
        pasta = os.path.join(PARTICOES_PATH, pasta_nome)
        if os.path.exists(pasta) and glob.glob(os.path.join(pasta, "**", "*.parquet"), recursive=True):
            disponiveis.append(nome)
        else:
            log.warning(f"  {nome}: sem dados em {pasta}")

    if not disponiveis:
        log.error("  Nenhuma tecnica disponivel. Corre primeiro 07_tecnicas_avancadas.py")
        sys.exit(1)

    log.info(f"  Tecnicas disponiveis: {disponiveis}")

    # Correr benchmark
    df, ts = correr_benchmark()

    if df.empty:
        log.error("  Sem resultados. Verifica os erros acima.")
        sys.exit(1)

    # Guardar resultados
    guardar_csv(df, ts)

    # Gerar graficos
    log.info("\n  A gerar graficos...")
    grafico_latencia_por_query(df, ts)
    grafico_skipping_por_query(df, ts)
    grafico_latencia_media_tecnica(df, ts)
    grafico_skipping_medio_tecnica(df, ts)
    grafico_boxplot_latencias(df, ts)

    # Relatorio final
    relatorio_texto(df, ts)

    print(f"\n  [DONE] Resultados em: {RESULTADOS_PATH}")
    print(f"  CSV:     benchmark_{ts}.csv")
    print(f"  Graficos: *_{ts}.png (5 ficheiros)")
