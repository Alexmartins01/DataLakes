"""
12_benchmark_completo.py
Benchmark do lago de dados — DUAS dimensoes de estudo:

  (1) PARTICIONAMENTO — latencia e data skipping sobre FICHEIROS Parquet.
      8 tecnicas de particao; o skipping e medido em bytes/ficheiros e row
      groups. E o estudo classico "data lake sobre ficheiros".

  (2) INDEXACAO — latencia real sobre uma TABELA gerida, carregada a partir
      dos ficheiros da camada Gold. 4 tecnicas (ver indexacao_art.py):
        I1 ZoneMaps (baseline) · I2 ART simples · I3 ART composto · I4 ZoneMaps
        ordenado. Aqui o DuckDB aplica indices nativos (ART) e o ganho e real
        e mensuravel — ao contrario dos sidecars externos, que o motor ignora.

Modo ART (ART_INDEXACAO=True, por omissao): corre a matriz combinada P×I
carregando CADA particao numa tabela UMA vez (o tempo de carga e os bytes
lidos medem o efeito do PARTICIONAMENTO) e aplicando as 4 tecnicas de
indexacao sobre essa tabela (a latencia da query mede o efeito da INDEXACAO).
So os datasets de volume normal_1x/5x/25x sao usados.

Modo ficheiros (ART_INDEXACAO=False): comportamento classico sobre ficheiros,
com o calculo de skipping por particao. Mantido para o estudo de
particionamento.

Produz por dataset:
  - CSV bruto
  - Heatmap latencia (P×I) + heatmap do custo de carga por particao
Produz no final:
  - Tabela comparativa entre datasets
  - Grafico comparativo (latencia por indice e custo de carga por particao)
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
import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (BASE_DIR, LOG_DIR, datasets_a_processar, motor_efetivo,
                    N_RUNS as CFG_N_RUNS)
from queries import queries_para_dataset
import indexacao_art as iart

# ── Caminhos ─────────────────────────────────────────────────
GOLD_PATH       = os.path.join(BASE_DIR, "data", "gold")
RESULTADOS_PATH = os.path.join(BASE_DIR, "resultados", "completo")
os.makedirs(RESULTADOS_PATH, exist_ok=True)

# ── Modo de estudo ───────────────────────────────────────────
# True  = estudo de INDEXACAO sobre tabela gerida (ART), matriz P×I combinada.
# False = estudo classico de particionamento sobre ficheiros (nao coberto
#         por este ficheiro; usar a versao anterior do benchmark para isso).
ART_INDEXACAO = True

# Datasets do estudo de indexacao: so os volumes normal_1x/5x/25x.
# O efeito do ART so e visivel com volume suficiente (a 1x pode ser subtil).
DATASETS_ART = ["normal_1x", "normal_5x", "normal_25x"]

DATASET_LABELS = {
    "normal_1x":  "1x\n(~1.35M)",
    "normal_5x":  "5x\n(~6.75M)",
    "normal_25x": "25x\n(~33.75M)",
}

# ── Logging ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            os.path.join(LOG_DIR, "benchmark_completo.log"), encoding="utf-8"
        ),
    ],
)
log = logging.getLogger("benchmark_completo")

N_RUNS = CFG_N_RUNS


# ═══════════════════════════════════════════════════════════════
# UTILITARIOS
# ═══════════════════════════════════════════════════════════════

def carregar_meta(pasta):
    meta_path = os.path.join(pasta, "_meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def listar_particoes(nome):
    """
    Lista as 8 particoes de um dataset, usando a pasta *_I1_ZoneMaps de cada
    uma como fonte de dados (Parquet particionado simples). As restantes
    variantes de indice em disco sao ignoradas: no modo ART o indice e
    construido em memoria, nao vem do disco.

    Devolve lista de (particao_id, particao_desc, pasta_dados, meta).
    """
    matrix_path = os.path.join(GOLD_PATH, nome, "matrix")
    if not os.path.isdir(matrix_path):
        return []

    particoes = {}
    for d in os.scandir(matrix_path):
        if not (d.is_dir() and not d.name.startswith("_")):
            continue
        meta = carregar_meta(d.path)
        if not meta:
            continue
        p_id = meta.get("particao_id")
        if not p_id:
            continue
        # O construtor novo escreve UMA pasta por particao, com nome = p_id
        # (ex.: P1_Range). Se ainda existir uma pasta antiga da matriz P×I
        # (ex.: P1_Range_I1_ZoneMaps), prefere-se a pasta cujo nome e
        # exactamente o p_id — a limpa, sem sufixo de indice.
        pasta_limpa = (d.name == p_id)
        if p_id not in particoes or pasta_limpa:
            particoes[p_id] = {
                "particao_id":   p_id,
                "particao_desc": meta.get("particao_desc", ""),
                "pasta":         d.path,
                "meta":          meta,
            }
    return [particoes[k] for k in sorted(particoes)]


# ═══════════════════════════════════════════════════════════════
# BENCHMARK ART — matriz P×I combinada sobre tabela gerida
# ═══════════════════════════════════════════════════════════════

def _filtrar_tecnicas(particoes, selecao):
    """Mantem so as particoes cuja id bate na selecao (P2 ou P2_Quantis)."""
    if not selecao:
        return particoes
    pedidos = {s.strip().upper() for s in selecao if s.strip()}
    out = []
    for p in particoes:
        pid = p["particao_id"]
        if pid.upper() in pedidos or pid.split("_")[0].upper() in pedidos:
            out.append(p)
    return out


def benchmark_dataset_art(nome, con, tecnicas=None):
    """
    Para cada particao do dataset (filtrada por `tecnicas`, se dado):
      1. carrega a particao numa tabela DuckDB UMA vez
         → tempo_carga_ms e bytes_carga medem o efeito do PARTICIONAMENTO;
      2. para cada uma das 4 tecnicas de indexacao:
         - prepara o indice (ART / ordenacao / nenhum), medindo o build;
         - corre todas as queries sobre a tabela, medindo a latencia
           → a latencia mede o efeito da INDEXACAO;
      3. liberta indice e tabela.
    """
    particoes = listar_particoes(nome)
    particoes = _filtrar_tecnicas(particoes, tecnicas)
    if not particoes:
        log.error(f"  [{nome}] Sem particoes para medir em data/gold/{nome}/matrix "
                  f"(tecnicas={tecnicas or 'todas'}). Corre o construtor de matrizes.")
        return pd.DataFrame()

    queries = queries_para_dataset(nome)
    n_tec = len(iart.TECNICAS_ART)
    log.info(f"  [{nome}] {len(particoes)} particoes × {n_tec} indices × "
             f"{len(queries)} queries × {N_RUNS} runs")

    resultados = []
    for p in particoes:
        p_id   = p["particao_id"]
        p_desc = p["particao_desc"]
        meta   = p["meta"]
        partition_cols = meta.get("partition_cols", [])

        log.info(f"    [{p_id}] particao (cols: {partition_cols})")

        # Para cada QUERY: carregar a tabela PODADA pelo filtro da query
        # (mede o particionamento), depois aplicar as 4 tecnicas de indice
        # sobre essa tabela (mede a indexacao). A tabela podada e carregada
        # UMA vez por query e partilhada pelas 4 tecnicas.
        for q in queries:
            where = iart.construir_where_particao(q, partition_cols)
            try:
                ctx = iart.carregar_tabela_filtrada(con, p["pasta"], where)
            except Exception as e:
                log.warning(f"      [{p_id}] {q['id']}: falha na carga ({e})")
                continue

            bytes_carga_mb = round(ctx["bytes_carga"] / 1e6, 2)

            for tec in iart.TECNICAS_ART:
                try:
                    prep = iart.preparar_indice(con, ctx, tec)
                except Exception as e:
                    log.warning(f"        [{tec['id']}] falha indice: {e}")
                    continue

                lats = iart.medir_query(con, prep, q, N_RUNS)
                iart.libertar_indice(con, prep)
                if not lats:
                    continue

                lat_query = float(np.mean(lats))
                resultados.append({
                    "dataset":          nome,
                    "dataset_label":    DATASET_LABELS.get(nome, nome),
                    "genero":           q.get("genero", ""),
                    "tipo_acesso":      q.get("tipo_acesso", "skippable"),
                    "perfil_latencia":  q.get("perfil_latencia", "normal"),
                    "particao_id":      p_id,
                    "particao_desc":    p_desc,
                    "indexacao_id":     tec["id"],
                    "indexacao_desc":   tec["desc"],
                    "query_id":         q["id"],
                    "query_nome":       q["nome"],
                    "usa_coluna_indexada": bool(
                        set(tec.get("cols", []) or tec.get("sort_cols", []))
                        & set(q.get("filtro_cols", []))
                    ),
                    # A query filtra por alguma coluna de PARTICAO desta variante?
                    # (True => o particionamento pode podar ficheiros nesta query)
                    "usa_coluna_particao": bool(where),
                    # ── INDEXACAO: latencia da query sobre a tabela podada ──
                    "lat_query_ms":     round(lat_query, 2),
                    "lat_std_ms":       round(float(np.std(lats)), 2),
                    "lat_min_ms":       round(float(np.min(lats)), 2),
                    "lat_max_ms":       round(float(np.max(lats)), 2),
                    "lat_mediana_ms":   round(float(np.median(lats)), 2),
                    "n_runs_ok":        len(lats),
                    "tempo_build_indice_ms": prep["tempo_build_ms"],
                    # ── PARTICIONAMENTO: custo de carga com pruning ──
                    "tempo_carga_ms":   ctx["tempo_carga_ms"],
                    "bytes_carga_mb":   bytes_carga_mb,
                    "n_ficheiros_lidos":ctx["n_ficheiros_lidos"],
                    "n_ficheiros_total":ctx["n_ficheiros_total"],
                    "pct_pruning":      ctx["pct_pruning"],
                    "n_linhas":         ctx["n_linhas"],
                    # ── TOTAL end-to-end: carga + query ──
                    "lat_total_ms":     round(ctx["tempo_carga_ms"] + lat_query, 2),
                    # Metadados do layout em disco
                    "tamanho_parquet_mb": meta.get("tamanho_parquet_mb",
                                                    meta.get("tamanho_mb", 0)),
                    "skew_cv":          meta.get("skew_cv", None),
                })

            iart.libertar_particao(con, ctx)

        # diagnostico por particao: pruning medio e latencia de lookup
        rp = [r for r in resultados if r["particao_id"] == p_id]
        if rp:
            prun = np.mean([r["pct_pruning"] for r in rp])
            lkp = [r["lat_query_ms"] for r in rp
                   if r["genero"] == "lookup" and r["indexacao_id"] == "I2_ART_Simples"]
            lkp_txt = f" · lookup ART {np.median(lkp):.2f} ms" if lkp else ""
            log.info(f"    [{p_id}] pruning medio {prun:.0f}%{lkp_txt}")

    df = pd.DataFrame(resultados)
    if df.empty:
        return df

    # ── speedup_vs_baseline ──────────────────────────────────────────
    # Para cada (particao, query), a latencia do baseline I1_ZoneMaps serve
    # de referencia. speedup = lat_baseline / lat_desta_tecnica. >1 = a
    # tecnica e mais rapida que o baseline; <1 = mais lenta. E a metrica
    # central do estudo de indexacao — mostra o ganho real do ART onde ele
    # existe (e expoe quando um indice nao rende, como o composto em queries
    # que nao filtram pelos dois IDs).
    base = (df[df["indexacao_id"] == "I1_ZoneMaps"]
            .set_index(["particao_id", "query_id"])["lat_query_ms"]
            .rename("lat_base"))
    df = df.join(base, on=["particao_id", "query_id"])
    df["speedup_vs_baseline"] = (df["lat_base"] / df["lat_query_ms"]).round(2)
    df = df.drop(columns=["lat_base"])

    return df


# ═══════════════════════════════════════════════════════════════
# GRAFICOS
# ═══════════════════════════════════════════════════════════════

def heatmap_latencia(df, nome, ts):
    """
    Heatmap P×I da latencia de query (ms). Mede o efeito da INDEXACAO:
    espera-se que as colunas I2/I3 (ART) tenham lookups muito mais rapidos
    que I1 (baseline). So queries de lookup (onde o ART se aplica).
    """
    df_lkp = df[df["genero"] == "lookup"]
    if df_lkp.empty:
        df_lkp = df
    pivot = (df_lkp.groupby(["particao_id", "indexacao_id"])["lat_query_ms"]
             .mean().unstack("indexacao_id"))
    # Ordenar colunas pela ordem das tecnicas
    ordem = [t["id"] for t in iart.TECNICAS_ART if t["id"] in pivot.columns]
    pivot = pivot[ordem]
    if pivot.empty:
        return None

    fig, ax = plt.subplots(figsize=(10, 7))
    data = pivot.values.astype(float)
    vmin, vmax = np.nanmin(data), np.nanmax(data)
    im = ax.imshow(data, cmap="RdYlGn_r", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = data[i, j]
            if not np.isnan(val):
                color = "white" if (val - vmin) / max(vmax - vmin, 1e-9) > 0.6 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=8, color=color, fontweight="bold")
    plt.colorbar(im, ax=ax, label="latencia media de lookup (ms)")
    ax.set_title(f"Latencia de query por indice (lookups)\n"
                 f"[{DATASET_LABELS.get(nome, nome).replace(chr(10), ' ')}]",
                 fontsize=12, fontweight="bold", pad=14)
    ax.set_xlabel("Tecnica de indexacao", fontsize=10)
    ax.set_ylabel("Tecnica de particionamento", fontsize=10)
    best_i, best_j = np.unravel_index(np.nanargmin(data), data.shape)
    ax.add_patch(plt.Rectangle((best_j - 0.5, best_i - 0.5), 1, 1,
                               fill=False, edgecolor="gold", linewidth=3))
    fig.tight_layout()
    path = os.path.join(RESULTADOS_PATH, f"heatmap_latencia_{nome}_{ts}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Heatmap latencia: {path}")
    return pivot


def grafico_custo_carga(df, nome, ts):
    """
    Efeito do PARTICIONAMENTO, medido so nas queries que filtram por coluna de
    particao (usa_coluna_particao=True) — as unicas em que o pruning atua.
    Esquerda: % de ficheiros podados por particao (quanto maior, melhor a
    particao para o workload). Direita: tempo de carga por particao.
    As 4 tecnicas de indice partilham a mesma carga, por isso agrega-se so por
    particao (de-duplicando por query).
    """
    base = df[df["usa_coluna_particao"] == True]  # noqa: E712
    if base.empty:
        log.info("  (sem queries com filtro de particao — grafico de carga ignorado)")
        return
    # uma linha por (particao, query) — a carga nao depende do indice
    uno = base.drop_duplicates(["particao_id", "query_id"])
    por_part = (uno.groupby("particao_id")
                .agg(pct_pruning=("pct_pruning", "mean"),
                     tempo_carga_ms=("tempo_carga_ms", "mean"))
                .reset_index().sort_values("particao_id"))
    if por_part.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    x = np.arange(len(por_part))
    axes[0].bar(x, por_part["pct_pruning"], 0.6, color="#0F766E", alpha=0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(por_part["particao_id"], rotation=25, ha="right", fontsize=9)
    axes[0].set_ylabel("ficheiros podados (%)", fontsize=10)
    axes[0].set_title("Pruning por particao (queries com filtro de particao)",
                      fontsize=12, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    best = int(np.nanargmax(por_part["pct_pruning"].values))
    axes[0].patches[best].set_edgecolor("gold")
    axes[0].patches[best].set_linewidth(3)

    axes[1].bar(x, por_part["tempo_carga_ms"], 0.6, color="#1E2761", alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(por_part["particao_id"], rotation=25, ha="right", fontsize=9)
    axes[1].set_ylabel("tempo de carga (ms)", fontsize=10)
    axes[1].set_title("Custo de carga por particao", fontsize=12, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle(f"Efeito do particionamento — "
                 f"[{DATASET_LABELS.get(nome, nome).replace(chr(10), ' ')}]",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(RESULTADOS_PATH, f"custo_carga_{nome}_{ts}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Efeito particao: {path}")


def tabela_comparativa_art(todos_df, ts):
    """
    Tabela final por dataset:
      - melhor indice para lookups (menor latencia) e o ganho vs baseline I1;
      - custo medio de build do indice;
      - melhor particao por custo de carga (menos bytes / mais rapida).
    """
    linhas = []
    for nome in DATASETS_ART:
        df_d = todos_df[todos_df["dataset"] == nome]
        if df_d.empty:
            continue
        df_lkp = df_d[df_d["genero"] == "lookup"]

        # Latencia de lookup por indice
        if not df_lkp.empty:
            lat_idx = df_lkp.groupby("indexacao_id")["lat_query_ms"].mean()
            melhor_idx = lat_idx.idxmin()
            lat_melhor = lat_idx[melhor_idx]
            lat_base = lat_idx.get("I1_ZoneMaps", np.nan)
            ganho = round(lat_base / lat_melhor, 1) if lat_melhor > 0 else "-"
        else:
            melhor_idx, lat_melhor, lat_base, ganho = "-", "-", "-", "-"

        # Build do indice
        build = df_d.groupby("indexacao_id")["tempo_build_indice_ms"].mean()

        # Custo de carga por particao
        carga = df_d.groupby("particao_id").agg(
            t=("tempo_carga_ms", "mean"), b=("bytes_carga_mb", "mean"))
        melhor_part = carga["t"].idxmin() if not carga.empty else "-"

        linhas.append({
            "Dataset":                DATASET_LABELS.get(nome, nome).replace("\n", " "),
            "Melhor indice (lookup)": melhor_idx,
            "Lat. lookup (ms)":       round(lat_melhor, 3) if lat_melhor != "-" else "-",
            "Lat. baseline I1 (ms)":  round(lat_base, 3) if isinstance(lat_base, float) and not np.isnan(lat_base) else "-",
            "Ganho vs baseline":      f"{ganho}x" if ganho != "-" else "-",
            "Build ART simples (ms)": round(build.get("I2_ART_Simples", np.nan), 1)
                                      if "I2_ART_Simples" in build else "-",
            "Build ART composto (ms)":round(build.get("I3_ART_Composto", np.nan), 1)
                                      if "I3_ART_Composto" in build else "-",
            "Particao + leve (carga)":melhor_part,
        })

    df_tab = pd.DataFrame(linhas)
    path_csv = os.path.join(RESULTADOS_PATH, f"tabela_comparativa_{ts}.csv")
    df_tab.to_csv(path_csv, index=False, encoding="utf-8")
    log.info(f"\n  Tabela comparativa: {path_csv}")
    log.info("\n" + "=" * 70)
    log.info("  TABELA COMPARATIVA FINAL (indexacao)")
    log.info("=" * 70)
    log.info(df_tab.to_string(index=False))
    return df_tab


def grafico_comparativo_datasets(todos_df, ts):
    """
    Comparativo entre volumes: latencia de lookup por indice (mostra como o
    ganho do ART cresce com o volume) e custo de carga por particao.
    """
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    cores = {"normal_1x": "#0F766E", "normal_5x": "#D97706", "normal_25x": "#DC2626"}

    # Esquerda: latencia de lookup por indice, agrupada por volume
    df_lkp = todos_df[todos_df["genero"] == "lookup"]
    indices = [t["id"] for t in iart.TECNICAS_ART]
    x = np.arange(len(indices))
    width = 0.25
    for i, nome in enumerate(DATASETS_ART):
        d = df_lkp[df_lkp["dataset"] == nome]
        if d.empty:
            continue
        vals = [d[d["indexacao_id"] == idx]["lat_query_ms"].mean()
                if not d[d["indexacao_id"] == idx].empty else 0 for idx in indices]
        axes[0].bar(x + (i - 1) * width, vals, width,
                    label=DATASET_LABELS.get(nome, nome).replace("\n", " "),
                    color=cores.get(nome, None), alpha=0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(indices, rotation=20, ha="right", fontsize=9)
    axes[0].set_ylabel("latencia media de lookup (ms)", fontsize=11)
    axes[0].set_title("Latencia de lookup por indice e volume", fontsize=12, fontweight="bold")
    axes[0].legend(fontsize=9)
    axes[0].grid(axis="y", alpha=0.3)

    # Direita: custo de carga por particao, agrupado por volume
    particoes = sorted(todos_df["particao_id"].unique())
    xp = np.arange(len(particoes))
    for i, nome in enumerate(DATASETS_ART):
        d = todos_df[todos_df["dataset"] == nome]
        if d.empty:
            continue
        vals = [d[d["particao_id"] == p]["tempo_carga_ms"].mean()
                if not d[d["particao_id"] == p].empty else 0 for p in particoes]
        axes[1].bar(xp + (i - 1) * width, vals, width,
                    label=DATASET_LABELS.get(nome, nome).replace("\n", " "),
                    color=cores.get(nome, None), alpha=0.85)
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(particoes, rotation=25, ha="right", fontsize=9)
    axes[1].set_ylabel("tempo de carga da tabela (ms)", fontsize=11)
    axes[1].set_title("Custo de carga por particao e volume", fontsize=12, fontweight="bold")
    axes[1].legend(fontsize=9)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = os.path.join(RESULTADOS_PATH, f"comparativo_datasets_{ts}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Grafico comparativo: {path}")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None,
                        help="all | normal_1x | normal_5x | normal_25x")
    parser.add_argument("--tecnicas", default=None,
                        help="particoes a medir, separadas por virgula "
                             "(ex.: P2,P3,P4 ou P2_Quantis). Omitir = todas.")
    args = parser.parse_args()

    if not ART_INDEXACAO:
        log.error("ART_INDEXACAO=False: usa a versao de ficheiros do benchmark.")
        sys.exit(1)

    if args.dataset == "all" or args.dataset is None:
        lista_datasets = list(DATASETS_ART)
    else:
        lista_datasets = [args.dataset]

    tecnicas = args.tecnicas.split(",") if args.tecnicas else None

    print("=" * 60)
    print(f"  Benchmark de INDEXACAO (ART) — {len(lista_datasets)} dataset(s)")
    print(f"  Motor: DuckDB {duckdb.__version__} (tabela gerida)")
    print(f"  {len(iart.TECNICAS_ART)} tecnicas de indice · {N_RUNS} runs/query")
    print("=" * 60)

    # Uma unica conexao DuckDB para toda a sessao (tabelas sao criadas/largadas
    # por particao). Base em memoria: isola o efeito do indice do I/O de disco.
    con = duckdb.connect()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    todos_dfs = []

    for nome in lista_datasets:
        log.info(f"\n{'='*50}")
        log.info(f"  DATASET: {nome.upper()}")
        log.info(f"{'='*50}")
        df = benchmark_dataset_art(nome, con, tecnicas)
        if df.empty:
            continue
        todos_dfs.append(df)

        path_csv = os.path.join(RESULTADOS_PATH, f"bruto_{nome}_{ts}.csv")
        df.to_csv(path_csv, index=False, encoding="utf-8")
        log.info(f"  CSV: {path_csv}")

        heatmap_latencia(df, nome, ts)
        grafico_custo_carga(df, nome, ts)

    con.close()

    if not todos_dfs:
        log.error("Sem resultados. Confirma que data/gold/<dataset>/matrix existe.")
        sys.exit(1)

    todos_df = pd.concat(todos_dfs, ignore_index=True)
    path_all = os.path.join(RESULTADOS_PATH, f"bruto_completo_{ts}.csv")
    todos_df.to_csv(path_all, index=False, encoding="utf-8")
    log.info(f"\n  CSV completo: {path_all}")

    if len(todos_dfs) > 1:
        grafico_comparativo_datasets(todos_df, ts)
    tabela_comparativa_art(todos_df, ts)

    print(f"\n  [DONE] Resultados em: {RESULTADOS_PATH}")
    print(f"    bruto_{{dataset}}_{ts}.csv")
    print(f"    heatmap_latencia_{{dataset}}_{ts}.png")
    print(f"    custo_carga_{{dataset}}_{ts}.png")
    if len(todos_dfs) > 1:
        print(f"    comparativo_datasets_{ts}.png")
    print(f"    tabela_comparativa_{ts}.csv")
