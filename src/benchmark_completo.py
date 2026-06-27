"""
12_benchmark_completo.py
Benchmark completo sobre todos os 5 datasets.
Para cada dataset corre 8 queries × 10 runs × 45 combinacoes.

Produz por dataset:
  - CSV bruto
  - Pivot latencia + pivot skipping
  - Heatmap latencia + heatmap skipping

Produz no final:
  - Tabela comparativa entre datasets (melhor combinacao por dataset)
  - Grafico comparativo de latencias por tecnica entre datasets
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
import matplotlib.gridspec as gridspec

from config import (BASE_DIR, LOG_DIR, datasets_a_processar, motor_efetivo,
                    COMPARAR_CPU_GPU, N_RUNS as CFG_N_RUNS,
                    SO_PARTICIONAMENTO, INDEXACAO_BASELINE, SEM_INDEXACAO)
from queries import queries_para_dataset, QUERIES_BASE, QUERIES_EXTRAS
from motor import criar_motor

# ── Caminhos ─────────────────────────────────────────────────
GOLD_PATH       = os.path.join(BASE_DIR, "data", "gold")
RESULTADOS_PATH = os.path.join(BASE_DIR, "resultados", "completo")
os.makedirs(RESULTADOS_PATH, exist_ok=True)

DATASETS = ["normal", "bt_g1", "bt_g2", "bt_g3", "bt_g4"]

DATASET_LABELS = {
    "normal": "Normal\n(uniforme)",
    "bt_g1":  "BT-G1\n(skew temporal)",
    "bt_g2":  "BT-G2\n(workload rep.)",
    "bt_g3":  "BT-G3\n(cardinalidade)",
    "bt_g4":  "BT-G4\n(multi-dim)",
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

# Colunas que aparecem directamente nas queries
COLUNAS_QUERY = {
    # Transacoes (workload original)
    "mes", "regiao", "estado", "categoria", "ano",
    "valor_total", "metodo_pagamento", "quantidade", "desconto",
    # IDs (lookups)
    "produto_id", "cliente_id", "registo_id",
    # Fonte e campos especificos (streaming/reviews)
    "_fonte", "canal", "is_late_arrival",
    "rating", "texto", "titulo", "tags",
}

# ═══════════════════════════════════════════════════════════════
# UTILITÁRIOS (idênticos ao 08)
# ═══════════════════════════════════════════════════════════════

def normalizar_path(path):
    return path.replace("\\", "/")

def contar_ficheiros(pasta):
    return len(glob.glob(os.path.join(pasta, "**", "*.parquet"), recursive=True))

def obter_partition_cols(pasta):
    cols = []
    try:
        for entry in os.scandir(pasta):
            if entry.is_dir() and "=" in entry.name:
                col = entry.name.split("=")[0]
                cols.append(col)
                for sub in os.scandir(entry.path):
                    if sub.is_dir() and "=" in sub.name:
                        sub_col = sub.name.split("=")[0]
                        if sub_col not in cols:
                            cols.append(sub_col)
                break
    except Exception:
        pass
    return cols

def carregar_meta(pasta):
    meta_path = os.path.join(pasta, "_meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as fh:
            return json.load(fh)
    return {}

def carregar_union_vectors(pasta):
    path = os.path.join(pasta, "union_vectors.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    matrix_dir = os.path.dirname(pasta)
    for f in glob.glob(os.path.join(matrix_dir, "P4_SOP_*", "union_vectors.json")):
        with open(f) as fh:
            return json.load(fh)
    for f in glob.glob(os.path.join(matrix_dir, "P4_SOP_*", "**", "union_vectors.json"), recursive=True):
        with open(f) as fh:
            return json.load(fh)
    return None

def calcular_skipping_sop(union_vectors, query):
    """
    Skipping do SOP via union vectors, ponderado por LINHAS de cada bloco
    (campo '_n_linhas' guardado pelo 11). Um bloco e saltado se nenhuma
    feature da query esta activa no seu union vector. Sem '_n_linhas',
    cai no fallback de proporcao de blocos.
    """
    if not union_vectors:
        return 0, 1, 0.0
    features_query = query.get("sop_features", [])
    if not features_query:
        return 0, len(union_vectors), 0.0

    n_blocos = len(union_vectors)
    saltados = 0
    linhas_total, linhas_saltadas = 0, 0
    tem_linhas = all("_n_linhas" in uv for uv in union_vectors.values())

    for uv in union_vectors.values():
        n_lin = uv.get("_n_linhas", 0)
        linhas_total += n_lin
        pode_saltar = all(uv.get(f, 0) == 0 for f in features_query)
        if pode_saltar:
            saltados += 1
            linhas_saltadas += n_lin

    if tem_linhas and linhas_total > 0:
        pct = round(linhas_saltadas / linhas_total * 100, 1)
    else:
        pct = round(saltados / n_blocos * 100, 1)
    return saltados, n_blocos, pct

def _extrair_valores_filtro(sql, col):
    """Extrai valores concretos do filtro para uma coluna no SQL."""
    import re
    m = re.search(rf"\b{col}\s+in\s*\(([^)]+)\)", sql, re.IGNORECASE)
    if m:
        raw = m.group(1)
        vals = [v.strip().strip("'\"") for v in raw.split(",")]
        return [v for v in vals if v]
    m = re.search(rf"\b{col}\s*=\s*'([^']+)'", sql, re.IGNORECASE)
    if m:
        return [m.group(1)]
    m = re.search(rf"\b{col}\s*=\s*(\d+)", sql, re.IGNORECASE)
    if m:
        return [m.group(1)]
    return None

def _bytes_parquet(pasta):
    """Total de bytes de ficheiros parquet sob a pasta (recursivo)."""
    total = 0
    for dp, _, files in os.walk(pasta):
        for f in files:
            if f.endswith(".parquet"):
                total += os.path.getsize(os.path.join(dp, f))
    return total

def estimar_skipping_partition(pasta, query, n_total, partition_cols):
    """
    Simula partition pruning hierarquico (estilo Hive) e mede o skipping
    em BYTES (volume real), nao em contagem de ficheiros.

    Percorre a arvore de pastas nivel a nivel. Em cada nivel col=val:
      - se a query filtra essa coluna por valores concretos, mantem apenas
        as pastas cujo valor satisfaz o filtro (qualquer nivel, nao so o 1o)
      - caso contrario, desce em todas
    Skipping% = 1 - bytes_lidos / bytes_totais.
    Devolve (n_ficheiros_lidos, pct_skipping_bytes).
    """
    sql = query["sql"]

    # Extrair filtros aplicaveis as colunas de particao
    filtros = {}
    for col in partition_cols:
        if col not in COLUNAS_QUERY:
            continue
        if col.lower() not in sql.lower():
            continue
        vals = _extrair_valores_filtro(sql, col)
        if vals:
            filtros[col] = set(str(v) for v in vals)

    bytes_total = _bytes_parquet(pasta)
    if bytes_total == 0:
        return n_total, 0.0

    if not filtros:
        return n_total, 0.0

    # BFS pela arvore de particoes
    pastas_activas = [pasta]
    while True:
        proximas = []
        expandiu = False
        for p in pastas_activas:
            subdirs = [e for e in os.scandir(p) if e.is_dir() and "=" in e.name]
            if not subdirs:
                proximas.append(p)  # folha — mantem
                continue
            expandiu = True
            col_nivel = subdirs[0].name.split("=")[0]
            vals_filtro = filtros.get(col_nivel)
            for sd in subdirs:
                val = sd.name.split("=", 1)[1]
                if vals_filtro is None or val in vals_filtro:
                    proximas.append(sd.path)
        pastas_activas = proximas
        if not expandiu:
            break

    bytes_lidos = sum(_bytes_parquet(p) for p in pastas_activas)
    n_lidos = sum(
        len(glob.glob(os.path.join(p, "**", "*.parquet"), recursive=True))
        for p in pastas_activas
    )
    pct_skip = round((1 - bytes_lidos / bytes_total) * 100, 1)
    return max(1, n_lidos), max(0.0, pct_skip)

def _medir_motor(motor, sql_template, pasta, n_runs):
    """Aquece e cronometra n_runs execucoes num dado motor. Devolve lista de ms."""
    motor.aquecer(sql_template, pasta)
    lats = []
    for _ in range(n_runs):
        lats.append(motor.cronometrar(sql_template, pasta))
    return [l for l in lats if not (isinstance(l, float) and l != l)]

def executar_query(pasta, query, meta, n_runs=N_RUNS, motores=None):
    """
    Executa a query nos motores fornecidos (1 = so um motor; 2 = CPU+GPU).
    `motores` e um dict {nome: instancia}. A latencia reportada em
    lat_media e a do primeiro motor (motor principal); se houver dois,
    os tempos do segundo vao em colunas lat_<nome>.
    """
    sql_template   = query["sql"]   # contem {t}, preenchido pelo motor
    n_total        = contar_ficheiros(pasta)
    partition_cols = meta.get("partition_cols", obter_partition_cols(pasta))
    p_id           = meta.get("particao_id", "")

    if motores is None:
        motores = {"cpu": criar_motor("cpu")}

    nomes = list(motores.keys())
    lats_por_motor = {}
    for nome, motor in motores.items():
        lats_por_motor[nome] = _medir_motor(motor, sql_template, pasta, n_runs)

    # Motor principal = primeiro da lista
    lats_ok = lats_por_motor[nomes[0]]
    if not lats_ok:
        return None

    # Calcular skipping
    if "SOP" in p_id:
        uv = carregar_union_vectors(pasta)
        _, _, pct_skip = calcular_skipping_sop(uv, query)
        n_lidos = max(1, int(n_total * (1 - pct_skip / 100)))
    else:
        n_lidos, pct_skip = estimar_skipping_partition(pasta, query, n_total, partition_cols)

    return {
        "lat_media":         round(np.mean(lats_ok), 2),
        "lat_std":           round(np.std(lats_ok), 2),
        "lat_min":           round(np.min(lats_ok), 2),
        "lat_max":           round(np.max(lats_ok), 2),
        "n_runs_ok":         len(lats_ok),
        "n_ficheiros_lidos": n_lidos,
        "n_ficheiros_total": n_total,
        "pct_skipping":      pct_skip,
        "motor_principal":   nomes[0],
        # tempos por motor (lat_cpu, lat_gpu quando aplicavel)
        **{f"lat_{nm}_ms": round(float(np.mean(lst)), 2)
           for nm, lst in lats_por_motor.items() if lst},
    }

# ═══════════════════════════════════════════════════════════════
# BENCHMARK POR DATASET
# ═══════════════════════════════════════════════════════════════

def benchmark_dataset(nome, motores):
    matrix_path = os.path.join(GOLD_PATH, nome, "matrix")
    queries     = queries_para_dataset(nome)

    combinacoes = []
    for d in os.scandir(matrix_path):
        if d.is_dir() and not d.name.startswith("_"):
            meta = carregar_meta(d.path)
            if meta:
                # Modo so-particionamento: manter apenas a indexacao baseline
                # (nao se aplica quando SEM_INDEXACAO, pois ja nao ha matriz P×I)
                if (SO_PARTICIONAMENTO and not SEM_INDEXACAO
                        and meta.get("indexacao_id") != INDEXACAO_BASELINE):
                    continue
                combinacoes.append((d.name, d.path, meta))

    if not combinacoes:
        log.error(f"  [{nome}] Sem combinacoes. Corre primeiro 11_construir_matrices.py")
        return pd.DataFrame()

    log.info(f"  [{nome}] {len(combinacoes)} combos × {len(queries)} queries × {N_RUNS} runs")

    resultados = []
    for combo_nome, pasta, meta in sorted(combinacoes):
        for q in queries:
            metricas = executar_query(pasta, q, meta, motores=motores)
            if not metricas:
                continue
            resultados.append({
                "dataset":         nome,
                "dataset_label":   DATASET_LABELS.get(nome, nome),
                "genero":          q.get("genero", ""),
                "tipo_acesso":     q.get("tipo_acesso", "skippable"),
                "perfil_latencia": q.get("perfil_latencia", "normal"),
                "combinacao":      combo_nome,
                "particao_id":     meta.get("particao_id", ""),
                "particao_desc":   meta.get("particao_desc", ""),
                "indexacao_id":    meta.get("indexacao_id", ""),
                "indexacao_desc":  meta.get("indexacao_desc", ""),
                "query_id":        q["id"],
                "query_nome":      q["nome"],
                "lat_media_ms":    metricas["lat_media"],
                "lat_std_ms":      metricas["lat_std"],
                "lat_min_ms":      metricas["lat_min"],
                "lat_max_ms":      metricas["lat_max"],
                "n_runs_ok":       metricas["n_runs_ok"],
                "ficheiros_lidos": metricas["n_ficheiros_lidos"],
                "ficheiros_total": metricas["n_ficheiros_total"],
                "pct_skipping":    metricas["pct_skipping"],
                "tamanho_mb":      meta.get("tamanho_mb", 0),
                "tempo_build_s":   meta.get("tempo_build_s", None),
                "skew_cv":         meta.get("skew_cv", None),
                "skew_max_min":    meta.get("skew_max_min", None),
                "n_particoes":     meta.get("n_ficheiros", None),
            })
            log.info(f"    {combo_nome} {q['id']}: {metricas['lat_media']:.1f}ms | {metricas['pct_skipping']:.0f}% skip")

    return pd.DataFrame(resultados)

# ═══════════════════════════════════════════════════════════════
# GRÁFICOS
# ═══════════════════════════════════════════════════════════════

def heatmap_dataset(df, nome, metrica, titulo, label_cb, cmap, ts):
    pivot = df.groupby(["particao_id", "indexacao_id"])[metrica].mean().unstack("indexacao_id").round(2)
    if pivot.empty:
        return

    fig, ax = plt.subplots(figsize=(11, 7))
    data = pivot.values.astype(float)
    vmin, vmax = np.nanmin(data), np.nanmax(data)
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = data[i, j]
            if not np.isnan(val):
                color = "white" if (val - vmin) / max(vmax - vmin, 1) > 0.6 else "black"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                        fontsize=8, color=color, fontweight="bold")

    plt.colorbar(im, ax=ax, label=label_cb)
    ax.set_title(f"{titulo}\n[{DATASET_LABELS.get(nome, nome).replace(chr(10), ' ')}]",
                 fontsize=12, fontweight="bold", pad=14)
    ax.set_xlabel("Técnica de indexação", fontsize=10)
    ax.set_ylabel("Técnica de particionamento", fontsize=10)

    # Melhor célula
    best_fn = np.nanargmin if "RdYlGn_r" in cmap else np.nanargmax
    best_i, best_j = np.unravel_index(best_fn(data), data.shape)
    ax.add_patch(plt.Rectangle((best_j - 0.5, best_i - 0.5), 1, 1,
                                fill=False, edgecolor="gold", linewidth=3))
    # Borda SOP
    sop_rows = [i for i, idx in enumerate(pivot.index) if "SOP" in idx]
    for r in sop_rows:
        ax.add_patch(plt.Rectangle((-0.5, r - 0.5), len(pivot.columns), 1,
                                   fill=False, edgecolor="white", linewidth=1.5, linestyle="--"))
    fig.tight_layout()
    sufixo = "latencia" if "RdYlGn_r" in cmap else "skipping"
    path = os.path.join(RESULTADOS_PATH, f"heatmap_{sufixo}_{nome}_{ts}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Heatmap: {path}")
    return pivot

def grafico_comparativo_datasets(todos_df, ts):
    """
    Gráfico comparativo: para cada técnica de particionamento,
    mostra a latência média nos 5 datasets lado a lado.
    """
    particoes = sorted(todos_df["particao_id"].unique())
    datasets  = DATASETS
    n_p       = len(particoes)
    n_d       = len(datasets)
    x         = np.arange(n_p)
    width     = 0.15
    cores     = ["#1E2761", "#D97706", "#DC2626", "#0F766E", "#7C3AED"]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    for ax, metrica, titulo, ylabel in [
        (axes[0], "lat_media_ms",  "Latência média por técnica e dataset", "Latência média (ms)"),
        (axes[1], "pct_skipping",  "Data skipping por técnica e dataset",  "Data skipping médio (%)"),
    ]:
        # Filtrar conforme a metrica: latencia→normais, skipping→skippable
        if metrica == "lat_media_ms":
            base_df = todos_df[todos_df["perfil_latencia"] == "normal"]
        else:
            base_df = todos_df[todos_df["tipo_acesso"] == "skippable"]
        for i, (nome, cor) in enumerate(zip(datasets, cores)):
            df_d = base_df[base_df["dataset"] == nome]
            if df_d.empty:
                continue
            vals = [
                df_d[df_d["particao_id"] == p][metrica].mean()
                if not df_d[df_d["particao_id"] == p].empty else 0
                for p in particoes
            ]
            offset = (i - n_d / 2 + 0.5) * width
            ax.bar(x + offset, vals, width,
                   label=DATASET_LABELS.get(nome, nome).replace("\n", " "),
                   color=cor, alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels(particoes, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(titulo, fontsize=12, fontweight="bold")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = os.path.join(RESULTADOS_PATH, f"comparativo_datasets_{ts}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Gráfico comparativo: {path}")

def tabela_comparativa(todos_df, ts):
    """
    Tabela final por dataset, separando:
      - skipping: media so sobre queries SKIPPABLE (exclui full-scan que
        diluem com 0% por natureza)
      - latencia: media sobre queries NORMAIS (exclui janela/ordenacao
        pesadas) + coluna separada para as pesadas
    """
    linhas = []
    for nome in DATASETS:
        df_d = todos_df[todos_df["dataset"] == nome]
        if df_d.empty:
            continue

        # Subconjuntos
        df_skip = df_d[df_d["tipo_acesso"] == "skippable"]
        df_norm = df_d[df_d["perfil_latencia"] == "normal"]
        df_pesada = df_d[df_d["perfil_latencia"] == "pesada"]

        # Melhor latencia (queries normais)
        rank_lat = df_norm.groupby(["particao_id", "indexacao_id"])["lat_media_ms"].mean()
        melhor_lat = rank_lat.idxmin()
        lat_val = rank_lat[melhor_lat]

        # Melhor skipping (queries skippable)
        if not df_skip.empty:
            rank_skip = df_skip.groupby(["particao_id", "indexacao_id"])["pct_skipping"].mean()
            melhor_skip = rank_skip.idxmax()
            skip_val = rank_skip[melhor_skip]
        else:
            melhor_skip, skip_val = ("-", "-"), 0.0

        linhas.append({
            "Dataset":                  DATASET_LABELS.get(nome, nome).replace("\n", " "),
            "Melhor latencia (normal)": f"{melhor_lat[0]}+{melhor_lat[1]}",
            "Lat. min (ms)":            round(lat_val, 2),
            "Maior skipping":           f"{melhor_skip[0]}+{melhor_skip[1]}",
            "Skip max (%)":             round(skip_val, 1) if skip_val != "-" else "-",
            "Lat. media normal (ms)":   round(df_norm["lat_media_ms"].mean(), 2),
            "Lat. media pesada (ms)":   round(df_pesada["lat_media_ms"].mean(), 2) if not df_pesada.empty else "-",
            "Skip medio skippable (%)": round(df_skip["pct_skipping"].mean(), 1) if not df_skip.empty else "-",
        })

    df_tab = pd.DataFrame(linhas)
    path_csv = os.path.join(RESULTADOS_PATH, f"tabela_comparativa_{ts}.csv")
    df_tab.to_csv(path_csv, index=False, encoding="utf-8")
    log.info(f"\n  Tabela comparativa: {path_csv}")

    log.info("\n" + "=" * 70)
    log.info("  TABELA COMPARATIVA FINAL")
    log.info("=" * 70)
    log.info(df_tab.to_string(index=False))
    return df_tab

# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None,
                        help="Sobrepoe a config: all | normal | bt_g1 | ...")
    parser.add_argument("--motor", default=None,
                        help="Sobrepoe a config: cpu | gpu | auto")
    args = parser.parse_args()

    # Datasets: argumento da linha de comando tem prioridade sobre a config
    if args.dataset == "all":
        lista_datasets = list(DATASETS)
    elif args.dataset:
        lista_datasets = [args.dataset]
    else:
        lista_datasets = datasets_a_processar()   # da config

    # Motor(es) de execucao
    if args.motor:
        motor_nome = args.motor if args.motor != "auto" else motor_efetivo()
    else:
        motor_nome = motor_efetivo()

    motores = {}
    if COMPARAR_CPU_GPU:
        # Corre CPU e GPU lado a lado (resultado adicional da tese)
        motores["cpu"] = criar_motor("cpu")
        try:
            motores["gpu"] = criar_motor("gpu")
        except RuntimeError as e:
            log.warning(f"GPU indisponivel para comparacao: {e}")
    else:
        motores[motor_nome] = criar_motor(motor_nome)

    motores_desc = ", ".join(f"{m.nome} ({m.descricao})" for m in motores.values())

    print("=" * 60)
    print(f"  Benchmark completo — {len(lista_datasets)} dataset(s)")
    print(f"  Motor(es): {motores_desc}")
    print(f"  {N_RUNS} runs por query por combinacao")
    print("=" * 60)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    todos_dfs = []

    for nome in lista_datasets:
        log.info(f"\n{'='*50}")
        log.info(f"  DATASET: {nome.upper()}")
        log.info(f"{'='*50}")

        df = benchmark_dataset(nome, motores)
        if df.empty:
            continue

        todos_dfs.append(df)

        # Guardar CSV por dataset
        path_csv = os.path.join(RESULTADOS_PATH, f"bruto_{nome}_{ts}.csv")
        df.to_csv(path_csv, index=False, encoding="utf-8")

        # Heatmaps por dataset
        # Latencia: so queries NORMAIS (exclui janela/ordenacao pesadas)
        df_norm = df[df["perfil_latencia"] == "normal"]
        heatmap_dataset(df_norm, nome, "lat_media_ms",
                        "Latência média P×I (ms) — queries normais",
                        "ms", "RdYlGn_r", ts)
        # Skipping: so queries SKIPPABLE (exclui full-scan que diluem com 0%)
        df_skip = df[df["tipo_acesso"] == "skippable"]
        heatmap_dataset(df_skip, nome, "pct_skipping",
                        "Data skipping P×I (%) — queries skippable",
                        "%", "RdYlGn", ts)

        # Pivot skipping por genero (particao × genero) — so skippable
        pv_gen = (df_skip.groupby(["particao_id", "genero"])["pct_skipping"]
                    .mean().unstack("genero").round(1))
        pv_gen.to_csv(os.path.join(
            RESULTADOS_PATH, f"pivot_skipping_genero_{nome}_{ts}.csv"))

        # Latencia das queries PESADAS reportada em separado
        df_pesada = df[df["perfil_latencia"] == "pesada"]
        if not df_pesada.empty:
            pv_pesada = (df_pesada.groupby(["particao_id", "indexacao_id"])["lat_media_ms"]
                         .mean().unstack("indexacao_id").round(1))
            pv_pesada.to_csv(os.path.join(
                RESULTADOS_PATH, f"latencia_pesada_{nome}_{ts}.csv"))

    if not todos_dfs:
        log.error("Sem resultados.")
        sys.exit(1)

    # Consolidar todos os datasets
    todos_df = pd.concat(todos_dfs, ignore_index=True)
    path_all = os.path.join(RESULTADOS_PATH, f"bruto_completo_{ts}.csv")
    todos_df.to_csv(path_all, index=False, encoding="utf-8")
    log.info(f"\n  CSV completo: {path_all}")

    # Gráficos e tabela comparativos
    if len(todos_dfs) > 1:
        grafico_comparativo_datasets(todos_df, ts)

    tabela_comparativa(todos_df, ts)

    print(f"\n  [DONE] Resultados em: {RESULTADOS_PATH}")
    print(f"  Ficheiros:")
    print(f"    bruto_{{dataset}}_{ts}.csv  (um por dataset)")
    print(f"    heatmap_latencia_{{dataset}}_{ts}.png")
    print(f"    heatmap_skipping_{{dataset}}_{ts}.png")
    if len(todos_dfs) > 1:
        print(f"    comparativo_datasets_{ts}.png")
    print(f"    tabela_comparativa_{ts}.csv")
