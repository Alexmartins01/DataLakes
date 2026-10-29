"""
visualizacoes.py
Visualizacoes do estudo experimental (versao ART / tabela gerida).

O benchmark avalia DUAS dimensoes, medidas em colunas diferentes do CSV:

  PARTICIONAMENTO  — efeito medido no custo de CARGA da tabela, com pruning
                     aplicado pelo filtro da query:
                       pct_pruning     (% de ficheiros podados)
                       tempo_carga_ms  (tempo de materializacao)
                       skew_cv         (uniformidade das particoes)
  INDEXACAO        — efeito medido na LATENCIA da query sobre a tabela:
                       lat_query_ms          (latencia da query)
                       speedup_vs_baseline   (ganho vs I1_ZoneMaps)
                       tempo_build_indice_ms (custo de construir o indice)

Indices (4): I1_ZoneMaps (baseline) · I2_ART_Simples · I3_ART_Composto ·
             I4_ZoneMaps_Ord.

Le o CSV bruto_<dataset> mais recente de resultados/completo/ e gera, por
dataset, um conjunto de figuras separadas por dimensao. So gera os graficos
de particionamento quando ha mais do que uma tecnica de particao no CSV.
"""
import os
import re
import glob
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from config import BASE_DIR

RESULTADOS_PATH = os.path.join(BASE_DIR, "resultados", "completo")
VIS_PATH        = os.path.join(BASE_DIR, "resultados", "visualizacoes")
os.makedirs(VIS_PATH, exist_ok=True)

DATASET_LABELS = {
    "normal_1x":  "Normal 1x (~1.35M)",
    "normal_5x":  "Normal 5x (~6.75M)",
    "normal_25x": "Normal 25x (~33.75M)",
}
def dlabel(n): return DATASET_LABELS.get(n, n)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S", handlers=[logging.StreamHandler()])
log = logging.getLogger("visualizacoes")

# ── Paleta por tecnica de particionamento (8 tecnicas) ───────────
CORES = {
    "P1_Range": "#FF991C", "P2_Quantis": "#cb7700", "P3_Gini": "#985800",
    "P4_SOP": "#00c8d2", "P5_Zorder": "#009ea6", "P6_Hilbert": "#00767c",
    "P7_AQWA": "#bbbaff", "P8_CompSort": "#625eff",
}
def cor(p): return CORES.get(p, "#6b6664")
def lbl(p): return str(p).replace("_", "-")

# ── Paleta por tecnica de indexacao (4) ──────────────────────────
CORES_IDX = {
    "I1_ZoneMaps":     "#dbd8d7",   # baseline — cinza claro
    "I2_ART_Simples":  "#00c8d2",   # ciano
    "I3_ART_Composto": "#009ea6",   # ciano escuro
    "I4_ZoneMaps_Ord": "#FF991C",   # laranja
}
ORDEM_IDX = ["I1_ZoneMaps", "I2_ART_Simples", "I3_ART_Composto", "I4_ZoneMaps_Ord"]
def cor_idx(i): return CORES_IDX.get(i, "#908a88")
def lbl_idx(i): return str(i).replace("_", "-")

# ── Neutros e semanticos ─────────────────────────────────────────
COR_BOM, COR_MAU = "#009ea6", "#cb7700"
COR_TXT, COR_TXT2, COR_GRID = "#484543", "#908a88", "#dbd8d7"
COR_CAIXA, COR_HEADER = "#f5f4f3", "#484543"
COR_REALCE_EC, COR_REALCE_FC = "#FF991C", "#FFEBD1"

CMAP_BOM = LinearSegmentedColormap.from_list("mau_bom", [COR_MAU, COR_GRID, COR_BOM])
CMAP_BOM_R = CMAP_BOM.reversed()


# ═══════════════════════════════════════════════════════════════
# CARREGAMENTO
# ═══════════════════════════════════════════════════════════════

def carregar_dados(datasets=None):
    """Junta o CSV mais recente de cada dataset em resultados/completo/."""
    fs = sorted(glob.glob(os.path.join(RESULTADOS_PATH, "bruto_*.csv")))
    fs = [f for f in fs if "bruto_completo_" not in os.path.basename(f)] or fs
    if not fs:
        log.error("Sem CSV de resultados. Corre primeiro o benchmark.")
        raise SystemExit(1)
    mais_recente = {}
    for f in fs:
        m = re.match(r"bruto_(.+)_\d{8}_\d{6}\.csv", os.path.basename(f))
        chave = m.group(1) if m else os.path.basename(f)
        mais_recente[chave] = f
    if datasets:
        mais_recente = {k: v for k, v in mais_recente.items() if k in datasets}
    partes = []
    for chave, f in mais_recente.items():
        d = pd.read_csv(f)
        if "dataset" not in d.columns:
            d["dataset"] = chave
        partes.append(d)
        log.info(f"Carregado: {os.path.basename(f)} ({len(d):,} linhas)")
    return pd.concat(partes, ignore_index=True)


def ordenar_particoes(parts):
    return sorted(parts, key=lambda p: int("".join(c for c in p.split("_")[0] if c.isdigit()) or 0))

def indices_presentes(df):
    vistos = set(df["indexacao_id"].dropna().unique()) if "indexacao_id" in df else set()
    return [i for i in ORDEM_IDX if i in vistos] + [i for i in sorted(vistos) if i not in ORDEM_IDX]

def tem_particionamento(df):
    """True se ha mais do que uma tecnica de particao (senao, so indexacao)."""
    return df["particao_id"].nunique() > 1


# ═══════════════════════════════════════════════════════════════
# SCORE DE LATENCIA — latencia reescalada para [0,1] (1 = mais rapida)
# ═══════════════════════════════════════════════════════════════

def _score_latencia(serie):
    """
    Reescala uma serie de latencias (ms) para [0,1]: 1 = a mais rapida do
    conjunto, 0 = a mais lenta. score = (Lmax - L) / (Lmax - Lmin).
    E a metrica preferida em vez do speedup: le-se diretamente como
    'quao rapida e esta tecnica face as outras comparadas'.
    """
    s = serie.astype(float)
    lo, hi = s.min(), s.max()
    if hi == lo:
        return pd.Series(1.0, index=s.index)
    return (hi - s) / (hi - lo)


# ═══════════════════════════════════════════════════════════════
# INDEXACAO · I1 — SCORE DE LATENCIA por indice (barras)
# ═══════════════════════════════════════════════════════════════

def i1_score_indice(df, nome, ts):
    """
    Score de latencia por indice, so em queries de LOOKUP (onde o indice
    atua). 1 = indice mais rapido, 0 = mais lento. E a figura central do
    estudo de indexacao.
    """
    lk = df[df["genero"] == "lookup"]
    if lk.empty:
        return
    idxs = indices_presentes(df)
    lat = lk.groupby("indexacao_id")["lat_query_ms"].mean().reindex(idxs)
    sc = _score_latencia(lat)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.bar(range(len(idxs)), sc.values, color=[cor_idx(i) for i in idxs], alpha=0.9,
           edgecolor="black", linewidth=0.6)
    for i, (v, ms) in enumerate(zip(sc.values, lat.values)):
        if not np.isnan(v):
            ax.text(i, v + 0.015, f"{v:.2f}\n({ms:.1f} ms)", ha="center",
                    fontsize=9, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_xticks(range(len(idxs)))
    ax.set_xticklabels([lbl_idx(i) for i in idxs], rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Score de latencia (1 = mais rapido) — maior e melhor")
    ax.set_title(f"Indexacao · Score de latencia do indice em lookups\n[{dlabel(nome)}]",
                 fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _guardar(fig, f"IDX1_score_latencia_{nome}_{ts}.png")


# ═══════════════════════════════════════════════════════════════
# INDEXACAO · I2 — heatmap speedup query × indice (lookups)
# ═══════════════════════════════════════════════════════════════

def i2_score_heatmap(df, nome, ts):
    """Heatmap do score de latencia por query de lookup × indice. Cada LINHA
    (query) e reescalada para [0,1]: 1 = o indice mais rapido naquela query.
    Mostra em que lookups concretos cada indice ganha."""
    lk = df[df["genero"] == "lookup"]
    if lk.empty:
        return
    idxs = indices_presentes(df)
    piv = lk.pivot_table(index="query_id", columns="indexacao_id",
                         values="lat_query_ms", aggfunc="mean").reindex(columns=idxs)
    if piv.empty:
        return
    # score por linha (query): 1 = mais rapido dessa query
    sc = piv.apply(lambda row: _score_latencia(row), axis=1, result_type="broadcast")
    data = sc.values.astype(float)
    ms = piv.values.astype(float)
    fig, ax = plt.subplots(figsize=(1.4*len(idxs)+4, 0.5*len(piv)+2.5))
    im = ax.imshow(data, cmap=CMAP_BOM, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([lbl_idx(i) for i in piv.columns], rotation=15, ha="right", fontsize=9)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index, fontsize=9)
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            v, t = data[i, j], ms[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}\n{t:.1f}ms", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 0.7 or v < 0.25 else "black", fontweight="bold")
    plt.colorbar(im, ax=ax, label="score de latencia (1 = mais rapido na query)")
    ax.set_title(f"Indexacao · Score de latencia por lookup × indice\n[{dlabel(nome)}]  ·  maior = melhor",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Indice"); ax.set_ylabel("Query de lookup")
    fig.tight_layout()
    _guardar(fig, f"IDX2_score_heatmap_{nome}_{ts}.png")


# ═══════════════════════════════════════════════════════════════
# INDEXACAO · I3 — latencia de query por indice (lookups vs resto)
# ═══════════════════════════════════════════════════════════════

def i3_latencia_indice(df, nome, ts):
    """Latencia absoluta (ms) por indice, lookups (onde o ART atua) vs
    nao-lookups (controlo: devem ficar iguais entre indices)."""
    idxs = indices_presentes(df)
    lk = df[df["genero"] == "lookup"].groupby("indexacao_id")["lat_query_ms"].mean().reindex(idxs)
    ot = df[df["genero"] != "lookup"].groupby("indexacao_id")["lat_query_ms"].mean().reindex(idxs)

    x = np.arange(len(idxs)); w = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.bar(x - w/2, lk.values, w, label="lookups (ART atua)", color=COR_BOM,
           edgecolor="black", linewidth=0.6)
    ax.bar(x + w/2, ot.values, w, label="restantes (controlo)", color=COR_GRID,
           edgecolor="black", linewidth=0.6)
    for i, (a_, b_) in enumerate(zip(lk.values, ot.values)):
        if not np.isnan(a_): ax.text(i-w/2, a_, f"{a_:.1f}", ha="center", va="bottom", fontsize=7.5)
        if not np.isnan(b_): ax.text(i+w/2, b_, f"{b_:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([lbl_idx(i) for i in idxs], rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Latencia media de query (ms) — menor e melhor")
    ax.set_title(f"Indexacao · Latencia por indice\n[{dlabel(nome)}]",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _guardar(fig, f"IDX3_latencia_{nome}_{ts}.png")


# ═══════════════════════════════════════════════════════════════
# INDEXACAO · I4 — custo de construcao do indice (tempo de build)
# ═══════════════════════════════════════════════════════════════

def i4_custo_indice(df, nome, ts):
    """Tempo de construcao do indice por tecnica (custo da indexacao)."""
    idxs = indices_presentes(df)
    tb = df.groupby("indexacao_id")["tempo_build_indice_ms"].mean().reindex(idxs)
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.bar(range(len(idxs)), tb.values, color=[cor_idx(i) for i in idxs],
           alpha=0.9, edgecolor="black", linewidth=0.6)
    for i, v in enumerate(tb.values):
        if not np.isnan(v):
            ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(idxs)))
    ax.set_xticklabels([lbl_idx(i) for i in idxs], rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Tempo de construcao do indice (ms) — menor e melhor")
    ax.set_title(f"Indexacao · Custo de construcao\n[{dlabel(nome)}]  ·  "
                 "I1 = 0 (sem indice secundario)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _guardar(fig, f"IDX4_custo_{nome}_{ts}.png")


# ═══════════════════════════════════════════════════════════════
# INDEXACAO · I5 — heatmap latencia particao × indice
# ═══════════════════════════════════════════════════════════════

def i5_latencia_pi_heatmap(df, nome, ts):
    """Heatmap latencia por particao × indice, sobre as queries SKIPPABLE
    (as que tem filtro de pruning). Util so quando ha varias particoes;
    mostra se o indice vencedor e estavel entre particoes."""
    if not tem_particionamento(df):
        return
    base = df[df.get("tipo_acesso", "skippable") == "skippable"] if "tipo_acesso" in df else df
    if base.empty:
        return
    parts = ordenar_particoes(base["particao_id"].unique())
    idxs = indices_presentes(df)
    piv = (base.groupby(["particao_id", "indexacao_id"])["lat_query_ms"].mean()
           .unstack("indexacao_id").reindex(index=parts, columns=idxs))
    data = piv.values.astype(float)
    fig, ax = plt.subplots(figsize=(1.4*len(idxs)+4, 0.55*len(parts)+2.5))
    vmin, vmax = np.nanmin(data), np.nanmax(data)
    im = ax.imshow(data, cmap=CMAP_BOM_R, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(idxs))); ax.set_xticklabels([lbl_idx(i) for i in idxs], rotation=15, ha="right", fontsize=9)
    ax.set_yticks(range(len(parts))); ax.set_yticklabels([lbl(p) for p in parts], fontsize=9)
    for i in range(len(parts)):
        for j in range(len(idxs)):
            v = data[i, j]
            if not np.isnan(v):
                rel = (v-vmin)/(vmax-vmin) if vmax > vmin else 0.5
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if rel > 0.75 or rel < 0.25 else "black", fontweight="bold")
    # melhor (menor latencia)
    bi, bj = np.unravel_index(np.nanargmin(data), data.shape)
    ax.add_patch(plt.Rectangle((bj-0.5, bi-0.5), 1, 1, fill=False, edgecolor=COR_TXT, linewidth=2.5))
    plt.colorbar(im, ax=ax, label="latencia media (ms)")
    ax.set_title(f"Indexacao · Latencia (queries skippable) por particao × indice\n[{dlabel(nome)}]  ·  "
                 "menor = melhor · caixa = melhor combinacao", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Indice"); ax.set_ylabel("Particao")
    fig.tight_layout()
    _guardar(fig, f"IDX5_latencia_pi_{nome}_{ts}.png")


# ═══════════════════════════════════════════════════════════════
# INDEXACAO · I6 — latencia por particao × genero, UM painel por indice
# ═══════════════════════════════════════════════════════════════

def i6_latencia_genero_por_indice(df, nome, ts):
    """
    Uma figura com UM heatmap por tecnica de indexacao. Cada heatmap mostra a
    latencia media por particao (linhas) × genero de query (colunas), com
    ESCALA COMUM aos quatro paineis — para comparar os indices entre si.

    Verificacao que isto permite: se a latencia reflete sobretudo o INDICE (e
    nao a particao), entao DENTRO de cada painel as linhas (particoes) devem
    ser parecidas, e as diferencas reais devem aparecer ENTRE paineis (I2/I3
    mais claros que I1 nos lookups). Se, pelo contrario, houver um padrao forte
    por particao repetido em todos os paineis, isso aponta para efeito de
    particao/cache, nao de indice.
    """
    if "genero" not in df.columns:
        return
    idxs = indices_presentes(df)
    parts = ordenar_particoes(df["particao_id"].unique())
    # ordenar generos pela latencia media global (mais lentos a direita)
    ordem_gen = (df.groupby("genero")["lat_query_ms"].mean()
                 .sort_values().index.tolist())

    # pivots por indice, na mesma grelha particao×genero
    pivots = {}
    for i_id in idxs:
        sub = df[df["indexacao_id"] == i_id]
        piv = (sub.groupby(["particao_id", "genero"])["lat_query_ms"].mean()
               .unstack("genero").reindex(index=parts, columns=ordem_gen))
        pivots[i_id] = piv
    todos = np.concatenate([p.values[~np.isnan(p.values)] for p in pivots.values() if p.size])
    if todos.size == 0:
        return
    vmin, vmax = float(np.min(todos)), float(np.percentile(todos, 97))

    n = len(idxs); ncols = 2 if n == 4 else min(n, 2)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.0*len(ordem_gen)+4, 0.5*len(parts)*nrows+2.5),
                             squeeze=False)
    axes = axes.reshape(-1)
    im = None
    for k, i_id in enumerate(idxs):
        ax = axes[k]
        data = pivots[i_id].values.astype(float)
        im = ax.imshow(data, cmap=CMAP_BOM_R, aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(ordem_gen)))
        ax.set_xticklabels(ordem_gen, rotation=35, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(parts)))
        ax.set_yticklabels([lbl(p) for p in parts], fontsize=8)
        for i in range(len(parts)):
            for j in range(len(ordem_gen)):
                v = data[i, j]
                if not np.isnan(v):
                    rel = (v - vmin) / (vmax - vmin) if vmax > vmin else 0.5
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                            color="white" if rel > 0.75 or rel < 0.25 else "black", fontweight="bold")
        ax.set_title(lbl_idx(i_id), fontsize=11, fontweight="bold")
    for j in range(n, len(axes)):
        axes[j].axis("off")
    if im is not None:
        fig.colorbar(im, ax=axes[:n].tolist(), label="latencia media (ms)",
                     fraction=0.025, pad=0.02)
    fig.suptitle(f"Indexacao · Latencia por particao × genero, um painel por indice\n"
                 f"[{dlabel(nome)}]  ·  escala comum · mais escuro = mais lento",
                 fontsize=13, fontweight="bold")
    _guardar(fig, f"IDX6_latencia_genero_por_indice_{nome}_{ts}.png")


# ═══════════════════════════════════════════════════════════════
# PARTICIONAMENTO · P1 — pruning por particao
# ═══════════════════════════════════════════════════════════════

def p1_pruning(df, nome, ts):
    """
    % de ficheiros podados por particao, medio sobre TODAS as queries
    SKIPPABLE (nao so as que filtram por coluna de particao). As queries
    skippable que filtram por colunas que a particao nao usa contribuem com
    pruning 0 — baixam a media, o que e correto: refletem que a particao nao
    ajuda essas queries. Maior = a particao poda mais do workload skippable.
    """
    base = df[df.get("tipo_acesso", "skippable") == "skippable"] if "tipo_acesso" in df else df
    base = base.drop_duplicates(["particao_id", "query_id"])
    if base.empty:
        log.info("  (sem queries skippable — P1 ignorado)")
        return
    sk = base.groupby("particao_id")["pct_pruning"].mean()
    parts = ordenar_particoes(sk.index); sk = sk.reindex(parts)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(range(len(parts)), sk.values, color=[cor(p) for p in parts], alpha=0.9,
           edgecolor="black", linewidth=0.6)
    for i, v in enumerate(sk.values):
        ax.text(i, v + 0.6, f"{v:.0f}%", ha="center", fontsize=9, fontweight="bold")
    best = int(np.nanargmax(sk.values))
    ax.patches[best].set_edgecolor("gold"); ax.patches[best].set_linewidth(3)
    ax.set_xticks(range(len(parts)))
    ax.set_xticklabels([lbl(p) for p in parts], rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Ficheiros podados (%) — maior e melhor")
    ax.set_title(f"Particionamento · Pruning por tecnica\n[{dlabel(nome)}]  ·  "
                 "media sobre todas as queries skippable", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _guardar(fig, f"PART1_pruning_{nome}_{ts}.png")


# ═══════════════════════════════════════════════════════════════
# PARTICIONAMENTO · P2 — custo de carga por particao
# ═══════════════════════════════════════════════════════════════

def p2_carga(df, nome, ts):
    """Tempo de carga da tabela por particao (queries com filtro de
    particao). Menos tempo = pruning mais eficaz na materializacao."""
    base = df[df["usa_coluna_particao"] == True].drop_duplicates(["particao_id", "query_id"])  # noqa: E712
    if base.empty:
        return
    t = base.groupby("particao_id")["tempo_carga_ms"].mean()
    parts = ordenar_particoes(t.index); t = t.reindex(parts)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(range(len(parts)), t.values, color=[cor(p) for p in parts], alpha=0.9,
           edgecolor="black", linewidth=0.6)
    for i, v in enumerate(t.values):
        ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(parts)))
    ax.set_xticklabels([lbl(p) for p in parts], rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Tempo de carga (ms) — menor e melhor")
    ax.set_title(f"Particionamento · Custo de carga por tecnica\n[{dlabel(nome)}]",
                 fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _guardar(fig, f"PART2_carga_{nome}_{ts}.png")


# ═══════════════════════════════════════════════════════════════
# PARTICIONAMENTO · P3 — data skew (CV)
# ═══════════════════════════════════════════════════════════════

def p3_skew(df, nome, ts):
    """Coeficiente de variacao dos tamanhos de particao por tecnica."""
    if "skew_cv" not in df.columns or df["skew_cv"].isna().all():
        return
    sk = df.groupby("particao_id")["skew_cv"].first()
    parts = ordenar_particoes(sk.index); sk = sk.reindex(parts)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    cores = [COR_BOM if v < sk.median() else COR_MAU for v in sk.values]
    ax.bar(range(len(parts)), sk.values, color=cores, alpha=0.85,
           edgecolor="black", linewidth=0.6)
    for i, v in enumerate(sk.values):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(parts)))
    ax.set_xticklabels([lbl(p) for p in parts], rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Data Skew Ratio (CV) — menor e mais equilibrado")
    ax.set_title(f"Particionamento · Data Skew por tecnica\n[{dlabel(nome)}]  ·  "
                 "CV = desvio-padrao / media dos tamanhos", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _guardar(fig, f"PART3_skew_{nome}_{ts}.png")


# ═══════════════════════════════════════════════════════════════
# PARTICIONAMENTO · P4 — pruning por particao × genero (heatmap)
# ═══════════════════════════════════════════════════════════════

def p4_pruning_genero(df, nome, ts):
    """Heatmap do pruning medio por particao × genero de query (so queries
    com filtro de particao). Mostra em que generos cada particao brilha."""
    base = df[df["usa_coluna_particao"] == True]  # noqa: E712
    if base.empty or "genero" not in base.columns:
        return
    piv = base.groupby(["particao_id", "genero"])["pct_pruning"].mean().unstack("genero")
    parts = ordenar_particoes(piv.index); piv = piv.reindex(parts)
    piv = piv[piv.mean().sort_values().index]  # generos com mais pruning a direita
    if piv.empty:
        return
    fig, ax = plt.subplots(figsize=(1.1*len(piv.columns)+4, 0.55*len(parts)+2.5))
    data = piv.values.astype(float)
    im = ax.imshow(data, cmap=CMAP_BOM, aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels(piv.columns, rotation=30, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(parts))); ax.set_yticklabels([lbl(p) for p in parts], fontsize=9)
    for i in range(len(parts)):
        for j in range(len(piv.columns)):
            v = data[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 75 or v < 25 else "black", fontweight="bold")
    plt.colorbar(im, ax=ax, label="pruning medio (%)")
    ax.set_title(f"Particionamento · Pruning por tecnica × genero\n[{dlabel(nome)}]",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Genero de query"); ax.set_ylabel("Particao")
    fig.tight_layout()
    _guardar(fig, f"PART4_pruning_genero_{nome}_{ts}.png")


# ═══════════════════════════════════════════════════════════════
# TABELA RESUMO — combinada
# ═══════════════════════════════════════════════════════════════

def tabela_resumo(df, nome, ts):
    """Tabela por indice: score de latencia (lookups), latencia, build."""
    idxs = indices_presentes(df)
    lk = df[df["genero"] == "lookup"]
    lat_por_idx = lk.groupby("indexacao_id")["lat_query_ms"].mean().reindex(idxs)
    sc = _score_latencia(lat_por_idx)
    linhas = []
    for i in idxs:
        tb = df[df.indexacao_id == i]["tempo_build_indice_ms"].mean()
        linhas.append([lbl_idx(i),
                       f"{sc.get(i, float('nan')):.2f}" if pd.notna(sc.get(i, float('nan'))) else "—",
                       f"{lat_por_idx.get(i, float('nan')):.2f}" if pd.notna(lat_por_idx.get(i, float('nan'))) else "—",
                       f"{tb:.0f}" if pd.notna(tb) else "—"])
    fig, ax = plt.subplots(figsize=(8, 0.6 + 0.45*len(linhas)))
    ax.axis("off")
    col = ["Indice", "Score latencia (lookup)", "Latencia lookup (ms)", "Build (ms)"]
    tab = ax.table(cellText=linhas, colLabels=col, loc="center", cellLoc="center")
    tab.auto_set_font_size(False); tab.set_fontsize(10); tab.scale(1, 1.5)
    for j in range(len(col)):
        tab[0, j].set_facecolor(COR_HEADER); tab[0, j].set_text_props(color="white", fontweight="bold")
    for r, i in enumerate(idxs, 1):
        tab[r, 0].set_facecolor(cor_idx(i)); tab[r, 0].set_text_props(fontweight="bold")
    ax.set_title(f"Resumo da indexacao · {dlabel(nome)}", fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    _guardar(fig, f"tabela_resumo_{nome}_{ts}.png")


# ═══════════════════════════════════════════════════════════════
# TABELA DE DESEMPENHO — metricas e dois scores TOPSIS por particao
# ═══════════════════════════════════════════════════════════════

def _melhor_score_por_particao(df, pruning):
    """
    Corre o TOPSIS (scoring.score_dataset) com o modo de pruning dado e
    devolve, por particao, o MELHOR score (o do melhor indice dessa particao).
    Devolve (serie score por particao_id, dict de pesos).
    """
    from scoring import score_dataset
    res = score_dataset(df, pruning=pruning)
    tab = res.tabela
    if not isinstance(tab.index, pd.MultiIndex):
        return None, res.pesos
    tab = tab.reset_index()
    tab.columns = ["particao_id", "indexacao_id"] + list(tab.columns[2:])
    melhor = tab.sort_values("score", ascending=False).drop_duplicates("particao_id")
    return melhor.set_index("particao_id")["score"], res.pesos


def tabela_desempenho(df, nome, ts):
    """
    Tabela de desempenho por TECNICA DE PARTICIONAMENTO, com, por particao:
      - Latencia media das queries SKIPPABLE (ms)
      - Pruning nas queries com filtro de particao (%) — EFICACIA
      - Pruning medio sobre todas as skippable (%)      — COBERTURA
      - Score A (TOPSIS, pruning = eficacia)
      - Score B (TOPSIS, pruning = cobertura)

    Objetivo: olhando so ao 1x, usar o pruning/score como preditor de
    ESCALABILIDADE (quem poda mais le menos dados e escala melhor).
    """
    if not tem_particionamento(df):
        return
    try:
        scA, pesosA = _melhor_score_por_particao(df, "filtro")
        scB, pesosB = _melhor_score_por_particao(df, "skippable")
    except Exception as e:
        log.warning(f"  (tabela de desempenho: scoring indisponivel: {e})")
        scA = scB = None; pesosA = pesosB = {}

    sk = df[df.get("tipo_acesso", "skippable") == "skippable"] if "tipo_acesso" in df else df
    parts = ordenar_particoes(df["particao_id"].unique())

    # latencia media das skippable por particao
    lat = sk.groupby("particao_id")["lat_query_ms"].mean()
    # pruning eficacia (so queries com filtro de particao)
    pe = (df[df["usa_coluna_particao"] == True]  # noqa: E712
          .drop_duplicates(["particao_id", "query_id"])
          .groupby("particao_id")["pct_pruning"].mean())
    # pruning cobertura (todas as skippable)
    pc = (sk.drop_duplicates(["particao_id", "query_id"])
          .groupby("particao_id")["pct_pruning"].mean())

    linhas = []
    for p in parts:
        linhas.append([
            lbl(p),
            f"{lat.get(p, float('nan')):.2f}" if p in lat else "—",
            f"{pe.get(p, 0.0):.0f}" if p in pe else "0",
            f"{pc.get(p, 0.0):.0f}" if p in pc else "0",
            f"{scA.get(p, float('nan')):.3f}" if (scA is not None and p in scA) else "—",
            f"{scB.get(p, float('nan')):.3f}" if (scB is not None and p in scB) else "—",
        ])

    col = ["Particao", "Lat. skippable\n(ms)", "Pruning filtro\n(%)",
           "Pruning medio\n(%)", "Score A\n(eficacia)", "Score B\n(cobertura)"]

    fig, ax = plt.subplots(figsize=(11, 0.7 + 0.5*len(linhas)))
    ax.axis("off")
    tab = ax.table(cellText=linhas, colLabels=col, loc="center", cellLoc="center")
    tab.auto_set_font_size(False); tab.set_fontsize(9.5); tab.scale(1, 1.8)
    for j in range(len(col)):
        tab[0, j].set_facecolor(COR_HEADER); tab[0, j].set_text_props(color="white", fontweight="bold")
    # cor da 1a coluna por particao; realce do melhor Score A e Score B
    for r, p in enumerate(parts, 1):
        tab[r, 0].set_facecolor(cor(p)); tab[r, 0].set_text_props(color="white", fontweight="bold")
    def _realce(col_idx, serie):
        if serie is None or serie.dropna().empty:
            return
        melhor_p = serie.idxmax()
        if melhor_p in parts:
            r = parts.index(melhor_p) + 1
            tab[r, col_idx].set_facecolor("#FFEBD1")
            tab[r, col_idx].set_text_props(fontweight="bold")
    _realce(4, scA); _realce(5, scB)

    pA = " · ".join(f"{c.split('_')[0]}:{w:.2f}" for c, w in pesosA.items()) if pesosA else ""
    ax.set_title(f"Desempenho por particao · {dlabel(nome)}\n"
                 f"Score TOPSIS entropy-weight  ·  A=pruning eficacia, B=pruning cobertura"
                 + (f"  ·  pesos A: {pA}" if pA else ""),
                 fontsize=11, fontweight="bold", pad=14)
    fig.tight_layout()
    _guardar(fig, f"TABELA_desempenho_{nome}_{ts}.png")

    # tambem em CSV, para a tese
    import csv
    csv_path = os.path.join(VIS_PATH, f"TABELA_desempenho_{nome}_{ts}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["particao", "lat_skippable_ms", "pruning_filtro_pct",
                    "pruning_medio_pct", "score_A_eficacia", "score_B_cobertura"])
        for p, linha in zip(parts, linhas):
            w.writerow([p] + linha[1:])
    log.info(f"  TABELA_desempenho_{nome}_{ts}.csv")


# ═══════════════════════════════════════════════════════════════

def _guardar(fig, fname):
    p = os.path.join(VIS_PATH, fname)
    fig.savefig(p, dpi=140, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  {fname}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    args = ap.parse_args()

    print("=" * 60)
    print("  Visualizacoes — Indexacao (ART) e Particionamento")
    print("=" * 60)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    pedidos = [args.dataset] if args.dataset else None
    df = carregar_dados(datasets=pedidos)
    datasets = [args.dataset] if args.dataset else sorted(df["dataset"].unique())

    for nome in datasets:
        d = df[df["dataset"] == nome]
        if d.empty:
            log.warning(f"[{nome}] sem dados"); continue
        tp = tem_particionamento(d)
        log.info(f"\n[{nome.upper()}]  particoes={d['particao_id'].nunique()} · "
                 f"indices={len(indices_presentes(d))}")

        # Indexacao (sempre)
        i1_score_indice(d, nome, ts)
        i2_score_heatmap(d, nome, ts)
        i3_latencia_indice(d, nome, ts)
        i4_custo_indice(d, nome, ts)
        i5_latencia_pi_heatmap(d, nome, ts)
        i6_latencia_genero_por_indice(d, nome, ts)
        tabela_resumo(d, nome, ts)

        # Particionamento (so se houver mais do que uma particao)
        if tp:
            p1_pruning(d, nome, ts)
            p2_carga(d, nome, ts)
            p3_skew(d, nome, ts)
            p4_pruning_genero(d, nome, ts)
            tabela_desempenho(d, nome, ts)
        else:
            log.info("  (so uma particao — graficos de particionamento ignorados)")

    print(f"\n  [DONE] Graficos em: {VIS_PATH}")
