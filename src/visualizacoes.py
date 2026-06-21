"""
13_visualizacoes.py
Gera visualizacoes compreensivas dos resultados do benchmark (script 12).

Principios:
  - Quando um grafico colapsa a dimensao de indexacao, usa sempre a
    MELHOR combinacao de cada tecnica de particionamento (nao a media).
  - Inclui graficos DEDICADOS ao efeito da indexacao na latencia.

Graficos gerados (por dataset + comparativos):
  G1  Heatmap particao × genero (skipping) — melhor indexacao por celula
  G2  Scatter trade-off latencia × skipping — melhor combinacao por tecnica
  G3  Ranking horizontal (latencia + skipping) — melhor combinacao
  G4  Vencedor por genero (skipping + tecnica que ganha)
  G5  Efeito da indexacao na latencia (dedicado — todas as indexacoes)
  G6  Melhor indexacao por tecnica de particionamento (qual I escolher)

Lê os CSV brutos de resultados/completo/bruto_<dataset>_<ts>.csv
"""
import os
import sys
import glob
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from config import BASE_DIR

RESULTADOS_PATH = os.path.join(BASE_DIR, "resultados", "completo")
VIS_PATH        = os.path.join(BASE_DIR, "resultados", "visualizacoes")
os.makedirs(VIS_PATH, exist_ok=True)

DATASETS = ["normal", "bt_g1", "bt_g2", "bt_g3", "bt_g4"]
DATASET_LABELS = {
    "normal": "Normal (uniforme)",
    "bt_g1":  "BT-G1 (skew temporal)",
    "bt_g2":  "BT-G2 (workload repetitivo)",
    "bt_g3":  "BT-G3 (cardinalidade)",
    "bt_g4":  "BT-G4 (multi-dimensional)",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler()],
)
log = logging.getLogger("visualizacoes")

# Paleta consistente para tecnicas de particionamento
CORES_PART = {
    "P1_Range": "#888780", "P2_Quantis": "#0EA5E9", "P3_Gini": "#0F766E",
    "P4_SOP": "#D97706", "P5_Zorder": "#7C3AED", "P6_Hilbert": "#9333EA",
    "P7_AQWA": "#DC2626", "P8_QUILTS": "#E11D48", "P9_CompSort": "#65A30D",
}

# ═══════════════════════════════════════════════════════════════
# CARREGAR DADOS
# ═══════════════════════════════════════════════════════════════

def carregar_dados():
    """Carrega o CSV bruto_completo mais recente, ou junta os por dataset."""
    completos = sorted(glob.glob(os.path.join(RESULTADOS_PATH, "bruto_completo_*.csv")))
    if completos:
        df = pd.read_csv(completos[-1])
        log.info(f"Carregado: {os.path.basename(completos[-1])} ({len(df):,} linhas)")
        return df
    # Fallback: juntar os por dataset
    partes = []
    for ds in DATASETS:
        fs = sorted(glob.glob(os.path.join(RESULTADOS_PATH, f"bruto_{ds}_*.csv")))
        if fs:
            partes.append(pd.read_csv(fs[-1]))
    if not partes:
        log.error("Sem CSV de resultados. Corre primeiro 12_benchmark_completo.py")
        sys.exit(1)
    return pd.concat(partes, ignore_index=True)

# ═══════════════════════════════════════════════════════════════
# HELPERS — sempre MELHOR combinacao por tecnica de particionamento
# ═══════════════════════════════════════════════════════════════

def melhor_latencia_por_particao(df):
    """Para cada particao, a latencia da MELHOR indexacao (minima)."""
    porcombo = df.groupby(["particao_id", "indexacao_id"])["lat_media_ms"].mean()
    return porcombo.groupby("particao_id").min()

def melhor_indexacao_latencia(df):
    """Para cada particao, qual a indexacao com menor latencia."""
    porcombo = df.groupby(["particao_id", "indexacao_id"])["lat_media_ms"].mean()
    return porcombo.groupby("particao_id").idxmin().apply(lambda x: x[1])

def melhor_skipping_por_particao(df):
    """Para cada particao, o skipping da melhor combinacao (maximo)."""
    porcombo = df.groupby(["particao_id", "indexacao_id"])["pct_skipping"].mean()
    return porcombo.groupby("particao_id").max()

# ═══════════════════════════════════════════════════════════════
# G1 — Heatmap particao × genero (skipping, melhor indexacao)
# ═══════════════════════════════════════════════════════════════

def g1_heatmap_genero(df, nome, ts):
    df_skip = df[df["tipo_acesso"] == "skippable"]
    if df_skip.empty:
        return
    # Melhor indexacao por (particao, genero)
    piv = (df_skip.groupby(["particao_id", "genero", "indexacao_id"])["pct_skipping"]
           .mean().groupby(["particao_id", "genero"]).max()
           .unstack("genero"))
    piv = piv[piv.mean().sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(12, 6.5))
    im = ax.imshow(piv.values, cmap="RdYlGn", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels(piv.columns, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([p.replace("_", "-") for p in piv.index], fontsize=9)
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            v = piv.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if (v > 60 or v < 20) else "black",
                        fontweight="bold")
    plt.colorbar(im, label="% data skipping (melhor indexação)")
    ax.set_title(f"Data skipping por técnica × género de query\n[{DATASET_LABELS[nome]}]"
                 " — célula = melhor indexação",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Género de query"); ax.set_ylabel("Técnica de particionamento")
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"G1_heatmap_genero_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")

# ═══════════════════════════════════════════════════════════════
# G2 — Scatter trade-off latencia × skipping (melhor combinacao)
# ═══════════════════════════════════════════════════════════════

def g2_scatter_tradeoff(df, nome, ts):
    df_norm = df[df["perfil_latencia"] == "normal"]
    df_skip = df[df["tipo_acesso"] == "skippable"]
    lat = melhor_latencia_por_particao(df_norm)
    skip = melhor_skipping_por_particao(df_skip)
    idx_lat = melhor_indexacao_latencia(df_norm)

    fig, ax = plt.subplots(figsize=(10, 7))
    for p in lat.index:
        cor = CORES_PART.get(p, "#666")
        ax.scatter(lat[p], skip.get(p, 0), s=240, color=cor,
                   edgecolor="black", zorder=3, linewidth=1.2)
        # rotulo com tecnica + melhor indexacao para a latencia
        lbl = f"{p.replace('P','').replace('_','-')}\n({idx_lat[p].replace('I','I').replace('_','-')})"
        ax.annotate(lbl, (lat[p], skip.get(p, 0)),
                    xytext=(9, 4), textcoords="offset points",
                    fontsize=8, fontweight="bold")
    ax.set_xlabel("Latência média (ms) — melhor indexação · menor é melhor →", fontsize=11)
    ax.set_ylabel("Data skipping (%) — maior é melhor ↑", fontsize=11)
    ax.set_title(f"Trade-off latência × data skipping\n[{DATASET_LABELS[nome]}]"
                 " — cada ponto usa a melhor combinação P×I",
                 fontsize=12, fontweight="bold")
    ax.invert_xaxis()
    ax.grid(alpha=0.3, zorder=0)
    if len(skip) > 0:
        ax.axhspan(skip.median(), 100, xmin=0.5, xmax=1, alpha=0.06, color="green")
        ax.text(lat.min(), skip.max(), "zona ideal", fontsize=9,
                style="italic", color="green", ha="right", va="top")
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"G2_scatter_tradeoff_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")

# ═══════════════════════════════════════════════════════════════
# G3 — Ranking horizontal (latencia + skipping, melhor combinacao)
# ═══════════════════════════════════════════════════════════════

def g3_ranking(df, nome, ts):
    df_norm = df[df["perfil_latencia"] == "normal"]
    df_skip = df[df["tipo_acesso"] == "skippable"]
    lat = melhor_latencia_por_particao(df_norm).sort_values()
    skip = melhor_skipping_por_particao(df_skip)
    idx_lat = melhor_indexacao_latencia(df_norm)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    y = range(len(lat))
    labels = [p.replace("_", "-") for p in lat.index]

    cores_lat = ["#0F766E" if v < lat.median() else "#D97706" for v in lat.values]
    ax1.barh(y, lat.values, color=cores_lat, alpha=0.88)
    ax1.set_yticks(y); ax1.set_yticklabels(labels, fontsize=9); ax1.invert_yaxis()
    for i, (p, v) in enumerate(lat.items()):
        ax1.text(v + 0.1, i, f"{v:.1f} ({idx_lat[p].replace('_','-')})",
                 va="center", fontsize=7.5)
    ax1.set_xlabel("Latência média (ms) — melhor indexação")
    ax1.set_title("Latência — menor é melhor", fontweight="bold")
    ax1.grid(axis="x", alpha=0.3)

    skip_ord = skip.reindex(lat.index).fillna(0)
    cores_skip = ["#0F766E" if v > skip.median() else "#DC2626" for v in skip_ord.values]
    ax2.barh(y, skip_ord.values, color=cores_skip, alpha=0.88)
    for i, v in enumerate(skip_ord.values):
        ax2.text(v + 0.5, i, f"{v:.0f}%", va="center", fontsize=8)
    ax2.set_xlabel("Data skipping (%) — melhor combinação")
    ax2.set_title("Skipping — maior é melhor", fontweight="bold")
    ax2.grid(axis="x", alpha=0.3)

    fig.suptitle(f"Ranking de técnicas de particionamento [{DATASET_LABELS[nome]}]",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"G3_ranking_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")

# ═══════════════════════════════════════════════════════════════
# G4 — Vencedor por genero
# ═══════════════════════════════════════════════════════════════

def g4_vencedor_genero(df, nome, ts):
    df_skip = df[df["tipo_acesso"] == "skippable"]
    generos = sorted(df_skip["genero"].unique())
    venc = {}
    for g in generos:
        sub = (df_skip[df_skip["genero"] == g]
               .groupby("particao_id")["pct_skipping"].mean())
        if sub.max() > 0:
            venc[g] = (sub.idxmax(), sub.max())
    if not venc:
        return

    fig, ax = plt.subplots(figsize=(11, 6))
    gs = list(venc.keys())
    vals = [venc[g][1] for g in gs]
    cores = [CORES_PART.get(venc[g][0], "#666") for g in gs]
    ax.bar(range(len(gs)), vals, color=cores, alpha=0.9, edgecolor="black")
    for i, g in enumerate(gs):
        ax.text(i, vals[i] + 1, venc[g][0].replace("_", "-"),
                ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(range(len(gs)))
    ax.set_xticklabels(gs, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Melhor data skipping (%)")
    ax.set_title(f"Técnica vencedora em cada género [{DATASET_LABELS[nome]}]",
                 fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    parts = sorted(set(v[0] for v in venc.values()))
    leg = [Patch(facecolor=CORES_PART.get(p, "#666"), label=p.replace("_", "-")) for p in parts]
    ax.legend(handles=leg, fontsize=8, title="Técnica", loc="upper right")
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"G4_vencedor_genero_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")

# ═══════════════════════════════════════════════════════════════
# G5 — Efeito da INDEXACAO na latencia (dedicado)
# ═══════════════════════════════════════════════════════════════

def g5_efeito_indexacao(df, nome, ts):
    """
    Barras agrupadas: para cada particao, mostra a latencia das 5 indexacoes
    lado a lado. Evidencia o custo/beneficio de cada indexacao.
    """
    df_norm = df[df["perfil_latencia"] == "normal"]
    piv = (df_norm.groupby(["particao_id", "indexacao_id"])["lat_media_ms"]
           .mean().unstack("indexacao_id"))
    particoes = list(piv.index)
    indexacoes = list(piv.columns)
    x = np.arange(len(particoes))
    w = 0.8 / len(indexacoes)
    cores_idx = plt.cm.viridis(np.linspace(0.15, 0.9, len(indexacoes)))

    fig, ax = plt.subplots(figsize=(14, 6.5))
    for i, idx in enumerate(indexacoes):
        offset = (i - len(indexacoes) / 2 + 0.5) * w
        ax.bar(x + offset, piv[idx].values, w, label=idx.replace("_", "-"),
               color=cores_idx[i], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([p.replace("_", "-") for p in particoes],
                       rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Latência média (ms)")
    ax.set_title(f"Efeito da técnica de indexação na latência [{DATASET_LABELS[nome]}]\n"
                 "comparação das 5 indexações por técnica de particionamento",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, title="Indexação", ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"G5_efeito_indexacao_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")

# ═══════════════════════════════════════════════════════════════
# G6 — Melhor indexacao por tecnica (qual escolher)
# ═══════════════════════════════════════════════════════════════

def g6_melhor_indexacao(df, nome, ts):
    """
    Para cada particao, qual a melhor indexacao (latencia) e quanto ganha
    face a pior indexacao. Mostra se vale a pena escolher bem a indexacao.
    """
    df_norm = df[df["perfil_latencia"] == "normal"]
    piv = (df_norm.groupby(["particao_id", "indexacao_id"])["lat_media_ms"]
           .mean().unstack("indexacao_id"))
    melhor = piv.min(axis=1)
    pior = piv.max(axis=1)
    idx_melhor = piv.idxmin(axis=1)
    ganho = (pior - melhor)

    fig, ax = plt.subplots(figsize=(11, 6))
    y = np.arange(len(piv.index))
    ax.barh(y, melhor.values, color="#0F766E", alpha=0.9, label="Melhor indexação")
    ax.barh(y, ganho.values, left=melhor.values, color="#FCA5A5",
            alpha=0.8, label="Penalização da pior indexação")
    ax.set_yticks(y)
    ax.set_yticklabels([p.replace("_", "-") for p in piv.index], fontsize=9)
    ax.invert_yaxis()
    for i, p in enumerate(piv.index):
        ax.text(melhor[p] / 2, i, idx_melhor[p].replace("_", "-"),
                ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
        ax.text(pior[p] + 0.1, i, f"+{ganho[p]:.1f}ms", va="center", fontsize=7.5)
    ax.set_xlabel("Latência média (ms)")
    ax.set_title(f"Melhor indexação por técnica e custo da escolha errada\n"
                 f"[{DATASET_LABELS[nome]}]",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"G6_melhor_indexacao_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")

# ═══════════════════════════════════════════════════════════════
# COMPARATIVO ENTRE DATASETS
# ═══════════════════════════════════════════════════════════════

def g7_comparativo_datasets(df, ts):
    """Heatmap dataset × particao (skipping, melhor combinacao)."""
    df_skip = df[df["tipo_acesso"] == "skippable"]
    piv = (df_skip.groupby(["dataset", "particao_id", "indexacao_id"])["pct_skipping"]
           .mean().groupby(["dataset", "particao_id"]).max()
           .unstack("particao_id"))
    piv = piv.reindex([d for d in DATASETS if d in piv.index])

    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(piv.values, cmap="RdYlGn", aspect="auto", vmin=0, vmax=50)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([p.replace("_", "-") for p in piv.columns],
                       rotation=25, ha="right", fontsize=9)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([DATASET_LABELS[d] for d in piv.index], fontsize=9)
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            v = piv.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if (v > 35 or v < 12) else "black", fontweight="bold")
    plt.colorbar(im, label="% data skipping (melhor combinação)")
    ax.set_title("Data skipping por dataset × técnica de particionamento\n"
                 "célula = melhor combinação P×I",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Técnica de particionamento"); ax.set_ylabel("Conjunto de dados")
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"G7_comparativo_datasets_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")

# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all")
    args = parser.parse_args()

    print("=" * 60)
    print("  Visualizacoes compreensivas dos resultados")
    print("=" * 60)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    df = carregar_dados()

    datasets = DATASETS if args.dataset == "all" else [args.dataset]

    for nome in datasets:
        df_d = df[df["dataset"] == nome]
        if df_d.empty:
            log.warning(f"[{nome}] sem dados")
            continue
        log.info(f"\n[{nome.upper()}]")
        g1_heatmap_genero(df_d, nome, ts)
        g2_scatter_tradeoff(df_d, nome, ts)
        g3_ranking(df_d, nome, ts)
        g4_vencedor_genero(df_d, nome, ts)
        g5_efeito_indexacao(df_d, nome, ts)
        g6_melhor_indexacao(df_d, nome, ts)

    # Comparativo entre datasets (se houver mais de um)
    if len([d for d in datasets if not df[df["dataset"] == d].empty]) > 1:
        log.info("\n[COMPARATIVO]")
        g7_comparativo_datasets(df, ts)

    print(f"\n  [DONE] Visualizacoes em: {VIS_PATH}")
    print(f"  G1 heatmap genero · G2 scatter trade-off · G3 ranking")
    print(f"  G4 vencedor genero · G5 efeito indexacao · G6 melhor indexacao")
    print(f"  G7 comparativo datasets")
