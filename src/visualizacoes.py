"""
13_visualizacoes.py
Visualizacoes orientadas as metricas do estudo experimental, alinhadas
com o artigo de referencia (Experimental Evaluation of Data Partitioning).

Metricas (so as aplicaveis ao caso single-node / OLAP):
  M1  Query Latency (ms)        — eficiencia de execucao
  M2  Data Skew Ratio (CV)      — uniformidade da distribuicao por particao
  M3  Data Skipping (%)         — metrica propria de data lakes
  M4  Custo de construcao       — tempo de build (s) e espaco (MB)

Modo sem indexacao: compara apenas as 9 tecnicas de PARTICIONAMENTO.
Le o CSV bruto_completo mais recente de resultados/completo/.
"""
import os
import glob
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import BASE_DIR

RESULTADOS_PATH = os.path.join(BASE_DIR, "resultados", "completo")
VIS_PATH        = os.path.join(BASE_DIR, "resultados", "visualizacoes")
os.makedirs(VIS_PATH, exist_ok=True)

DATASET_LABELS = {
    "normal": "Normal (uniforme)",
    "bt_g1":  "BT-G1 (skew temporal)",
    "bt_g2":  "BT-G2 (workload repetitivo)",
    "bt_g3":  "BT-G3 (cardinalidade)",
    "bt_g4":  "BT-G4 (multi-dimensional)",
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S", handlers=[logging.StreamHandler()])
log = logging.getLogger("visualizacoes")

# Paleta consistente por tecnica de particionamento
CORES = {
    "P1_Range": "#6B7280", "P2_Quantis": "#0EA5E9", "P3_Gini": "#0F766E",
    "P4_SOP": "#D97706", "P5_Zorder": "#7C3AED", "P6_Hilbert": "#9333EA",
    "P7_AQWA": "#DC2626", "P8_QUILTS": "#E11D48", "P9_CompSort": "#65A30D",
}
def cor(p): return CORES.get(p, "#64748B")
def lbl(p): return p.replace("_", "-")

# ═══════════════════════════════════════════════════════════════
def carregar_dados():
    fs = sorted(glob.glob(os.path.join(RESULTADOS_PATH, "bruto_completo_*.csv")))
    if not fs:
        fs = sorted(glob.glob(os.path.join(RESULTADOS_PATH, "bruto_*.csv")))
    if not fs:
        log.error("Sem CSV de resultados. Corre primeiro o benchmark.")
        raise SystemExit(1)
    df = pd.read_csv(fs[-1])
    log.info(f"Carregado: {os.path.basename(fs[-1])} ({len(df):,} linhas)")
    return df

def ordenar_particoes(parts):
    """Ordena P1..P9 pela ordem numerica."""
    return sorted(parts, key=lambda p: int("".join(c for c in p.split("_")[0] if c.isdigit()) or 0))

# ═══════════════════════════════════════════════════════════════
# M1 — QUERY LATENCY
# ═══════════════════════════════════════════════════════════════

def m1_latencia(df, nome, ts):
    """Latencia media por tecnica (queries de latencia normal)."""
    base = df[df.get("perfil_latencia", "normal") == "normal"] if "perfil_latencia" in df else df
    lat = base.groupby("particao_id")["lat_media_ms"].mean()
    parts = ordenar_particoes(lat.index)
    lat = lat.reindex(parts)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    cores = [cor(p) for p in parts]
    barras = ax.bar(range(len(parts)), lat.values, color=cores, alpha=0.9,
                    edgecolor="black", linewidth=0.6)
    media_global = lat.mean()
    ax.axhline(media_global, color="#475569", ls="--", lw=1,
               label=f"media = {media_global:.1f} ms")
    for i, v in enumerate(lat.values):
        ax.text(i, v + lat.max()*0.01, f"{v:.1f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(parts)))
    ax.set_xticklabels([lbl(p) for p in parts], rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Query Latency (ms) — menor e melhor")
    ax.set_title(f"M1 · Query Latency por tecnica de particionamento\n[{DATASET_LABELS.get(nome, nome)}]",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"M1_latencia_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")

# ═══════════════════════════════════════════════════════════════
# M2 — DATA SKEW RATIO
# ═══════════════════════════════════════════════════════════════

def m2_skew(df, nome, ts):
    """Coeficiente de variacao dos tamanhos de particao por tecnica."""
    if "skew_cv" not in df.columns:
        log.warning("  skew_cv ausente — reconstroi as matrizes para gerar M2")
        return
    sk = df.groupby("particao_id")["skew_cv"].first()
    parts = ordenar_particoes(sk.index)
    sk = sk.reindex(parts)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    # Verde se equilibrado (baixo CV), vermelho se desigual
    cores = ["#0F766E" if v < sk.median() else "#DC2626" for v in sk.values]
    ax.bar(range(len(parts)), sk.values, color=cores, alpha=0.85,
           edgecolor="black", linewidth=0.6)
    for i, v in enumerate(sk.values):
        ax.text(i, v + sk.max()*0.01, f"{v:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(parts)))
    ax.set_xticklabels([lbl(p) for p in parts], rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Data Skew Ratio (CV) — menor e mais equilibrado")
    ax.set_title(f"M2 · Data Skew Ratio por tecnica\n[{DATASET_LABELS.get(nome, nome)}]"
                 "  ·  CV = desvio-padrao / media dos tamanhos de particao",
                 fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"M2_skew_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")

# ═══════════════════════════════════════════════════════════════
# M3 — DATA SKIPPING
# ═══════════════════════════════════════════════════════════════

def m3_skipping(df, nome, ts):
    """Data skipping medio por tecnica (queries skippable)."""
    base = df[df.get("tipo_acesso", "skippable") == "skippable"] if "tipo_acesso" in df else df
    sk = base.groupby("particao_id")["pct_skipping"].mean()
    parts = ordenar_particoes(sk.index)
    sk = sk.reindex(parts)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    cores = [cor(p) for p in parts]
    ax.bar(range(len(parts)), sk.values, color=cores, alpha=0.9,
           edgecolor="black", linewidth=0.6)
    for i, v in enumerate(sk.values):
        ax.text(i, v + 0.5, f"{v:.0f}%", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(parts)))
    ax.set_xticklabels([lbl(p) for p in parts], rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Data Skipping (%) — maior e melhor")
    ax.set_title(f"M3 · Data Skipping por tecnica\n[{DATASET_LABELS.get(nome, nome)}]",
                 fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"M3_skipping_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")

# ═══════════════════════════════════════════════════════════════
# M3b — DATA SKIPPING POR GENERO (heatmap tecnica × genero)
# ═══════════════════════════════════════════════════════════════

def m3b_skipping_heatmap(df, nome, ts):
    """Heatmap do data skipping medio por tecnica × genero de query."""
    if "genero" not in df.columns:
        return
    base = df[df.get("tipo_acesso", "skippable") == "skippable"] if "tipo_acesso" in df else df
    if base.empty:
        return
    piv = base.groupby(["particao_id", "genero"])["pct_skipping"].mean().unstack("genero")
    parts = ordenar_particoes(piv.index)
    piv = piv.reindex(parts)
    # ordenar generos pelo skipping medio (mais skipping a direita)
    piv = piv[piv.mean().sort_values().index]

    fig, ax = plt.subplots(figsize=(12, 6))
    # skipping: maior e melhor — verde mais escuro = mais skipping
    im = ax.imshow(piv.values, cmap="YlGn", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels(piv.columns, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([lbl(p) for p in piv.index], fontsize=9)
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            v = piv.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 60 else "black", fontweight="bold")
    plt.colorbar(im, label="Data skipping medio (%)")
    ax.set_title(f"M3b · Data skipping por tecnica × genero de query\n[{DATASET_LABELS.get(nome, nome)}]"
                 "  ·  mais escuro = mais skipping",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Genero de query"); ax.set_ylabel("Tecnica de particionamento")
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"M3b_skipping_genero_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")

# ═══════════════════════════════════════════════════════════════
# M3c — DATA SKIPPING POR GENERO (pequenos multiplos: um grafico por genero)
# ═══════════════════════════════════════════════════════════════

def m3c_skipping_multiplos(df, nome, ts):
    """Um mini-grafico de barras por genero, mostrando o skipping das 9 tecnicas."""
    if "genero" not in df.columns:
        return
    base = df[df.get("tipo_acesso", "skippable") == "skippable"] if "tipo_acesso" in df else df
    if base.empty:
        return
    generos = sorted(base["genero"].unique())
    n = len(generos)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.2*nrows))
    axes = np.array(axes).reshape(-1)

    parts = ordenar_particoes(base["particao_id"].unique())
    for idx, g in enumerate(generos):
        ax = axes[idx]
        sub = base[base["genero"] == g].groupby("particao_id")["pct_skipping"].mean().reindex(parts)
        ax.bar(range(len(parts)), sub.values, color=[cor(p) for p in parts],
               alpha=0.9, edgecolor="black", linewidth=0.4)
        # destacar o melhor (MAIOR skipping)
        if sub.notna().any():
            best = int(np.nanargmax(sub.values))
            ax.text(best, sub.values[best], "*", ha="center", va="bottom",
                    fontsize=14, color="#0F766E", fontweight="bold")
        ax.set_title(g, fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(parts)))
        ax.set_xticklabels([p.split("_")[0] for p in parts], rotation=0, fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", alpha=0.25)
        if idx % ncols == 0:
            ax.set_ylabel("Skipping (%)", fontsize=8)
    for k in range(n, len(axes)):
        axes[k].axis("off")

    fig.suptitle(f"M3c · Data skipping por tecnica, em cada genero de query  [{DATASET_LABELS.get(nome, nome)}]"
                 "   (* = melhor por genero)",
                 fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"M3c_skipping_multiplos_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")

# ═══════════════════════════════════════════════════════════════
# M1b — LATENCIA POR GENERO DE QUERY (heatmap tecnica × genero)
# ═══════════════════════════════════════════════════════════════

def m1b_latencia_heatmap(df, nome, ts):
    """Heatmap da latencia media por tecnica × genero de query."""
    if "genero" not in df.columns:
        return
    piv = df.groupby(["particao_id", "genero"])["lat_media_ms"].mean().unstack("genero")
    parts = ordenar_particoes(piv.index)
    piv = piv.reindex(parts)
    # ordenar generos pela latencia media (mais lentos a direita)
    piv = piv[piv.mean().sort_values().index]

    fig, ax = plt.subplots(figsize=(12, 6))
    vmax = np.nanpercentile(piv.values, 95)
    im = ax.imshow(piv.values, cmap="YlOrRd", aspect="auto", vmin=0, vmax=vmax)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels(piv.columns, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([lbl(p) for p in piv.index], fontsize=9)
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            v = piv.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if v > vmax*0.6 else "black", fontweight="bold")
    plt.colorbar(im, label="Latencia media (ms)")
    ax.set_title(f"M1b · Latencia por tecnica × genero de query\n[{DATASET_LABELS.get(nome, nome)}]"
                 "  ·  mais escuro = mais lento",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Genero de query"); ax.set_ylabel("Tecnica de particionamento")
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"M1b_latencia_genero_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")

# ═══════════════════════════════════════════════════════════════
# M1c — LATENCIA POR GENERO (pequenos multiplos: um grafico por genero)
# ═══════════════════════════════════════════════════════════════

def m1c_latencia_multiplos(df, nome, ts):
    """Um mini-grafico de barras por genero, mostrando as 9 tecnicas."""
    if "genero" not in df.columns:
        return
    generos = sorted(df["genero"].unique())
    n = len(generos)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.2*nrows))
    axes = np.array(axes).reshape(-1)

    parts = ordenar_particoes(df["particao_id"].unique())
    for idx, g in enumerate(generos):
        ax = axes[idx]
        sub = df[df["genero"] == g].groupby("particao_id")["lat_media_ms"].mean().reindex(parts)
        ax.bar(range(len(parts)), sub.values, color=[cor(p) for p in parts],
               alpha=0.9, edgecolor="black", linewidth=0.4)
        # destacar o melhor (menor latencia)
        if sub.notna().any():
            best = int(np.nanargmin(sub.values))
            ax.text(best, sub.values[best], "*", ha="center", va="bottom",
                    fontsize=14, color="#0F766E", fontweight="bold")
        ax.set_title(g, fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(parts)))
        ax.set_xticklabels([p.split("_")[0] for p in parts], rotation=0, fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", alpha=0.25)
        if idx % ncols == 0:
            ax.set_ylabel("Latencia (ms)", fontsize=8)
    for k in range(n, len(axes)):
        axes[k].axis("off")

    fig.suptitle(f"M1c · Latencia por tecnica, em cada genero de query  [{DATASET_LABELS.get(nome, nome)}]"
                 "   (* = melhor por genero)",
                 fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"M1c_latencia_multiplos_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")

# ═══════════════════════════════════════════════════════════════
# M4 — CUSTO DE CONSTRUCAO (tempo de build + espaco)
# ═══════════════════════════════════════════════════════════════

def m4_custo(df, nome, ts):
    """Tempo de construcao (s) e espaco em disco (MB) por tecnica."""
    tem_tempo = "tempo_build_s" in df.columns and df["tempo_build_s"].notna().any()
    tem_mb = "tamanho_mb" in df.columns and df["tamanho_mb"].notna().any()
    if not (tem_tempo or tem_mb):
        log.warning("  custo de construcao ausente no CSV — salta M4")
        return

    parts = ordenar_particoes(df["particao_id"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    if tem_tempo:
        t = df.groupby("particao_id")["tempo_build_s"].first().reindex(parts)
        axes[0].bar(range(len(parts)), t.values, color=[cor(p) for p in parts],
                    alpha=0.9, edgecolor="black", linewidth=0.6)
        for i, v in enumerate(t.values):
            axes[0].text(i, v + t.max()*0.01, f"{v:.0f}", ha="center", fontsize=8.5)
        axes[0].set_title("Tempo de construcao (s)", fontweight="bold")
        axes[0].set_ylabel("segundos")
        axes[0].set_xticks(range(len(parts)))
        axes[0].set_xticklabels([lbl(p) for p in parts], rotation=35, ha="right", fontsize=8)
        axes[0].grid(axis="y", alpha=0.3)
    else:
        # Sem dados de tempo de build — mensagem clara em vez de painel vazio
        axes[0].axis("off")
        axes[0].set_title("Tempo de construcao (s)", fontweight="bold")
        axes[0].text(0.5, 0.5,
                     "Tempo de construcao indisponivel\n\n"
                     "Reconstroi as matrizes (script 11) e corre\n"
                     "o benchmark para registar esta metrica.",
                     ha="center", va="center", fontsize=11, color="#64748B",
                     transform=axes[0].transAxes, style="italic",
                     bbox=dict(boxstyle="round,pad=0.6", facecolor="#F1F5F9", edgecolor="#CBD5E1"))

    if tem_mb:
        mb = df.groupby("particao_id")["tamanho_mb"].first().reindex(parts)
        axes[1].bar(range(len(parts)), mb.values, color=[cor(p) for p in parts],
                    alpha=0.9, edgecolor="black", linewidth=0.6)
        for i, v in enumerate(mb.values):
            axes[1].text(i, v + mb.max()*0.01, f"{v:.0f}", ha="center", fontsize=8.5)
        axes[1].set_title("Espaco em disco (MB)", fontweight="bold")
        axes[1].set_ylabel("MB")
    axes[1].set_xticks(range(len(parts)))
    axes[1].set_xticklabels([lbl(p) for p in parts], rotation=35, ha="right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle(f"M4 · Custo de construcao por tecnica  [{DATASET_LABELS.get(nome, nome)}]",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"M4_custo_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")

# ═══════════════════════════════════════════════════════════════
# TABELA RESUMO — todas as metricas por tecnica (estilo artigo)
# ═══════════════════════════════════════════════════════════════

def tabela_resumo(df, nome, ts):
    """Tabela compacta com as 4 metricas por tecnica (uma linha por tecnica)."""
    parts = ordenar_particoes(df["particao_id"].unique())
    base_lat = df[df.get("perfil_latencia", "normal") == "normal"] if "perfil_latencia" in df else df
    base_sk = df[df.get("tipo_acesso", "skippable") == "skippable"] if "tipo_acesso" in df else df

    linhas = []
    for p in parts:
        lat = base_lat[base_lat.particao_id == p]["lat_media_ms"].mean()
        skip = base_sk[base_sk.particao_id == p]["pct_skipping"].mean()
        cv = df[df.particao_id == p]["skew_cv"].iloc[0] if "skew_cv" in df.columns and not df[df.particao_id == p].empty else np.nan
        mb = df[df.particao_id == p]["tamanho_mb"].iloc[0] if "tamanho_mb" in df.columns and not df[df.particao_id == p].empty else np.nan
        linhas.append([lbl(p), f"{lat:.1f}", f"{skip:.0f}",
                       f"{cv:.2f}" if pd.notna(cv) else "—",
                       f"{mb:.0f}" if pd.notna(mb) else "—"])

    fig, ax = plt.subplots(figsize=(9, 0.5 + 0.4*len(linhas)))
    ax.axis("off")
    col_labels = ["Tecnica", "Latency (ms)", "Skipping (%)", "Skew (CV)", "Espaco (MB)"]
    tab = ax.table(cellText=linhas, colLabels=col_labels, loc="center", cellLoc="center")
    tab.auto_set_font_size(False); tab.set_fontsize(10); tab.scale(1, 1.5)
    for j in range(len(col_labels)):
        tab[0, j].set_facecolor("#0F766E"); tab[0, j].set_text_props(color="white", fontweight="bold")
    for i, p in enumerate(parts, 1):
        tab[i, 0].set_facecolor(cor(p)); tab[i, 0].set_text_props(color="white", fontweight="bold")
    ax.set_title(f"Resumo de metricas por tecnica  ·  {DATASET_LABELS.get(nome, nome)}",
                 fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"tabela_resumo_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")

# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None)
    args = parser.parse_args()

    print("=" * 60)
    print("  Visualizacoes orientadas as metricas do estudo")
    print("  M1 Latency · M2 Skew · M3 Skipping · M4 Custo")
    print("=" * 60)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    df = carregar_dados()

    datasets = [args.dataset] if args.dataset else sorted(df["dataset"].unique())
    for nome in datasets:
        df_d = df[df["dataset"] == nome]
        if df_d.empty:
            log.warning(f"[{nome}] sem dados"); continue
        log.info(f"\n[{nome.upper()}]")
        m1_latencia(df_d, nome, ts)
        m1b_latencia_heatmap(df_d, nome, ts)
        m1c_latencia_multiplos(df_d, nome, ts)
        m2_skew(df_d, nome, ts)
        m3_skipping(df_d, nome, ts)
        m3b_skipping_heatmap(df_d, nome, ts)
        m3c_skipping_multiplos(df_d, nome, ts)
        m4_custo(df_d, nome, ts)
        tabela_resumo(df_d, nome, ts)

    print(f"\n  [DONE] Graficos em: {VIS_PATH}")
