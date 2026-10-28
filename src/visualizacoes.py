"""
13_visualizacoes.py
Visualizacoes orientadas as metricas do estudo experimental, alinhadas
com o artigo de referencia (Experimental Evaluation of Data Partitioning).

Metricas (so as aplicaveis ao caso single-node / OLAP):
  M1  Query Latency (ms)        — eficiencia de execucao
  M2  Data Skew Ratio (CV)      — uniformidade da distribuicao por particao
  M3  Data Skipping (%)         — metrica propria de data lakes
  M4  Custo de construcao       — tempo de build (s) e espaco (MB)

Modo sem indexacao: compara apenas as 8 tecnicas de PARTICIONAMENTO.
Le o CSV bruto mais recente de cada dataset em resultados/completo/.

Todos os CSV (resultados e validacoes) sao lidos atraves de
tecnicas.normalizar_tecnicas(), que retira a QUILTS e renumera a CompSort
(P9 -> P8). Os resultados gravados antes dessa alteracao podem, assim, ser
reutilizados para regenerar os graficos sem repetir o benchmark.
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
from tecnicas import normalizar_tecnicas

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
    "P1_Range": "#FF991C", "P2_Quantis": "#cb7700", "P3_Gini": "#985800",
    "P4_SOP": "#00c8d2", "P5_Zorder": "#009ea6", "P6_Hilbert": "#00767c",
    "P7_AQWA": "#bbbaff", "P8_CompSort": "#625eff",
}
def cor(p): return CORES.get(p, "#6b6664")
def lbl(p): return p.replace("_", "-")

# ── Indexacao (fase 3) ───────────────────────────────────────────
# Cores das 4 tecnicas de indexacao, usadas nos graficos de barras
# agrupadas (uma barra por indice, dentro do grupo de cada particao).
CORES_IDX = {
    "SemIndex":    "#dbd8d7",
    "I1_ZoneMaps": "#ffcfb4",
    "I2_Bitmap":   "#1CF3FF",
    "I3_Bloom":    "#e7e6ff",
    "I4_ColSketch":"#1e0d00",
}
ORDEM_IDX = ["SemIndex", "I1_ZoneMaps", "I2_Bitmap", "I3_Bloom", "I4_ColSketch"]

def cor_idx(i): return CORES_IDX.get(i, "#908a88")
def lbl_idx(i): return i.replace("_", "-")

# ── Cores semanticas e de UI (todas da paleta do projeto) ────────
# Sinalizacao de significado (nao identidade de tecnica):
COR_BOM   = "#009ea6"   # ciano — bom / correto / abaixo da mediana
COR_MAU   = "#cb7700"   # laranja escuro — mau / errado / acima da mediana
# Neutros de interface:
COR_TXT   = "#484543"   # texto forte, linhas de media, contornos
COR_TXT2  = "#908a88"   # texto secundario, marcas "—"
COR_GRID  = "#dbd8d7"   # cinza claro — grelhas, bandas, bordas de caixa
COR_CAIXA = "#f5f4f3"   # fundo de caixa de texto (derivado do cinza claro)
COR_HEADER = "#484543"  # fundo de cabecalho de tabela
# Realce de anotacao (setas ★ / destaques):
COR_REALCE_EC = "#FF991C"   # contorno/seta laranja
COR_REALCE_FC = "#FFEBD1"   # fundo laranja muito claro

# Colormap divergente da paleta: mau (laranja) -> neutro -> bom (ciano).
# Usado nos heatmaps particao × indexacao. Inverte-se conforme a metrica
# (menor=melhor vs maior=melhor), como o antigo RdYlGn.
from matplotlib.colors import LinearSegmentedColormap
CMAP_BOM = LinearSegmentedColormap.from_list(
    "paleta_mau_bom", [COR_MAU, COR_GRID, COR_BOM])   # esquerda=mau, direita=bom
CMAP_BOM_R = CMAP_BOM.reversed()

def indices_presentes(df):
    """Lista ordenada dos indices presentes no DataFrame."""
    if "indexacao_id" not in df.columns:
        return []
    vistos = set(df["indexacao_id"].dropna().unique())
    ordenados = [i for i in ORDEM_IDX if i in vistos]
    return ordenados + [i for i in sorted(vistos) if i not in ORDEM_IDX]

def tem_indexacao(df):
    """
    True se o dataset foi corrido com a matriz P×I (mais do que um indice).
    Quando so ha 'SemIndex' (fase 1/2), os graficos mantem a forma antiga.
    """
    return len(indices_presentes(df)) > 1

# ═══════════════════════════════════════════════════════════════
def carregar_dados(datasets=None):
    """
    Carrega os resultados em bruto. Por omissao, junta o CSV mais recente
    de CADA dataset encontrado em RESULTADOS_PATH (para que volumes
    diferentes — normal_1x, normal_5x, normal_25x — coexistam num so
    DataFrame). Se 'datasets' for dado, carrega so esses.

    Antes carregava apenas o ultimo CSV (fs[-1]), o que escondia os outros
    volumes; agora deduplica por dataset, ficando com o mais recente de cada.

    O conjunto de tecnicas e normalizado na leitura (ver tecnicas.py).
    """
    fs = sorted(glob.glob(os.path.join(RESULTADOS_PATH, "bruto_*.csv")))
    fs = [f for f in fs if "bruto_completo_" not in os.path.basename(f)] or fs
    if not fs:
        log.error("Sem CSV de resultados. Corre primeiro o benchmark.")
        raise SystemExit(1)

    # agrupar por nome de dataset extraido do ficheiro: bruto_<dataset>_<ts>.csv
    import re
    mais_recente = {}
    for f in fs:
        m = re.match(r"bruto_(.+)_\d{8}_\d{6}\.csv", os.path.basename(f))
        chave = m.group(1) if m else os.path.basename(f)
        mais_recente[chave] = f  # fs ja ordenado -> fica o ultimo (mais recente)

    if datasets:
        mais_recente = {k: v for k, v in mais_recente.items() if k in datasets}
        if not mais_recente:
            log.error(f"Sem CSV para os datasets pedidos: {datasets}")
            raise SystemExit(1)

    partes = []
    for chave, f in mais_recente.items():
        d = pd.read_csv(f)
        n_orig = len(d)
        d = normalizar_tecnicas(d)
        if "dataset" not in d.columns:
            d["dataset"] = chave   # garante a coluna mesmo em CSVs antigos
        partes.append(d)
        extra = f", {n_orig - len(d):,} de tecnicas retiradas" if len(d) != n_orig else ""
        log.info(f"Carregado: {os.path.basename(f)} ({len(d):,} linhas{extra})")
    df = pd.concat(partes, ignore_index=True)
    return df

def ordenar_particoes(parts):
    """Ordena P1..P8 pela ordem numerica."""
    return sorted(parts, key=lambda p: int("".join(c for c in p.split("_")[0] if c.isdigit()) or 0))

# ═══════════════════════════════════════════════════════════════
# M1 — QUERY LATENCY
# ═══════════════════════════════════════════════════════════════

def m1_latencia(df, nome, ts):
    """
    Latencia media por tecnica, separada por tipo de acesso:
      - painel esquerdo: queries SKIPPABLE (beneficiam do particionamento)
      - painel direito:  queries FULL-SCAN (leem tudo; servem de controlo)
    Ambos os paineis partilham a mesma escala no eixo y, para a comparacao
    de magnitudes ser direta. As full-scan isolam o custo da fragmentacao
    (small files) sem o beneficio do skipping a compensa-lo.
    """
    base = df[df.get("perfil_latencia", "normal") == "normal"] if "perfil_latencia" in df else df

    if "tipo_acesso" not in base.columns:
        # fallback: sem a coluna, comporta-se como o grafico antigo (1 painel)
        return _m1_latencia_unico(base, nome, ts)

    sk = base[base["tipo_acesso"] == "skippable"]
    fs = base[base["tipo_acesso"] == "full_scan"]
    parts = ordenar_particoes(base["particao_id"].unique())

    lat_sk = sk.groupby("particao_id")["lat_media_ms"].mean().reindex(parts)
    lat_fs = fs.groupby("particao_id")["lat_media_ms"].mean().reindex(parts)
    ymax = np.nanmax([lat_sk.max(), lat_fs.max()]) * 1.12

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True)

    for ax, lat, titulo in (
        (axL, lat_sk, f"Queries SKIPPABLE  (n={sk['query_id'].nunique() if 'query_id' in sk else len(sk)})"),
        (axR, lat_fs, f"Queries FULL-SCAN  (n={fs['query_id'].nunique() if 'query_id' in fs else len(fs)})"),
    ):
        ax.bar(range(len(parts)), lat.values, color=[cor(p) for p in parts],
               alpha=0.9, edgecolor="black", linewidth=0.6)
        media = np.nanmean(lat.values)
        ax.axhline(media, color=COR_TXT, ls="--", lw=1,
                   label=f"media = {media:.1f} ms")
        for i, v in enumerate(lat.values):
            if not np.isnan(v):
                ax.text(i, v + ymax*0.01, f"{v:.1f}", ha="center",
                        fontsize=8.5, fontweight="bold")
        ax.set_xticks(range(len(parts)))
        ax.set_xticklabels([lbl(p) for p in parts], rotation=25, ha="right", fontsize=8.5)
        ax.set_title(titulo, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    axL.set_ylabel("Query Latency (ms) — menor e melhor")
    axL.set_ylim(0, ymax)
    fig.suptitle(f"M1 · Query Latency por tecnica e tipo de acesso  [{DATASET_LABELS.get(nome, nome)}]",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"M1_latencia_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")


def _m1_latencia_unico(base, nome, ts):
    """Fallback: M1 num so painel (quando nao ha coluna tipo_acesso)."""
    lat = base.groupby("particao_id")["lat_media_ms"].mean()
    parts = ordenar_particoes(lat.index)
    lat = lat.reindex(parts)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(range(len(parts)), lat.values, color=[cor(p) for p in parts], alpha=0.9,
           edgecolor="black", linewidth=0.6)
    media_global = lat.mean()
    ax.axhline(media_global, color=COR_TXT, ls="--", lw=1,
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
    cores = [COR_BOM if v < sk.median() else COR_MAU for v in sk.values]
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
    """Heatmap do data skipping medio por tecnica × genero de query.
    Mostra apenas as queries SKIPPABLE; as full-scan sao omitidas por terem
    skipping nulo por definicao."""
    if "genero" not in df.columns:
        return
    GENEROS_FULL_SCAN = {"agregacao", "having", "ordenacao", "janela"}
    base = df[df.get("tipo_acesso", "skippable") == "skippable"] if "tipo_acesso" in df else df
    if base.empty:
        return
    piv = base.groupby(["particao_id", "genero"])["pct_skipping"].mean().unstack("genero")
    parts = ordenar_particoes(piv.index)
    piv = piv.reindex(parts)
    # ordenar generos pelo skipping medio (mais skipping a direita)
    piv = piv[piv.mean().sort_values().index]

    fig, ax = plt.subplots(figsize=(12, 6))
    # skipping: maior e melhor — ciano (bom) para valores altos, laranja (mau) para baixos
    im = ax.imshow(piv.values, cmap=CMAP_BOM, aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(piv.columns)))
    # marcar cada genero com a sua natureza (todos os exibidos sao skippable)
    rotulos = [f"{g}\n(skippable)" if g not in GENEROS_FULL_SCAN else f"{g}\n(full-scan)"
               for g in piv.columns]
    ax.set_xticklabels(rotulos, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([lbl(p) for p in piv.index], fontsize=9)
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            v = piv.values[i, j]
            if not np.isnan(v):
                # extremos do divergente sao escuros (0 e 100); centro (~50) e claro
                escuro = v > 75 or v < 25
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if escuro else "black", fontweight="bold")
    plt.colorbar(im, label="Data skipping medio (%)")
    ax.set_title(f"M3b · Data skipping por tecnica × genero de query\n[{DATASET_LABELS.get(nome, nome)}]"
                 "  ·  mais escuro = mais skipping  ·  so generos skippable",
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
    """Um mini-grafico de barras por genero, mostrando o skipping das 8 tecnicas."""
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
                    fontsize=14, color=COR_BOM, fontweight="bold")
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
    # latencia: menor e melhor — laranja (mau) para valores altos, ciano (bom) para baixos
    im = ax.imshow(piv.values, cmap=CMAP_BOM_R, aspect="auto", vmin=0, vmax=vmax)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels(piv.columns, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([lbl(p) for p in piv.index], fontsize=9)
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            v = piv.values[i, j]
            if not np.isnan(v):
                # extremos do divergente sao escuros; centro e claro
                rel = v / vmax if vmax else 0.5
                escuro = rel > 0.75 or rel < 0.25
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if escuro else "black", fontweight="bold")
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
# M1b (fase 3) — LATENCIA POR GENERO, um heatmap por tecnica de indexacao
# ═══════════════════════════════════════════════════════════════

def m1b_latencia_heatmap_idx(df, nome, ts):
    """
    Versao do M1b para a matriz P×I: um heatmap tecnica × genero por cada
    tecnica de indexacao (um ficheiro por indice).

    Os graficos partilham a ESCALA DE COR e a ORDEM DOS GENEROS, calculadas
    sobre o conjunto de todos os indices, para poderem ser comparados lado a
    lado: a mesma cor corresponde a mesma latencia em qualquer um deles.
    """
    if "genero" not in df.columns or "indexacao_id" not in df.columns:
        return
    idxs = indices_presentes(df)
    if not idxs:
        return
    parts = ordenar_particoes(df["particao_id"].unique())
    # ordem dos generos e escala comuns a todos os indices
    generos = list(df.groupby("genero")["lat_media_ms"].mean().sort_values().index)
    pivs = {}
    for i_id in idxs:
        sub = df[df["indexacao_id"] == i_id]
        piv = sub.groupby(["particao_id", "genero"])["lat_media_ms"].mean().unstack("genero")
        pivs[i_id] = piv.reindex(index=parts, columns=generos)
    todos = np.concatenate([p.values.astype(float).ravel() for p in pivs.values()])
    if np.isnan(todos).all():
        return
    vmax = np.nanpercentile(todos, 95)

    for i_id in idxs:
        piv = pivs[i_id]
        fig, ax = plt.subplots(figsize=(12, 6))
        # latencia: menor e melhor — laranja (mau) para valores altos, ciano (bom) para baixos
        im = ax.imshow(piv.values.astype(float), cmap=CMAP_BOM_R, aspect="auto",
                       vmin=0, vmax=vmax)
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels(piv.columns, rotation=35, ha="right", fontsize=9)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([lbl(p) for p in piv.index], fontsize=9)
        for i in range(len(piv.index)):
            for j in range(len(piv.columns)):
                v = piv.values[i, j]
                if not pd.isna(v):
                    # extremos do divergente sao escuros; centro e claro
                    rel = v / vmax if vmax else 0.5
                    escuro = rel > 0.75 or rel < 0.25
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if escuro else "black", fontweight="bold")
        plt.colorbar(im, label="Latencia media (ms)")
        ax.set_title(f"M1b · Latencia por tecnica × genero de query  ·  {lbl_idx(i_id)}\n"
                     f"[{DATASET_LABELS.get(nome, nome)}]"
                     "  ·  mais escuro = mais lento  ·  escala comum aos indices",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Genero de query"); ax.set_ylabel("Tecnica de particionamento")
        fig.tight_layout()
        p = os.path.join(VIS_PATH, f"M1b_latencia_genero_{i_id}_{nome}_{ts}.png")
        fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
        log.info(f"  {os.path.basename(p)}")

# ═══════════════════════════════════════════════════════════════
# M1c — LATENCIA POR GENERO (pequenos multiplos: um grafico por genero)
# ═══════════════════════════════════════════════════════════════

def m1c_latencia_multiplos(df, nome, ts):
    """Um mini-grafico de barras por genero, mostrando as 8 tecnicas."""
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
                    fontsize=14, color=COR_BOM, fontweight="bold")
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
                     ha="center", va="center", fontsize=11, color=COR_TXT2,
                     transform=axes[0].transAxes, style="italic",
                     bbox=dict(boxstyle="round,pad=0.6", facecolor=COR_CAIXA, edgecolor=COR_GRID))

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
        tab[0, j].set_facecolor(COR_HEADER); tab[0, j].set_text_props(color="white", fontweight="bold")
    for i, p in enumerate(parts, 1):
        tab[i, 0].set_facecolor(cor(p)); tab[i, 0].set_text_props(color="white", fontweight="bold")
    ax.set_title(f"Resumo de metricas por tecnica  ·  {DATASET_LABELS.get(nome, nome)}",
                 fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"tabela_resumo_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")

# ═══════════════════════════════════════════════════════════════
# VALIDACAO — skipping simulado vs real (DuckDB)
# Le o CSV produzido por validar_skipping.py e mostra a concordancia.
# ═══════════════════════════════════════════════════════════════

def _carregar_validacao(nome):
    """Procura o CSV de validacao mais recente para o dataset."""
    cand = os.path.join(BASE_DIR, "resultados", "validacao")
    fs = sorted(glob.glob(os.path.join(cand, f"validacao_skipping_{nome}_*.csv")))
    if not fs:
        fs = sorted(glob.glob(os.path.join(cand, "validacao_skipping_TODOS_*.csv")))
    if not fs:
        return None
    df = normalizar_tecnicas(pd.read_csv(fs[-1]))
    if "dataset" in df.columns:
        df = df[df["dataset"] == nome]
    return df.dropna(subset=["skip_real_pct"]) if not df.empty else None


def validacao_skipping(nome, ts):
    """
    Figura de validacao da metrica de data skipping:
      - painel esquerdo: scatter simulado vs real, com a diagonal y=x.
        Pontos sobre a diagonal = concordancia perfeita. A cor codifica
        a tecnica; o desvio vertical face a diagonal e o erro.
      - painel direito: tabela-resumo com as estatisticas de concordancia.
    """
    val = _carregar_validacao(nome)
    if val is None or val.empty:
        log.warning(f"  [{nome}] sem CSV de validacao — corre validar_skipping.py primeiro")
        return

    sim = val["skip_simulado_pct"].values
    real = val["skip_real_pct"].values
    erro = val["erro_abs_pp"].abs()
    corr = np.corrcoef(sim, real)[0, 1] if len(val) > 1 else float("nan")

    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.4, 1.0]}
    )

    # ── Painel esquerdo: scatter sim vs real ────────────────────────────
    axL.plot([0, 100], [0, 100], "--", color=COR_TXT2, linewidth=1.4,
             zorder=1, label="concordancia perfeita (y = x)")
    # banda de ±5 pp para contexto visual
    axL.fill_between([0, 100], [-5, 95], [5, 105], color=COR_GRID,
                     alpha=0.25, zorder=0, label="margem ±5 pp")

    if "particao_id" in val.columns:
        for p in ordenar_particoes(val["particao_id"].unique()):
            sub = val[val["particao_id"] == p]
            axL.scatter(sub["skip_simulado_pct"], sub["skip_real_pct"],
                        s=55, color=cor(p), edgecolor="white", linewidth=0.6,
                        alpha=0.9, zorder=3, label=lbl(p))
    else:
        axL.scatter(sim, real, s=55, color=COR_BOM, edgecolor="white",
                    linewidth=0.6, alpha=0.9, zorder=3)

    axL.set_xlim(-3, 103); axL.set_ylim(-3, 103)
    axL.set_xlabel("Data skipping SIMULADO (%)", fontsize=11)
    axL.set_ylabel("Data skipping REAL · DuckDB (%)", fontsize=11)
    axL.set_title("Simulado vs Real — cada ponto e uma query×tecnica",
                  fontsize=12, fontweight="bold")
    axL.grid(alpha=0.25)
    axL.set_aspect("equal", adjustable="box")
    axL.legend(fontsize=7, loc="upper left", ncol=2, framealpha=0.9)

    # ── Painel direito: tabela-resumo de concordancia ───────────────────
    axR.axis("off")
    pct0 = (erro == 0).mean() * 100
    pct5 = (erro <= 5).mean() * 100
    delta = real - sim
    n_real_maior = int((delta > 0.5).sum())
    n_real_menor = int((delta < -0.5).sum())
    n_iguais = int((np.abs(delta) <= 0.5).sum())

    linhas = [
        ["Pares avaliados",            f"{len(val)}"],
        ["Correlacao (sim vs real)",   f"{corr:+.4f}"],
        ["Erro absoluto medio",        f"{erro.mean():.2f} pp"],
        ["Erro absoluto mediano",      f"{np.median(erro):.2f} pp"],
        ["Erro maximo",                f"{erro.max():.2f} pp"],
        ["Pares com erro = 0",         f"{pct0:.0f} %"],
        ["Pares com erro <= 5 pp",     f"{pct5:.0f} %"],
        ["Real > simulado",            f"{n_real_maior}"],
        ["Real ~ simulado (|d|<=0.5)", f"{n_iguais}"],
        ["Real < simulado",            f"{n_real_menor}"],
    ]
    tab = axR.table(cellText=linhas, colLabels=["Metrica", "Valor"],
                    loc="center", cellLoc="left", colWidths=[0.62, 0.30])
    tab.auto_set_font_size(False); tab.set_fontsize(10.5); tab.scale(1, 1.6)
    for j in range(2):
        tab[0, j].set_facecolor(COR_HEADER)
        tab[0, j].set_text_props(color="white", fontweight="bold")
    for i in range(1, len(linhas) + 1):
        tab[i, 1].set_text_props(fontweight="bold")
        if i % 2 == 0:
            for j in range(2):
                tab[i, j].set_facecolor(COR_CAIXA)
    axR.set_title("Concordancia da metrica de skipping",
                  fontsize=12, fontweight="bold", pad=14)

    fig.suptitle(
        f"Validacao do Data Skipping · simulado (partition pruning) vs real (DuckDB)"
        f"  ·  [{DATASET_LABELS.get(nome, nome)}]",
        fontsize=13, fontweight="bold", y=1.0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p = os.path.join(VIS_PATH, f"Mval_skipping_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close()
    log.info(f"  {os.path.basename(p)}")


# ═══════════════════════════════════════════════════════════════
# SCORE — ranking multi-criterio Entropy-Weight + TOPSIS
# (metodo de Huang 2008). Usa o modulo scoring.py.
# Dois scorings independentes e ortogonais:
#   1) DESEMPENHO de query  (latencia + skipping)
#   2) CUSTO de construcao  (tempo de build + espaco)
# ═══════════════════════════════════════════════════════════════

def _plot_ranking(res, nome, ts, *, fname, titulo, xlabel, anotacao_fn, nota):
    """
    Desenha um ranking TOPSIS generico em barras horizontais.

    res         : ResultadoScoring (tem .tabela ordenada e .pesos).
    fname       : nome base do ficheiro png.
    titulo      : titulo do grafico.
    xlabel      : legenda do eixo x.
    anotacao_fn : funcao (particao_id) -> string curta com os valores dos
                  criterios para aquela tecnica (ex.: "lat 8.5ms · skip 35%").
    nota        : texto da caixa de pesos (transparencia metodologica).
    """
    tab = res.tabela
    parts = list(tab.index)                 # ja ordenado por score desc
    scores = tab["score"].values

    y = np.arange(len(parts))[::-1]
    fig, ax = plt.subplots(figsize=(11.5, 0.66 * len(parts) + 2.0))
    ax.barh(y, scores, color=[cor(p) for p in parts],
            edgecolor="black", linewidth=0.5, alpha=0.92, zorder=3)

    LIM = 0.30  # acima deste score o rotulo cabe dentro da barra
    for yi, p, s in zip(y, parts, scores):
        info = anotacao_fn(p)
        if s >= LIM:
            ax.text(0.010, yi, lbl(p), va="center", ha="left",
                    fontsize=10, fontweight="bold", color="white", zorder=5)
            ax.text(s - 0.012, yi, info, va="center", ha="right",
                    fontsize=8, color="white", zorder=5)
            ax.text(s + 0.014, yi, f"{s:.3f}", va="center", ha="left",
                    fontsize=10.5, fontweight="bold", color=COR_TXT, zorder=5)
        else:
            ax.text(s + 0.014, yi, f"{s:.3f}", va="center", ha="left",
                    fontsize=10.5, fontweight="bold", color=COR_TXT, zorder=5)
            ax.text(s + 0.075, yi, f"{lbl(p)}   ·   {info}",
                    va="center", ha="left", fontsize=9, color=COR_TXT, zorder=5)

    ax.set_yticks(y)
    ax.set_yticklabels([f"{i+1}º" for i in range(len(parts))], fontsize=10)
    ax.set_xlim(0, 1.16)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_title(titulo, fontsize=13, fontweight="bold", pad=10)
    ax.grid(axis="x", alpha=0.25, zorder=0)
    ax.invert_yaxis()

    pesos_txt = "Pesos por entropia (objetivos):\n" + "\n".join(
        f"  {c.replace('_',' ')}:  {w:.3f}" for c, w in res.pesos.items()
    )
    pesos_txt += "\n\n" + nota
    fig.text(0.985, 0.015, pesos_txt, ha="right", va="bottom", fontsize=8,
             color=COR_TXT,
             bbox=dict(boxstyle="round,pad=0.5", facecolor=COR_CAIXA,
                       edgecolor=COR_GRID))

    fig.subplots_adjust(bottom=0.16, right=0.97)
    p = os.path.join(VIS_PATH, f"{fname}_{nome}_{ts}.png")
    fig.savefig(p, dpi=140); plt.close()
    log.info(f"  {os.path.basename(p)}")


def score_ranking(df, nome, ts):
    """Ranking 1 — DESEMPENHO de query (latencia + skipping)."""
    try:
        from scoring import score_dataset
    except Exception as e:
        log.warning(f"  [{nome}] scoring.py indisponivel ({e}) — salto o ranking")
        return
    try:
        res = score_dataset(df)
    except Exception as e:
        log.warning(f"  [{nome}] nao foi possivel calcular o score: {e}")
        return

    tab = res.tabela
    lat = tab["latencia_ms"]; sk = tab["skipping_pct"]
    def anota(p):
        return f"lat {lat[p]:.1f}ms · skip {sk[p]:.0f}%"

    _plot_ranking(
        res, nome, ts,
        fname="Mscore_ranking",
        titulo=f"Score 1 · DESEMPENHO (Entropy-Weight + TOPSIS)  [{DATASET_LABELS.get(nome, nome)}]",
        xlabel="Score · Closeness Coefficient do TOPSIS  (0 = pior, 1 = ideal)",
        anotacao_fn=anota,
        nota=("Nota: a entropia pondera pela dispersao;\n"
              "o skipping varia mais entre tecnicas, logo\n"
              "domina o peso (ver discussao na tese)."),
    )


def score_ranking_custo(df, nome, ts):
    """Ranking 2 — CUSTO de construcao (tempo de build + espaco)."""
    try:
        from scoring import score_custo_dataset
    except Exception as e:
        log.warning(f"  [{nome}] scoring.py indisponivel ({e}) — salto o ranking de custo")
        return
    try:
        res, crit = score_custo_dataset(df)
    except Exception as e:
        log.warning(f"  [{nome}] ranking de custo indisponivel: {e}")
        return

    tab = res.tabela
    tem_build = "tempo_build_s" in crit
    mb = tab["tamanho_mb"] if "tamanho_mb" in tab.columns else None
    tb = tab["tempo_build_s"] if tem_build else None

    def anota(p):
        partes = []
        if tem_build:
            partes.append(f"build {tb[p]:.1f}s")
        if mb is not None:
            partes.append(f"{mb[p]:.0f}MB")
        return " · ".join(partes)

    if tem_build:
        nota = ("Nota: ambos sao criterios de custo (menor=melhor).\n"
                "O tempo de build varia mais que o espaco, logo\n"
                "domina o peso (ver discussao na tese).")
    else:
        nota = ("Nota: sem 'tempo_build_s' no CSV — ranking feito\n"
                "SO com o espaco. Corre o benchmark atualizado\n"
                "para incluir o tempo de construcao.")

    _plot_ranking(
        res, nome, ts,
        fname="Mscore_ranking_custo",
        titulo=f"Score 2 · CUSTO de construcao (Entropy-Weight + TOPSIS)  [{DATASET_LABELS.get(nome, nome)}]",
        xlabel="Score · Closeness Coefficient do TOPSIS  (0 = pior, 1 = ideal)",
        anotacao_fn=anota,
        nota=nota,
    )


# ═══════════════════════════════════════════════════════════════
# GRAFICOS COM INDEXACAO (fase 3 — matriz P × I)
#
# Quando o dataset tem mais do que um indice, os graficos de barras passam
# a BARRAS AGRUPADAS: um grupo por tecnica de particionamento, com uma
# barra por tecnica de indexacao dentro do grupo — o efeito do indice sobre
# cada particao fica visivel de imediato.
#
# As tabelas-resumo passam a um HEATMAP por metrica (particao × indexacao).
# ═══════════════════════════════════════════════════════════════

def _barras_agrupadas(df, nome, ts, *, coluna, fname, titulo, ylabel,
                      menor_melhor=True, fmt="{:.1f}", filtro=None,
                      agregacao="mean"):
    """Barras agrupadas: x = particao; dentro do grupo, uma barra por indice."""
    base = df if filtro is None else filtro(df)
    if base.empty or coluna not in base.columns:
        return
    parts = ordenar_particoes(base["particao_id"].unique())
    idxs = indices_presentes(base)
    if not parts or not idxs:
        return

    piv = (base.groupby(["particao_id", "indexacao_id"])[coluna]
               .agg(agregacao).unstack("indexacao_id"))
    piv = piv.reindex(index=parts, columns=idxs)

    n_g, n_b = len(parts), len(idxs)
    largura = 0.8 / n_b
    x = np.arange(n_g)

    fig, ax = plt.subplots(figsize=(max(12, 1.6 * n_g), 6.4))
    for j, i_id in enumerate(idxs):
        vals = piv[i_id].values
        pos = x - 0.4 + largura * (j + 0.5)
        ax.bar(pos, vals, largura * 0.92, label=lbl_idx(i_id),
               color=cor_idx(i_id), edgecolor="black", linewidth=0.5, alpha=0.92)
        for xi, v in zip(pos, vals):
            if not np.isnan(v):
                ax.text(xi, v, fmt.format(v), ha="center", va="bottom",
                        fontsize=6.5, rotation=90)

    if piv.notna().any().any():
        st = piv.stack()
        p_b, i_b = (st.idxmin() if menor_melhor else st.idxmax())
        v_b = st.min() if menor_melhor else st.max()
        jb, gb = idxs.index(i_b), parts.index(p_b)
        ax.annotate(f"★ {lbl(p_b)} + {lbl_idx(i_b)}\n{fmt.format(v_b)}",
                    xy=(gb - 0.4 + largura * (jb + 0.5), v_b),
                    xytext=(0, 26), textcoords="offset points",
                    ha="center", fontsize=8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", fc=COR_REALCE_FC, ec=COR_REALCE_EC),
                    arrowprops=dict(arrowstyle="->", color=COR_REALCE_EC))

    ax.set_xticks(x)
    ax.set_xticklabels([lbl(p) for p in parts], rotation=20, ha="right", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{titulo}  [{DATASET_LABELS.get(nome, nome)}]",
                 fontsize=12, fontweight="bold")
    ax.legend(title="Indexacao", fontsize=8, title_fontsize=8.5,
              ncol=min(len(idxs), 5), loc="upper center",
              bbox_to_anchor=(0.5, -0.14), frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"{fname}_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight")
    plt.close()
    log.info(f"  {os.path.basename(p)}")


def m1_latencia_idx(df, nome, ts):
    """M1 com indexacao: latencia por particao × indice, separada por regime."""
    base = df[df.get("perfil_latencia", "normal") == "normal"] if "perfil_latencia" in df else df
    if "tipo_acesso" not in base.columns:
        _barras_agrupadas(base, nome, ts, coluna="lat_media_ms",
                          fname="M1_latencia",
                          titulo="M1 · Query Latency por particao × indexacao",
                          ylabel="Latencia media (ms) — menor e melhor")
        return
    for regime, fname, titulo in (
        ("skippable", "M1_latencia_skippable",
         "M1 · Latency (queries SKIPPABLE) por particao × indexacao"),
        ("full_scan", "M1_latencia_fullscan",
         "M1 · Latency (queries FULL-SCAN) por particao × indexacao"),
    ):
        _barras_agrupadas(base, nome, ts, coluna="lat_media_ms",
                          fname=fname, titulo=titulo,
                          ylabel="Latencia media (ms) — menor e melhor",
                          filtro=lambda d, r=regime: d[d["tipo_acesso"] == r])


def m2_skew_idx(df, nome, ts):
    """M2 com indexacao. O skew e propriedade da PARTICAO: as barras dentro
    de cada grupo devem ser identicas — o grafico torna isso evidente."""
    _barras_agrupadas(df, nome, ts, coluna="skew_cv",
                      fname="M2_skew",
                      titulo="M2 · Data Skew Ratio (CV) por particao × indexacao",
                      ylabel="Skew (CV) — menor e mais equilibrado",
                      fmt="{:.2f}")


def m3_skipping_idx(df, nome, ts):
    """M3 com indexacao: skipping TOTAL (particao × indice)."""
    f = (lambda d: d[d["tipo_acesso"] == "skippable"]) if "tipo_acesso" in df.columns else None
    _barras_agrupadas(df, nome, ts, coluna="pct_skipping",
                      fname="M3_skipping",
                      titulo="M3 · Data Skipping total por particao × indexacao",
                      ylabel="Data skipping (%) — maior e melhor",
                      menor_melhor=False, fmt="{:.0f}", filtro=f)


def m3d_contributo_indice(df, nome, ts):
    """Contributo ISOLADO do indice (alem do que a particao ja descartou)."""
    if "pct_skip_indice" not in df.columns:
        return
    f = (lambda d: d[d["tipo_acesso"] == "skippable"]) if "tipo_acesso" in df.columns else None
    _barras_agrupadas(df, nome, ts, coluna="pct_skip_indice",
                      fname="M3d_contributo_indice",
                      titulo="M3d · Contributo do INDICE para o skipping (alem da particao)",
                      ylabel="Skipping acrescentado pelo indice (%)",
                      menor_melhor=False, fmt="{:.0f}", filtro=f)


def m4_custo_idx(df, nome, ts):
    """M4 com indexacao: tempo de construcao e espaco, por particao × indice."""
    _barras_agrupadas(df, nome, ts, coluna="tempo_build_s",
                      fname="M4_custo_tempo",
                      titulo="M4 · Tempo de construcao por particao × indexacao",
                      ylabel="Tempo de construcao (s) — menor e melhor", fmt="{:.0f}")
    _barras_agrupadas(df, nome, ts, coluna="tamanho_mb",
                      fname="M4_custo_espaco",
                      titulo="M4 · Espaco em disco por particao × indexacao",
                      ylabel="Espaco (MB) — menor e melhor", fmt="{:.0f}")


def _heatmap_metrica(df, nome, ts, *, coluna, fname, titulo, unidade,
                     menor_melhor=True, fmt="{:.1f}", filtro=None,
                     agregacao="mean"):
    """Heatmap particao (linhas) × indexacao (colunas) para uma metrica."""
    base = df if filtro is None else filtro(df)
    if base.empty or coluna not in base.columns:
        return
    parts = ordenar_particoes(base["particao_id"].unique())
    idxs = indices_presentes(base)
    piv = (base.groupby(["particao_id", "indexacao_id"])[coluna]
               .agg(agregacao).unstack("indexacao_id"))
    piv = piv.reindex(index=parts, columns=idxs)
    if piv.empty or not piv.notna().any().any():
        return

    # ciano = bom, laranja = mau (invertido conforme a metrica)
    cmap_use = CMAP_BOM_R if menor_melhor else CMAP_BOM

    fig, ax = plt.subplots(figsize=(1.5 * len(idxs) + 4.5, 0.58 * len(parts) + 2.8))
    im = ax.imshow(piv.values.astype(float), cmap=cmap_use, aspect="auto")

    vmin, vmax = np.nanmin(piv.values), np.nanmax(piv.values)
    for i in range(len(parts)):
        for j in range(len(idxs)):
            v = piv.values[i, j]
            if v is None or (isinstance(v, float) and np.isnan(v)):
                ax.text(j, i, "—", ha="center", va="center", fontsize=9, color=COR_TXT2)
                continue
            rel = (v - vmin) / (vmax - vmin) if vmax > vmin else 0.5
            escuro = rel > 0.75 or rel < 0.25
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8.5,
                    fontweight="bold", color="white" if escuro else "black")

    st = piv.stack()
    p_b, i_b = (st.idxmin() if menor_melhor else st.idxmax())
    ax.add_patch(plt.Rectangle((idxs.index(i_b) - 0.5, parts.index(p_b) - 0.5), 1, 1,
                               fill=False, edgecolor=COR_TXT, linewidth=2.5))

    ax.set_xticks(range(len(idxs)))
    ax.set_xticklabels([lbl_idx(i) for i in idxs], rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(len(parts)))
    ax.set_yticklabels([lbl(p) for p in parts], fontsize=9)
    ax.set_xlabel("Tecnica de indexacao")
    ax.set_ylabel("Tecnica de particionamento")
    seta = "menor = melhor" if menor_melhor else "maior = melhor"
    ax.set_title(f"{titulo}  [{DATASET_LABELS.get(nome, nome)}]\n"
                 f"{seta} · caixa preta = melhor combinacao",
                 fontsize=11.5, fontweight="bold")
    plt.colorbar(im, label=unidade)
    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"{fname}_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight")
    plt.close()
    log.info(f"  {os.path.basename(p)}")


def tabelas_resumo_idx(df, nome, ts):
    """Uma tabela (heatmap) por metrica: particao × indexacao."""
    so_skip = (lambda d: d[d["tipo_acesso"] == "skippable"]) if "tipo_acesso" in df.columns else None
    _heatmap_metrica(df, nome, ts, coluna="lat_media_ms",
                     fname="tabela_latencia",
                     titulo="Latencia media (queries skippable)",
                     unidade="Latencia (ms)", fmt="{:.1f}", filtro=so_skip)
    _heatmap_metrica(df, nome, ts, coluna="pct_skipping",
                     fname="tabela_skipping",
                     titulo="Data skipping total",
                     unidade="Skipping (%)", menor_melhor=False, fmt="{:.0f}",
                     filtro=so_skip)
    _heatmap_metrica(df, nome, ts, coluna="skew_cv",
                     fname="tabela_skew",
                     titulo="Data skew (CV)",
                     unidade="Skew (CV)", fmt="{:.2f}")
    _heatmap_metrica(df, nome, ts, coluna="tamanho_mb",
                     fname="tabela_espaco",
                     titulo="Espaco em disco",
                     unidade="Espaco (MB)", fmt="{:.0f}")


def _score_barras_agrupadas(res, df, nome, ts, *, fname, titulo, ylabel,
                            anotacao_fn=None, nota=None):
    """
    Score em barras agrupadas: x = particao, uma barra por indice.
    'res' tem res.tabela indexada por (particao_id, indexacao_id).
    """
    tab = res.tabela
    if not isinstance(tab.index, pd.MultiIndex):
        return False   # nao ha matriz P×I; usar o grafico antigo

    parts = ordenar_particoes({p for p, _ in tab.index})
    idxs = indices_presentes(df)
    scores = tab["score"].unstack("indexacao_id").reindex(index=parts, columns=idxs)

    n_g, n_b = len(parts), len(idxs)
    largura = 0.8 / n_b
    x = np.arange(n_g)

    fig, ax = plt.subplots(figsize=(max(13, 1.7 * n_g), 6.6))
    for j, i_id in enumerate(idxs):
        vals = scores[i_id].values
        pos = x - 0.4 + largura * (j + 0.5)
        ax.bar(pos, vals, largura * 0.92, label=lbl_idx(i_id),
               color=cor_idx(i_id), edgecolor="black", linewidth=0.5, alpha=0.92)
        for xi, v in zip(pos, vals):
            if not np.isnan(v):
                ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=6.5, rotation=90)

    # melhor combinacao
    st = scores.stack()
    if len(st):
        p_b, i_b = st.idxmax()
        v_b = st.max()
        jb, gb = idxs.index(i_b), parts.index(p_b)
        extra = f"\n{anotacao_fn((p_b, i_b))}" if anotacao_fn else ""
        ax.annotate(f"★ {lbl(p_b)} + {lbl_idx(i_b)}  {v_b:.3f}{extra}",
                    xy=(gb - 0.4 + largura * (jb + 0.5), v_b),
                    xytext=(0, 30), textcoords="offset points", ha="center",
                    fontsize=8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.35", fc=COR_REALCE_FC, ec=COR_REALCE_EC),
                    arrowprops=dict(arrowstyle="->", color=COR_REALCE_EC))

    ax.set_xticks(x)
    ax.set_xticklabels([lbl(p) for p in parts], rotation=20, ha="right", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.16)
    ax.set_title(f"{titulo}  [{DATASET_LABELS.get(nome, nome)}]",
                 fontsize=12, fontweight="bold")
    ax.legend(title="Indexacao", fontsize=8, title_fontsize=8.5,
              ncol=min(len(idxs), 5), loc="upper center",
              bbox_to_anchor=(0.5, -0.14), frameon=False)
    ax.grid(axis="y", alpha=0.3)

    # caixa com os pesos da entropia
    pesos = " · ".join(f"{c}: {p:.3f}" for c, p in res.pesos.items())
    txt = f"Pesos por entropia: {pesos}"
    if nota:
        txt += f"\n{nota}"
    ax.text(0.99, 0.97, txt, transform=ax.transAxes, ha="right", va="top",
            fontsize=7.5, color=COR_TXT,
            bbox=dict(boxstyle="round,pad=0.4", fc=COR_CAIXA, ec=COR_GRID))

    fig.tight_layout()
    p = os.path.join(VIS_PATH, f"{fname}_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight")
    plt.close()
    log.info(f"  {os.path.basename(p)}")
    return True


def score_ranking_idx(df, nome, ts):
    """Score de DESEMPENHO em barras agrupadas (particao × indice)."""
    try:
        from scoring import score_dataset
        res = score_dataset(df)
    except Exception as e:
        log.warning(f"  [{nome}] score de desempenho indisponivel: {e}")
        return
    tab = res.tabela

    def anota(chave):
        lat = tab.loc[chave, "latencia_ms"]
        sk = tab.loc[chave, "skipping_pct"]
        return f"lat {lat:.1f}ms · skip {sk:.0f}%"

    _score_barras_agrupadas(
        res, df, nome, ts,
        fname="Mscore_ranking",
        titulo="Score 1 · DESEMPENHO (Entropy-Weight + TOPSIS) por particao × indexacao",
        ylabel="Score · Closeness Coefficient  (0 = pior, 1 = ideal)",
        anotacao_fn=anota,
        nota="A entropia pondera pela dispersao; o skipping varia mais\n"
             "entre combinacoes, logo domina o peso.",
    )


def score_ranking_custo_idx(df, nome, ts):
    """Score de CUSTO em barras agrupadas (particao × indice)."""
    try:
        from scoring import score_custo_dataset
        res, crit = score_custo_dataset(df)
    except Exception as e:
        log.warning(f"  [{nome}] score de custo indisponivel: {e}")
        return
    tab = res.tabela
    tem_build = "tempo_build_s" in crit

    def anota(chave):
        partes = []
        if tem_build:
            partes.append(f"build {tab.loc[chave, 'tempo_build_s']:.1f}s")
        if "tamanho_mb" in tab.columns:
            partes.append(f"{tab.loc[chave, 'tamanho_mb']:.0f}MB")
        return " · ".join(partes)

    _score_barras_agrupadas(
        res, df, nome, ts,
        fname="Mscore_ranking_custo",
        titulo="Score 2 · CUSTO de construcao (Entropy-Weight + TOPSIS) por particao × indexacao",
        ylabel="Score · Closeness Coefficient  (0 = pior, 1 = ideal)",
        anotacao_fn=anota,
        nota="Ambos os criterios sao de custo (menor = melhor).\n"
             "O indice acrescenta custo de construcao e espaco.",
    )


def _carregar_validacao_indices(nome):
    """CSV mais recente da validacao de indices para um dataset."""
    padrao = os.path.join(BASE_DIR, "resultados", "validacao",
                          f"validacao_indices_{nome}_*.csv")
    fs = sorted(glob.glob(padrao))
    if not fs:
        return None
    return normalizar_tecnicas(pd.read_csv(fs[-1]))


def validacao_indices(nome, ts):
    """
    Painel de validacao das tecnicas de indexacao (fase 3), com tres vistas:

      (a) CORRECAO — falsos negativos por indice. E o teste critico: um unico
          falso negativo significa que o indice descartou um row group que
          continha dados, e a query daria resultado ERRADO. Tem de ser zero.

      (b) PRECISAO — skipping obtido vs skipping ideal (o que um oraculo
          perfeito conseguiria). A diferenca e o custo de ser conservador:
          os indices leem a mais para nunca perderem dados.

      (c) PERFIL POR GENERO — onde e que cada indice atua. Revela o
          alinhamento (ou desalinhamento) entre a tecnica e o workload.
    """
    df = _carregar_validacao_indices(nome)
    if df is None or df.empty:
        log.warning(f"  [{nome}] sem CSV de validacao de indices — "
                    f"corre validar_indices.py primeiro")
        return

    # cores por tipo de indice (mapeadas dos ids I1..I4)
    COR_TIPO = {"zonemaps": CORES_IDX["I1_ZoneMaps"],
                "bitmap":   CORES_IDX["I2_Bitmap"],
                "bloom":    CORES_IDX["I3_Bloom"],
                "colsketch": CORES_IDX["I4_ColSketch"]}
    NOME_TIPO = {"zonemaps": "I1-ZoneMaps", "bitmap": "I2-Bitmap",
                 "bloom": "I3-Bloom", "colsketch": "I4-ColSketch"}
    ordem = [t for t in ("zonemaps", "bitmap", "bloom", "colsketch")
             if t in set(df["tipo_indice"])]

    g = df.groupby("tipo_indice").agg(
        pares=("query_id", "size"),
        fn=("falsos_negativos", "sum"),
        fp=("falsos_positivos", "mean"),
        obtido=("skipping_indice_pct", "mean"),
        ideal=("skipping_ideal_pct", "mean"),
    ).reindex(ordem)
    g["eficiencia"] = (g["obtido"] / g["ideal"] * 100).where(g["ideal"] > 0, 0)

    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=0.42, wspace=0.24)

    # ── (a) CORRECAO ────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(ordem))
    vals = g["fn"].values
    cores = [COR_BOM if v == 0 else COR_MAU for v in vals]
    ax.bar(x, np.maximum(vals, 0.02), color=cores, edgecolor="black", linewidth=0.6)
    for i, (v, n) in enumerate(zip(vals, g["pares"].values)):
        marca = "✔ 0" if v == 0 else f"✘ {int(v)}"
        ax.text(i, max(v, 0.02), f"  {marca}", ha="center", va="bottom",
                fontsize=11, fontweight="bold",
                color=COR_BOM if v == 0 else COR_MAU)
        ax.text(i, -max(vals.max(), 1) * 0.07, f"{n} pares", ha="center",
                fontsize=7.5, color=COR_TXT2)
    ax.set_xticks(x)
    ax.set_xticklabels([NOME_TIPO.get(t, t) for t in ordem], fontsize=9)
    ax.set_ylabel("Falsos negativos")
    ax.set_ylim(0, max(vals.max() * 1.35, 1))
    ax.set_title("(a) CORRECAO · falsos negativos\n"
                 "row groups descartados que CONTINHAM dados — tem de ser ZERO",
                 fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # ── (b) PRECISAO: obtido vs ideal ───────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    larg = 0.38
    ax.bar(x - larg/2, g["obtido"].values, larg, label="obtido pelo indice",
           color=[COR_TIPO.get(t, COR_TXT2) for t in ordem],
           edgecolor="black", linewidth=0.6)
    ax.bar(x + larg/2, g["ideal"].values, larg, label="ideal (oraculo perfeito)",
           color=COR_GRID, edgecolor="black", linewidth=0.6, hatch="//")
    for i, (o, idl, ef) in enumerate(zip(g["obtido"], g["ideal"], g["eficiencia"])):
        ax.text(i - larg/2, o + 0.8, f"{o:.1f}%", ha="center", fontsize=8, fontweight="bold")
        ax.text(i, max(o, idl) + 3.5, f"eficiencia\n{ef:.0f}%", ha="center",
                fontsize=8, fontweight="bold", color=COR_TXT,
                bbox=dict(boxstyle="round,pad=0.25", fc=COR_CAIXA, ec=COR_GRID))
    ax.set_xticks(x)
    ax.set_xticklabels([NOME_TIPO.get(t, t) for t in ordem], fontsize=9)
    ax.set_ylabel("Data skipping (%)")
    ax.set_ylim(0, max(g["ideal"].max(), g["obtido"].max()) * 1.42)
    ax.set_title("(b) PRECISAO · skipping obtido vs ideal possivel\n"
                 "a diferenca e o custo de ser conservador (le a mais para nao perder dados)",
                 fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    # ── (c) PERFIL POR GENERO ───────────────────────────────────
    ax = fig.add_subplot(gs[1, :])
    piv = df.pivot_table(index="tipo_indice", columns="genero",
                         values="skipping_indice_pct", aggfunc="mean").reindex(ordem)
    piv = piv[piv.mean().sort_values(ascending=False).index]   # generos mais ricos a esquerda
    gen = list(piv.columns)
    xg = np.arange(len(gen))
    larg = 0.8 / len(ordem)
    for j, t in enumerate(ordem):
        pos = xg - 0.4 + larg * (j + 0.5)
        ax.bar(pos, piv.loc[t].values, larg * 0.9, label=NOME_TIPO.get(t, t),
               color=COR_TIPO.get(t, COR_TXT2), edgecolor="black", linewidth=0.4)
    ax.set_xticks(xg)
    ax.set_xticklabels(gen, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Data skipping medio (%)")
    ax.set_title("(c) PERFIL POR GENERO · onde e que cada indice atua\n"
                 "revela o alinhamento entre a tecnica e o workload",
                 fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, ncol=len(ordem), loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle(f"Validacao das tecnicas de indexacao  ·  [{DATASET_LABELS.get(nome, nome)}]",
                 fontsize=14, fontweight="bold", y=0.965)
    p = os.path.join(VIS_PATH, f"Mval_indices_{nome}_{ts}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight")
    plt.close()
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
    pedidos = [args.dataset] if args.dataset else None
    df = carregar_dados(datasets=pedidos)

    datasets = [args.dataset] if args.dataset else sorted(df["dataset"].unique())

    for nome in datasets:
        df_d = df[df["dataset"] == nome]
        if df_d.empty:
            log.warning(f"[{nome}] sem dados"); continue

        com_idx = tem_indexacao(df_d)
        modo = f"matriz P×I ({len(indices_presentes(df_d))} indices)" if com_idx \
               else "so particionamento"
        log.info(f"\n[{nome.upper()}]  modo: {modo}")

        if com_idx:
            # ── Fase 3: barras agrupadas por indice + tabelas P×I ──
            m1_latencia_idx(df_d, nome, ts)
            m1b_latencia_heatmap_idx(df_d, nome, ts)
            m2_skew_idx(df_d, nome, ts)
            m3_skipping_idx(df_d, nome, ts)
            m3d_contributo_indice(df_d, nome, ts)
            m4_custo_idx(df_d, nome, ts)
            tabelas_resumo_idx(df_d, nome, ts)
            score_ranking_idx(df_d, nome, ts)
            score_ranking_custo_idx(df_d, nome, ts)
            validacao_indices(nome, ts)
        else:
            # ── Fases 1/2: so particionamento ──
            m1_latencia(df_d, nome, ts)
            m1b_latencia_heatmap(df_d, nome, ts)
            m1c_latencia_multiplos(df_d, nome, ts)
            m2_skew(df_d, nome, ts)
            m3_skipping(df_d, nome, ts)
            m3b_skipping_heatmap(df_d, nome, ts)
            m3c_skipping_multiplos(df_d, nome, ts)
            m4_custo(df_d, nome, ts)
            tabela_resumo(df_d, nome, ts)
            score_ranking(df_d, nome, ts)
            score_ranking_custo(df_d, nome, ts)

        validacao_skipping(nome, ts)

    # A comparacao cross-volume (por indice / por particao) vive agora no
    # scoring.py, invocada pelo menu via 'scoring.py --comparar-volumes'.
    # Aqui o visualizacoes.py trata so dos graficos por-dataset.
    print(f"\n  [DONE] Graficos em: {VIS_PATH}")
