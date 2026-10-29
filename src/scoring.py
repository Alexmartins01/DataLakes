"""
scoring.py
═══════════════════════════════════════════════════════════════════════════
Scoring multi-criterio (Entropy-Weight + TOPSIS) para rankear as combinacoes
particao × indice, seguindo:

    J. Huang, "Combining Entropy Weight and TOPSIS Method for Information
    System Selection", IEEE Int. Conf. on Cybernetics and Intelligent
    Systems, Qingdao, 2008, pp. 1281-1284.

Duas fases:
  1. ENTROPY WEIGHT — pesos OBJETIVOS por criterio, derivados da dispersao
     dos dados (um criterio que separa mais as alternativas carrega mais
     informacao -> mais peso). Elimina a escolha subjetiva de pesos.
  2. TOPSIS — ordena pela proximidade a uma solucao ideal (perto do ideal
     positivo, longe do negativo).

Dois scorings ortogonais, adaptados ao estudo ART:

  DESEMPENHO (maior score = melhor a responder):
    - lat_query_ms  : CUSTO     (menor e melhor) — latencia da query (indice)
    - pct_pruning   : BENEFICIO (maior e melhor) — pruning da particao

  CUSTO de construcao (maior score = mais barato):
    - tempo_build_indice_ms : CUSTO (menor e melhor) — construir o indice
    - tempo_carga_ms        : CUSTO (menor e melhor) — materializar a tabela

Uso CLI:
    python scoring.py --dataset normal_1x
═══════════════════════════════════════════════════════════════════════════
"""
import os
import glob
import argparse
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

try:
    from config import BASE_DIR
    RESULTADOS_PATH = os.path.join(BASE_DIR, "resultados", "completo")
except Exception:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    RESULTADOS_PATH = os.path.join(BASE_DIR, "resultados", "completo")

ORDEM_TECNICAS = ["P1_Range", "P2_Quantis", "P3_Gini", "P4_SOP", "P5_Zorder",
                  "P6_Hilbert", "P7_AQWA", "P8_CompSort"]
ORDEM_IDX = ["I1_ZoneMaps", "I2_ART_Simples", "I3_ART_Composto", "I4_ZoneMaps_Ord"]


@dataclass
class ResultadoScoring:
    tabela: pd.DataFrame
    pesos: dict = field(default_factory=dict)
    entropia: dict = field(default_factory=dict)
    matriz: pd.DataFrame = None
    beneficio: dict = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════════
# 1) ENTROPY WEIGHT
# ═══════════════════════════════════════════════════════════════════════════

def pesos_entropia(X):
    """Pesos por entropia de informacao. X: (m alternativas × n criterios), >=0."""
    X = np.asarray(X, dtype=float)
    m, n = X.shape
    if m < 2:
        raise ValueError("Sao precisas pelo menos 2 alternativas.")
    col_sum = X.sum(axis=0, keepdims=True)
    col_sum[col_sum == 0] = 1.0
    P = X / col_sum
    k = 1.0 / np.log(m)
    P_safe = np.where(P > 0, P, 1e-12)
    E = np.clip(-k * (P_safe * np.log(P_safe)).sum(axis=0), 0.0, 1.0)
    d = 1.0 - E
    w = np.full(n, 1.0 / n) if d.sum() == 0 else d / d.sum()
    return w, E


# ═══════════════════════════════════════════════════════════════════════════
# 2) TOPSIS
# ═══════════════════════════════════════════════════════════════════════════

def topsis(X, pesos, beneficio):
    """TOPSIS. beneficio[j]: True=maior-melhor, False=menor-melhor."""
    X = np.asarray(X, dtype=float)
    w = np.asarray(pesos, dtype=float)
    benef = np.asarray(beneficio, dtype=bool)
    norm = np.sqrt((X ** 2).sum(axis=0, keepdims=True)); norm[norm == 0] = 1.0
    V = (X / norm) * w
    Aplus = np.where(benef, V.max(axis=0), V.min(axis=0))
    Aminus = np.where(benef, V.min(axis=0), V.max(axis=0))
    Dplus = np.sqrt(((V - Aplus) ** 2).sum(axis=1))
    Dminus = np.sqrt(((V - Aminus) ** 2).sum(axis=1))
    denom = Dplus + Dminus; denom[denom == 0] = 1e-12
    return {"score": Dminus / denom, "Dmais": Dplus, "Dmenos": Dminus}


def entropy_topsis(matriz, beneficio):
    crit = list(matriz.columns)
    w, E = pesos_entropia(matriz.values.astype(float))
    top = topsis(matriz.values.astype(float), w, [bool(beneficio[c]) for c in crit])
    tabela = matriz.copy()
    tabela["D+"], tabela["D-"], tabela["score"] = top["Dmais"], top["Dmenos"], top["score"]
    tabela = tabela.sort_values("score", ascending=False)
    tabela.insert(0, "rank", range(1, len(tabela) + 1))
    return ResultadoScoring(
        tabela=tabela,
        pesos={c: float(wi) for c, wi in zip(crit, w)},
        entropia={c: float(ei) for c, ei in zip(crit, E)},
        matriz=matriz, beneficio=dict(beneficio))


# ═══════════════════════════════════════════════════════════════════════════
# MATRIZES DE DECISAO
# ═══════════════════════════════════════════════════════════════════════════

def indices_presentes(df):
    vistos = set(df["indexacao_id"].dropna().unique()) if "indexacao_id" in df else set()
    return [i for i in ORDEM_IDX if i in vistos] + [i for i in sorted(vistos) if i not in ORDEM_IDX]

def tem_particionamento(df):
    return df["particao_id"].nunique() > 1

def _chaves(df):
    """Agrupar por combinacao particao×indice (ou so indice se 1 particao)."""
    return ["particao_id", "indexacao_id"] if tem_particionamento(df) else ["indexacao_id"]

def _ordenar(M, df):
    if isinstance(M.index, pd.MultiIndex):
        idxs = indices_presentes(df)
        chave = lambda t: (ORDEM_TECNICAS.index(t[0]) if t[0] in ORDEM_TECNICAS else 99,
                           idxs.index(t[1]) if t[1] in idxs else 99)
        return M.reindex(sorted(M.index, key=chave))
    idxs = indices_presentes(df)
    ordem = [i for i in idxs if i in M.index] + [i for i in M.index if i not in idxs]
    return M.reindex(ordem)


def matriz_desempenho(df, pruning="filtro"):
    """
    Desempenho por combinacao. Criterios:
      lat_query_ms : latencia media das queries SKIPPABLE (indice) — menor e melhor
      pct_pruning  : pruning da particao                            — maior e melhor

    `pruning` escolhe como medir o pruning:
      "filtro"    — media SO sobre as queries que filtram por coluna de
                    particao (usa_coluna_particao=True). Mede a EFICACIA do
                    pruning quando a particao pode atuar (valores altos).
      "skippable" — media sobre TODAS as queries skippable. Queries que filtram
                    por colunas que a particao nao usa entram com pruning 0.
                    Mede a COBERTURA do pruning no workload (valores baixos).
    """
    chaves = _chaves(df)
    sk = df[df.get("tipo_acesso", "skippable") == "skippable"] if "tipo_acesso" in df else df
    lat = sk.groupby(chaves)["lat_query_ms"].mean()
    if pruning == "skippable":
        base_p = sk.drop_duplicates(list(chaves) + ["query_id"])
    else:  # "filtro"
        base_p = df[df["usa_coluna_particao"] == True].drop_duplicates(list(chaves) + ["query_id"])  # noqa: E712
    pp = base_p.groupby(chaves)["pct_pruning"].mean()
    M = pd.DataFrame({"lat_query_ms": lat, "pct_pruning": pp})
    M["pct_pruning"] = M["pct_pruning"].fillna(0.0)
    M = M.dropna(subset=["lat_query_ms"])
    return _ordenar(M, df)

BENEFICIO_DESEMPENHO = {"lat_query_ms": False, "pct_pruning": True}

def score_dataset(df, pruning="filtro"):
    """Score TOPSIS de desempenho. `pruning`: 'filtro' (eficacia) ou
    'skippable' (cobertura) — ver matriz_desempenho."""
    return entropy_topsis(matriz_desempenho(df, pruning=pruning), BENEFICIO_DESEMPENHO)


def matriz_custo(df):
    """
    Custo de construcao por combinacao. Criterios (ambos menor=melhor):
      tempo_build_indice_ms : construir o indice
      tempo_carga_ms        : materializar a tabela (carga)
    Propriedades da combinacao -> usa-se a media.
    """
    chaves = _chaves(df)
    cols = {}
    if "tempo_build_indice_ms" in df.columns:
        tb = df.groupby(chaves)["tempo_build_indice_ms"].mean()
        if tb.notna().any():
            cols["tempo_build_indice_ms"] = tb
    if "tempo_carga_ms" in df.columns:
        tc = df.groupby(chaves)["tempo_carga_ms"].mean()
        if tc.notna().any():
            cols["tempo_carga_ms"] = tc
    if not cols:
        raise ValueError("Sem criterios de custo no CSV.")
    M = pd.DataFrame(cols).dropna()
    # TOPSIS/entropia exigem valores >=0 e dispersao; se uma coluna for toda 0
    # (ex.: build do I1=0 em todas), mantem-se: a entropia trata o caso.
    ordem = [c for c in ("tempo_build_indice_ms", "tempo_carga_ms") if c in M.columns]
    return _ordenar(M[ordem], df)

BENEFICIO_CUSTO = {"tempo_build_indice_ms": False, "tempo_carga_ms": False}

def score_custo_dataset(df):
    M = matriz_custo(df)
    benef = {c: BENEFICIO_CUSTO[c] for c in M.columns}
    return entropy_topsis(M, benef), list(M.columns)


# ═══════════════════════════════════════════════════════════════════════════
# COMPARACAO CROSS-VOLUME — score de latencia ao longo de 1x/5x/25x
#
# O "score de latencia" reescala a latencia para [0,1] DENTRO de cada volume
# (1 = mais rapida desse volume, 0 = mais lenta). Normalizar por volume faz o
# foco recair na ORDEM relativa das tecnicas e em como ela muda com a escala,
# e nao na degradacao absoluta (que cresce sempre com o volume).
#
# So funciona bem com >= 2 volumes COMPLETOS. Com um volume so-P1 (ex.: 25x
# ainda por gerar), as curvas desse volume ficam degeneradas — gerar na mesma,
# mas ler com essa ressalva.
# ═══════════════════════════════════════════════════════════════════════════

CORES_PART = {"P1_Range":"#FF991C","P2_Quantis":"#cb7700","P3_Gini":"#985800",
              "P4_SOP":"#00c8d2","P5_Zorder":"#009ea6","P6_Hilbert":"#00767c",
              "P7_AQWA":"#bbbaff","P8_CompSort":"#625eff"}
ESTILO_PART = {"P1_Range":("o",True),"P2_Quantis":("s",False),"P3_Gini":("D",True),
               "P4_SOP":("^",False),"P5_Zorder":("v",True),"P6_Hilbert":("P",False),
               "P7_AQWA":("X",True),"P8_CompSort":("*",False)}
CORES_IDX = {"I1_ZoneMaps":"#908a88","I2_ART_Simples":"#00c8d2",
             "I3_ART_Composto":"#009ea6","I4_ZoneMaps_Ord":"#FF991C"}

def _cor_part(t): return CORES_PART.get(t, "#908a88")
def _cor_idx(i):  return CORES_IDX.get(i, "#908a88")
def _lbl(t):      return str(t).replace("_", "-")

def _csv_mais_recente_de(nome):
    fs = sorted(glob.glob(os.path.join(RESULTADOS_PATH, f"bruto_{nome}_*.csv")))
    return fs[-1] if fs else None

def _ordenar_volumes(nomes):
    def mult(n):
        try: return int(n.rsplit("_", 1)[1].rstrip("xX"))
        except Exception: return 0
    return sorted(nomes, key=mult)


def comparar_latencia_volumes(nomes, out_dir=None, modo="ms"):
    """
    Evolucao da latencia (melhor combinacao P+I de cada particao) com o volume,
    em dois paineis (skippable / full_scan). Cada curva e uma particao; a
    etiqueta em cada ponto e o indice vencedor nesse volume.

    modo="ms"    -> latencia ABSOLUTA (ms). Mostra a magnitude real; em
                    full-scan ve-se que os indices estao colados (o indice nao
                    atua) e que o volume e que domina.
    modo="score" -> SCORE normalizado por volume ([0,1], 1=mais rapida). Mostra
                    a ordem relativa das tecnicas; util em skippable, mas em
                    full-scan amplifica diferencas de <1ms (ler com cautela).
    """
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nomes = _ordenar_volumes(nomes)
    regimes = ["skippable", "full_scan"]
    lat = {r: {} for r in regimes}       # regime -> particao -> volume -> ms
    melhor = {r: {} for r in regimes}    # regime -> particao -> volume -> indice
    volumes_ok = []
    for nome in nomes:
        caminho = _csv_mais_recente_de(nome)
        if not caminho:
            print(f"  [aviso] sem CSV para {nome}"); continue
        df = pd.read_csv(caminho)
        if "tipo_acesso" not in df.columns:
            print(f"  [aviso] {nome} sem tipo_acesso"); continue
        volumes_ok.append(nome)
        for r in regimes:
            sub = df[df["tipo_acesso"] == r]
            med = sub.groupby(["particao_id", "indexacao_id"])["lat_query_ms"].mean()
            for tec in med.index.get_level_values(0).unique():
                serie = med.xs(tec, level=0)
                lat[r].setdefault(tec, {})[nome] = float(serie.min())
                melhor[r].setdefault(tec, {})[nome] = serie.idxmin()

    if len(volumes_ok) < 2:
        print("  [erro] sao precisos pelo menos 2 volumes."); return None

    def abrev(i): return "I1" if i == "I1_ZoneMaps" else i.split("_")[0]

    # score normalizado por (regime, volume), quando modo="score"
    extremos = {r: {} for r in regimes}
    if modo == "score":
        for r in regimes:
            for v in volumes_ok:
                vals = [lat[r][t][v] for t in lat[r] if v in lat[r][t]]
                extremos[r][v] = (min(vals), max(vals)) if vals else (0.0, 1.0)
    def yval(r, v, l):
        if modo != "score":
            return l
        lo, hi = extremos[r][v]
        return 1.0 if hi == lo else (hi - l) / (hi - lo)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=(modo == "score"))
    x = list(range(len(volumes_ok)))
    tecnicas = [t for t in ORDEM_TECNICAS if t in lat["skippable"] or t in lat["full_scan"]]
    for ax, r in zip(axes, regimes):
        for tec in tecnicas:
            if tec not in lat[r]: continue
            vols = [v for v in volumes_ok if v in lat[r][tec]]
            xs = [i for i, v in enumerate(volumes_ok) if v in lat[r][tec]]
            ys = [yval(r, v, lat[r][tec][v]) for v in vols]
            mk, fill = ESTILO_PART.get(tec, ("o", True)); c = _cor_part(tec)
            ax.plot(xs, ys, "-", color=c, lw=2, marker=mk, markersize=9, label=_lbl(tec),
                    markerfacecolor=(c if fill else "white"), markeredgecolor=c, markeredgewidth=1.6)
            for xi, v, yi in zip(xs, vols, ys):
                ax.annotate(abrev(melhor[r][tec][v]), (xi, yi), textcoords="offset points",
                            xytext=(0, 6), ha="center", fontsize=6, color=c, fontweight="bold")
        ax.set_title("Queries SKIPPABLE" if r == "skippable" else "Queries FULL-SCAN",
                     fontsize=12, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels([v.rsplit("_", 1)[-1] for v in volumes_ok], fontsize=11)
        ax.set_xlabel("Volume de dados"); ax.grid(alpha=0.25)
        if modo == "score":
            ax.set_ylim(-0.05, 1.05); ax.margins(x=0.08)
        else:
            ax.margins(x=0.08, y=0.12)
    if modo == "score":
        axes[0].set_ylabel("Score de latencia relativo (1 = mais rapida do volume)")
        subt = "score normalizado por volume — foco na ordem das tecnicas"
        sufixo = "score"
    else:
        for ax in axes:
            ax.set_ylabel("Latencia da melhor combinacao P+I (ms) — menor e melhor")
        subt = "latencia absoluta em ms — magnitude real"
        sufixo = "ms"
    axes[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5),
                   title="Particao (etiqueta = indice vencedor)")
    fig.suptitle(f"Evolucao da latencia com o volume de dados\n"
                 f"(cada curva = melhor combinacao P+I da particao · {subt})",
                 fontsize=13, fontweight="bold", y=1.04)
    fig.tight_layout()
    out_dir = out_dir or RESULTADOS_PATH; os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir, f"comparacao_volumes_latencia_{sufixo}.png")
    fig.savefig(png, dpi=140, bbox_inches="tight"); plt.close()
    print(f"\n  Guardado: {png}"); return png


def _recolher(nomes, regime="skippable"):
    """lat[indice][particao][volume] = ms, para um regime."""
    nomes = _ordenar_volumes(nomes)
    lat, volumes_ok, idxs = {}, [], set()
    for nome in nomes:
        caminho = _csv_mais_recente_de(nome)
        if not caminho: continue
        df = pd.read_csv(caminho)
        if "indexacao_id" not in df.columns: continue
        if "tipo_acesso" in df.columns:
            df = df[df["tipo_acesso"] == regime]
        if df.empty: continue
        volumes_ok.append(nome)
        med = df.groupby(["indexacao_id", "particao_id"])["lat_query_ms"].mean()
        for (i_id, part), v in med.items():
            idxs.add(i_id); lat.setdefault(i_id, {}).setdefault(part, {})[nome] = float(v)
    idxs = [i for i in ORDEM_IDX if i in idxs] + [i for i in sorted(idxs) if i not in ORDEM_IDX]
    return lat, volumes_ok, idxs


def comparar_latencia_por_indice(nomes, out_dir=None, regime="skippable", modo="ms"):
    """Um painel por indice; dentro, as particoes por volume.
    modo="ms": latencia absoluta (escala comum, compara indices entre si).
    modo="score": normalizado por volume dentro de cada indice (ordem das particoes)."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lat, volumes_ok, idxs = _recolher(nomes, regime)
    if len(volumes_ok) < 2 or not idxs:
        print(f"  [erro] ({regime}) precisas de >=2 volumes com indexacao."); return None
    n = len(idxs); ncols = 2 if n == 4 else min(n, 3); nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2*ncols, 4.6*nrows), sharey=True, squeeze=False)
    axes = axes.reshape(-1); x = list(range(len(volumes_ok)))
    for k, i_id in enumerate(idxs):
        ax = axes[k]
        if modo == "score":
            ext = {}
            for v in volumes_ok:
                vals = [lat[i_id][p][v] for p in lat[i_id] if v in lat[i_id][p]]
                ext[v] = (min(vals), max(vals)) if vals else (0.0, 1.0)
            def yv(v, l, ext=ext):
                lo, hi = ext[v]; return 1.0 if hi == lo else (hi - l) / (hi - lo)
        else:
            def yv(v, l): return l
        for tec in [p for p in ORDEM_TECNICAS if p in lat[i_id]]:
            xs = [i for i, v in enumerate(volumes_ok) if v in lat[i_id][tec]]
            ys = [yv(v, lat[i_id][tec][v]) for v in volumes_ok if v in lat[i_id][tec]]
            mk, fill = ESTILO_PART.get(tec, ("o", True)); c = _cor_part(tec)
            ax.plot(xs, ys, "-", color=c, lw=2, marker=mk, markersize=8, label=_lbl(tec),
                    markerfacecolor=(c if fill else "white"), markeredgecolor=c, markeredgewidth=1.5)
        ax.set_title(_lbl(i_id), fontsize=12, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels([v.rsplit("_", 1)[-1] for v in volumes_ok], fontsize=10)
        ax.grid(alpha=0.25)
        if modo == "score":
            ax.set_ylim(-0.05, 1.05); ax.margins(x=0.08)
        else:
            ax.margins(x=0.08, y=0.12)
        if k % ncols == 0:
            ax.set_ylabel("Score de latencia (1 = mais rapida)" if modo == "score"
                          else "Latencia (ms) — menor e melhor")
    for j in range(n, len(axes)): axes[j].axis("off")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, ncol=8, loc="lower center", bbox_to_anchor=(0.5, -0.02), title="Particao")
    sub = ("score normalizado por volume · foco na ordem das particoes" if modo == "score"
           else "latencia absoluta em ms · escala comum aos indices")
    fig.suptitle(f"Latencia por volume, um painel por indice\n"
                 f"({'skippable' if regime=='skippable' else 'full-scan'} · {sub})",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    out_dir = out_dir or RESULTADOS_PATH; os.makedirs(out_dir, exist_ok=True)
    sufixo = "score" if modo == "score" else "ms"
    png = os.path.join(out_dir, f"comparacao_volumes_latencia_por_indice_{regime}_{sufixo}.png")
    fig.savefig(png, dpi=140, bbox_inches="tight"); plt.close()
    print(f"\n  Guardado: {png}"); return png


def comparar_latencia_por_particao(nomes, out_dir=None, regime="skippable", modo="ms"):
    """Um painel por particao; dentro, score de latencia dos indices por volume."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lat, volumes_ok, idxs = _recolher(nomes, regime)
    if len(volumes_ok) < 2 or not idxs:
        print(f"  [erro] ({regime}) precisas de >=2 volumes com indexacao."); return None
    parts = [p for p in ORDEM_TECNICAS if any(p in lat[i] for i in idxs)]
    lat_p = {}
    for i_id in idxs:
        for p in lat[i_id]:
            for v, ms in lat[i_id][p].items():
                lat_p.setdefault(p, {}).setdefault(i_id, {})[v] = ms
    n = len(parts); ncols = min(n, 3); nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2*ncols, 4.6*nrows), sharey=True, squeeze=False)
    axes = axes.reshape(-1); x = list(range(len(volumes_ok)))
    for k, p in enumerate(parts):
        ax = axes[k]
        if modo == "score":
            ext = {}
            for v in volumes_ok:
                vals = [lat_p[p][i][v] for i in lat_p[p] if v in lat_p[p][i]]
                ext[v] = (min(vals), max(vals)) if vals else (0.0, 1.0)
            def yv(v, l, ext=ext):
                lo, hi = ext[v]; return 1.0 if hi == lo else (hi - l) / (hi - lo)
        else:
            def yv(v, l): return l
        for i_id in [i for i in idxs if i in lat_p[p]]:
            xs = [j for j, v in enumerate(volumes_ok) if v in lat_p[p][i_id]]
            ys = [yv(v, lat_p[p][i_id][v]) for v in volumes_ok if v in lat_p[p][i_id]]
            c = _cor_idx(i_id)
            ax.plot(xs, ys, "-o", color=c, lw=2, markersize=8, label=_lbl(i_id),
                    markerfacecolor=c, markeredgecolor=c, markeredgewidth=1.5)
        ax.set_title(_lbl(p), fontsize=12, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels([v.rsplit("_", 1)[-1] for v in volumes_ok], fontsize=10)
        ax.grid(alpha=0.25)
        if modo == "score":
            ax.set_ylim(-0.05, 1.05); ax.margins(x=0.08)
        else:
            ax.margins(x=0.08, y=0.12)
        if k % ncols == 0:
            ax.set_ylabel("Score de latencia (1 = mais rapida)" if modo == "score"
                          else "Latencia (ms) — menor e melhor")
    for j in range(n, len(axes)): axes[j].axis("off")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, ncol=len(idxs), loc="lower center", bbox_to_anchor=(0.5, -0.02), title="Indexacao")
    sub = ("score normalizado por volume · foco na ordem dos indices" if modo == "score"
           else "latencia absoluta em ms · escala comum as particoes")
    fig.suptitle(f"Latencia por volume, um painel por particao\n"
                 f"({'skippable' if regime=='skippable' else 'full-scan'} · {sub})",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    out_dir = out_dir or RESULTADOS_PATH; os.makedirs(out_dir, exist_ok=True)
    sufixo = "score" if modo == "score" else "ms"
    png = os.path.join(out_dir, f"comparacao_volumes_latencia_por_particao_{regime}_{sufixo}.png")
    fig.savefig(png, dpi=140, bbox_inches="tight"); plt.close()
    print(f"\n  Guardado: {png}"); return png


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def _carregar_csv():
    fs = sorted(glob.glob(os.path.join(RESULTADOS_PATH, "bruto_completo_*.csv")))
    if not fs:
        fs = sorted(glob.glob(os.path.join(RESULTADOS_PATH, "bruto_*.csv")))
    if not fs:
        raise SystemExit("Sem CSV de resultados em " + RESULTADOS_PATH)
    return pd.read_csv(fs[-1])

def _fmt(chave):
    if isinstance(chave, tuple):
        return " + ".join(str(c).replace("_", "-") for c in chave)
    return str(chave).replace("_", "-")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Scoring Entropy-Weight + TOPSIS (ART)")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--comparar-volumes", default=None,
                    help="datasets-volume separados por virgula (ex.: normal_1x,normal_5x,normal_25x)")
    args = ap.parse_args()

    if args.comparar_volumes:
        nomes = [s.strip() for s in args.comparar_volumes.split(",") if s.strip()]
        # Gera as DUAS versoes de cada grafico cross-volume:
        #   _ms    -> latencia absoluta (magnitude real)
        #   _score -> score normalizado por volume (ordem relativa das tecnicas)
        for modo in ("ms", "score"):
            comparar_latencia_volumes(nomes, modo=modo)
            for regime in ("skippable", "full_scan"):
                comparar_latencia_por_indice(nomes, regime=regime, modo=modo)
                comparar_latencia_por_particao(nomes, regime=regime, modo=modo)
        raise SystemExit(0)

    df = pd.read_csv(args.csv) if args.csv else _carregar_csv()
    datasets = [args.dataset] if args.dataset else (
        sorted(df["dataset"].unique()) if "dataset" in df.columns else [None])

    for nome in datasets:
        sub = df[df["dataset"] == nome] if nome else df
        if sub.empty:
            continue

        res = score_dataset(sub)
        print("\n" + "=" * 68)
        print(f"  RANKING 1 · DESEMPENHO (latencia de query + pruning)"
              + (f"  ·  {nome}" if nome else ""))
        print("=" * 68)
        print("  Pesos por entropia:")
        for c, w in res.pesos.items():
            print(f"    {c:22s}  peso={w:.4f}  (E={res.entropia[c]:.4f})")
        print()
        cols = ["rank", "lat_query_ms", "pct_pruning", "D+", "D-", "score"]
        print(res.tabela[cols].round(4).to_string())
        venc = res.tabela.index[0]
        print(f"\n  >> Melhor (desempenho): {_fmt(venc)} "
              f"(score = {res.tabela.iloc[0]['score']:.4f})")

        print("\n" + "=" * 68)
        print(f"  RANKING 2 · CUSTO (build do indice + carga da tabela)"
              + (f"  ·  {nome}" if nome else ""))
        print("=" * 68)
        try:
            res_c, crit = score_custo_dataset(sub)
            print("  Pesos por entropia:")
            for c, w in res_c.pesos.items():
                print(f"    {c:24s}  peso={w:.4f}  (E={res_c.entropia[c]:.4f})")
            print()
            cols_c = ["rank"] + crit + ["D+", "D-", "score"]
            print(res_c.tabela[cols_c].round(4).to_string())
            venc_c = res_c.tabela.index[0]
            print(f"\n  >> Melhor (custo): {_fmt(venc_c)} "
                  f"(score = {res_c.tabela.iloc[0]['score']:.4f})")
        except Exception as e:
            print(f"  [indisponivel] {e}")
