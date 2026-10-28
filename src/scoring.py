"""
scoring.py
═══════════════════════════════════════════════════════════════════════════
Sistema de scoring multi-criterio para rankear as tecnicas de
particionamento, seguindo o metodo de:

    J. Huang, "Combining Entropy Weight and TOPSIS Method for Information
    System Selection", IEEE Int. Conf. on Cybernetics and Intelligent
    Systems, Qingdao, 2008, pp. 1281-1284.

O metodo tem duas fases:
  1. ENTROPY WEIGHT — deriva pesos OBJETIVOS para cada criterio a partir
     da dispersao dos dados (um criterio que separa muito as alternativas
     carrega mais informacao -> mais peso). Elimina a subjetividade de
     escolher pesos a mao.
  2. TOPSIS — ordena as alternativas pela proximidade a uma solucao ideal:
     melhor = perto da solucao ideal positiva (A+) e longe da negativa (A-).

Criterios usados (desempenho de query):
  - latencia_ms   : CUSTO    (menor e melhor)
  - skipping_pct  : BENEFICIO (maior e melhor)

NOTA METODOLOGICA (importante para a tese):
  O entropy weight pondera pela dispersao. Como o data skipping varia muito
  mais entre tecnicas do que a latencia, a entropia atribui-lhe quase todo
  o peso. O ranking resultante e, na pratica, dominado pelo skipping. Isto
  e fiel ao metodo de Huang, mas deve ser discutido: e uma propriedade do
  entropy weight, nao um artefacto. Os pesos calculados sao reportados de
  forma transparente em cada execucao.

NOTA SOBRE O CONJUNTO DE TECNICAS:
  O score TOPSIS e relativo ao conjunto de alternativas. Todos os CSV sao
  lidos atraves de tecnicas.normalizar_tecnicas(), que retira a QUILTS e
  renumera a CompSort (P9 -> P8), pelo que os resultados gravados antes
  dessa alteracao podem ser reutilizados sem repetir o benchmark.

Uso programatico:
    from scoring import entropy_topsis
    res = entropy_topsis(matriz_df, beneficio={"latencia_ms": False,
                                               "skipping_pct": True})
    # res.tabela  -> DataFrame com rank, score, D+, D-
    # res.pesos   -> dict criterio -> peso entropia
    # res.entropia-> dict criterio -> entropia

Uso CLI (le o CSV bruto mais recente e imprime o ranking):
    python scoring.py
    python scoring.py --dataset normal
═══════════════════════════════════════════════════════════════════════════
"""
import os
import glob
import argparse
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tecnicas import normalizar_tecnicas, ORDEM_TECNICAS

# Reutiliza o caminho de resultados do projeto, se disponivel.
try:
    from config import BASE_DIR
    RESULTADOS_PATH = os.path.join(BASE_DIR, "resultados", "completo")
except Exception:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    RESULTADOS_PATH = os.path.join(BASE_DIR, "resultados", "completo")


def ler_bruto(caminho):
    """
    Le um CSV de resultados e normaliza o conjunto de tecnicas (retira a
    QUILTS, renumera a CompSort). Ponto unico de leitura deste modulo.
    """
    return normalizar_tecnicas(pd.read_csv(caminho))


@dataclass
class ResultadoScoring:
    tabela: pd.DataFrame                 # rank, score_CC, D+, D-, + criterios
    pesos: dict = field(default_factory=dict)
    entropia: dict = field(default_factory=dict)
    matriz: pd.DataFrame = None          # matriz de decisao original
    beneficio: dict = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════════
# 1) ENTROPY WEIGHT
# ═══════════════════════════════════════════════════════════════════════════

def pesos_entropia(X):
    """
    Calcula os pesos por entropia de informacao.

    X : array (m alternativas × n criterios), valores >= 0.
    Devolve (pesos[n], entropia[n]).

    Passos (Huang 2008):
      p_ij = x_ij / Σ_i x_ij                      (normalizacao por coluna)
      E_j  = -k Σ_i p_ij ln(p_ij),  k = 1/ln(m)   (entropia do criterio j)
      d_j  = 1 - E_j                              (grau de diversificacao)
      w_j  = d_j / Σ_j d_j                         (peso normalizado)
    """
    X = np.asarray(X, dtype=float)
    m, n = X.shape
    if m < 2:
        raise ValueError("Sao precisas pelo menos 2 alternativas.")

    col_sum = X.sum(axis=0, keepdims=True)
    col_sum[col_sum == 0] = 1.0           # evita divisao por zero
    P = X / col_sum

    k = 1.0 / np.log(m)
    P_safe = np.where(P > 0, P, 1e-12)    # 0·ln(0) := 0
    E = -k * (P_safe * np.log(P_safe)).sum(axis=0)
    E = np.clip(E, 0.0, 1.0)

    d = 1.0 - E
    if d.sum() == 0:
        w = np.full(n, 1.0 / n)           # todos iguais -> pesos uniformes
    else:
        w = d / d.sum()
    return w, E


# ═══════════════════════════════════════════════════════════════════════════
# 2) TOPSIS
# ═══════════════════════════════════════════════════════════════════════════

def topsis(X, pesos, beneficio):
    """
    Aplica TOPSIS a matriz X (m×n) com pesos[n] e direcoes beneficio[n]
    (True = beneficio/maior-melhor, False = custo/menor-melhor).

    Devolve dict com: score (CC), Dmais, Dmenos, Vponderada, Aplus, Aminus.

    Passos:
      r_ij = x_ij / sqrt(Σ_i x_ij^2)        (normalizacao vetorial)
      v_ij = w_j · r_ij                      (ponderada)
      A+ : por criterio, max se beneficio senao min
      A- : por criterio, min se beneficio senao max
      D+_i = ||v_i - A+|| ;  D-_i = ||v_i - A-||
      CC_i = D-_i / (D+_i + D-_i)            (score; maior = melhor)
    """
    X = np.asarray(X, dtype=float)
    w = np.asarray(pesos, dtype=float)
    benef = np.asarray(beneficio, dtype=bool)

    norm = np.sqrt((X ** 2).sum(axis=0, keepdims=True))
    norm[norm == 0] = 1.0
    R = X / norm
    V = R * w

    Aplus = np.where(benef, V.max(axis=0), V.min(axis=0))
    Aminus = np.where(benef, V.min(axis=0), V.max(axis=0))

    Dplus = np.sqrt(((V - Aplus) ** 2).sum(axis=1))
    Dminus = np.sqrt(((V - Aminus) ** 2).sum(axis=1))
    denom = Dplus + Dminus
    denom[denom == 0] = 1e-12
    CC = Dminus / denom

    return {"score": CC, "Dmais": Dplus, "Dmenos": Dminus,
            "V": V, "Aplus": Aplus, "Aminus": Aminus}


# ═══════════════════════════════════════════════════════════════════════════
# PIPELINE COMPLETO
# ═══════════════════════════════════════════════════════════════════════════

def entropy_topsis(matriz, beneficio):
    """
    matriz    : DataFrame (index = alternativas, colunas = criterios).
    beneficio : dict {criterio: bool}  (True=maior melhor, False=menor melhor).

    Devolve um ResultadoScoring.
    """
    crit = list(matriz.columns)
    X = matriz.values.astype(float)

    w, E = pesos_entropia(X)
    benef_vec = [bool(beneficio[c]) for c in crit]
    top = topsis(X, w, benef_vec)

    tabela = matriz.copy()
    tabela["D+"] = top["Dmais"]
    tabela["D-"] = top["Dmenos"]
    tabela["score"] = top["score"]
    tabela = tabela.sort_values("score", ascending=False)
    tabela.insert(0, "rank", range(1, len(tabela) + 1))

    return ResultadoScoring(
        tabela=tabela,
        pesos={c: float(wi) for c, wi in zip(crit, w)},
        entropia={c: float(ei) for c, ei in zip(crit, E)},
        matriz=matriz,
        beneficio=dict(beneficio),
    )


# ═══════════════════════════════════════════════════════════════════════════
# CONSTRUIR A MATRIZ DE DECISAO A PARTIR DO CSV BRUTO
# ═══════════════════════════════════════════════════════════════════════════

ORDEM_IDX = ["SemIndex", "I1_ZoneMaps", "I2_Bitmap", "I3_Bloom", "I4_ColSketch"]

# ── Estilos partilhados pelos graficos de linhas cross-volume ────────────────
# Particao: cor + forma de marcador (cheio/oco) para desambiguar cores proximas.
CORES_PART = {"P1_Range":"#FF991C","P2_Quantis":"#cb7700","P3_Gini":"#985800",
              "P4_SOP":"#00c8d2","P5_Zorder":"#009ea6","P6_Hilbert":"#00767c",
              "P7_AQWA":"#bbbaff","P8_CompSort":"#625eff"}
ESTILO_PART = {"P1_Range":("o",True),"P2_Quantis":("s",False),"P3_Gini":("D",True),
               "P4_SOP":("^",False),"P5_Zorder":("v",True),"P6_Hilbert":("P",False),
               "P7_AQWA":("X",True),"P8_CompSort":("h",True)}
# Indice: mesma logica (cor + marcador) para os graficos por-particao.
# Nestes graficos os indices sao LINHAS: usam-se tons medios/saturados
# (um por familia da paleta) com peso visual semelhante, em vez da escala
# ordinal clara->escura usada nas barras/heatmaps do visualizacoes.py.
CORES_IDX = {"SemIndex":"#908a88","I1_ZoneMaps":"#FF991C","I2_Bitmap":"#009ea6",
             "I3_Bloom":"#625eff","I4_ColSketch":"#484543"}
ESTILO_IDX = {"SemIndex":("o",True),"I1_ZoneMaps":("o",True),"I2_Bitmap":("o",True),
              "I3_Bloom":("o",True),"I4_ColSketch":("o",True)}

def _cor_part(t):  return CORES_PART.get(t, "#908a88")
def _cor_idx(i):   return CORES_IDX.get(i, "#908a88")
def _lbl(t):       return str(t).replace("_", "-")


def indices_presentes(df):
    """Lista ordenada dos indices presentes."""
    if "indexacao_id" not in df.columns:
        return []
    vistos = set(df["indexacao_id"].dropna().unique())
    return ([i for i in ORDEM_IDX if i in vistos]
            + [i for i in sorted(vistos) if i not in ORDEM_IDX])


def tem_indexacao(df):
    """True se ha matriz P×I (mais do que um indice)."""
    return len(indices_presentes(df)) > 1


def _chaves_agrupamento(df):
    """
    Por que colunas agregar: so a particao (fases 1/2) ou a combinacao
    particao × indice (fase 3). No segundo caso, cada linha da matriz de
    decisao e uma COMBINACAO, e o TOPSIS ordena as 32 combinacoes.
    """
    return ["particao_id", "indexacao_id"] if tem_indexacao(df) else ["particao_id"]


def _ordenar_indice(M, df):
    """Ordena o indice da matriz pela ordem canonica (particao e depois indice)."""
    if isinstance(M.index, pd.MultiIndex):
        idxs = indices_presentes(df)
        chave = lambda t: (ORDEM_TECNICAS.index(t[0]) if t[0] in ORDEM_TECNICAS else 99,
                           idxs.index(t[1]) if t[1] in idxs else 99)
        return M.reindex(sorted(M.index, key=chave))
    ordem = [p for p in ORDEM_TECNICAS if p in M.index]
    extra = [p for p in M.index if p not in ordem]
    return M.reindex(ordem + extra)


def matriz_desempenho(df):
    """
    Matriz de decisao para o score de desempenho.

    Fases 1/2 (so particionamento): uma linha por tecnica de particao.
    Fase 3 (matriz P×I): uma linha por COMBINACAO particao × indice — o
    TOPSIS passa a ordenar as combinacoes, nao as particoes, de modo que
    o efeito do indice seja captado pelo score.

    Ambos os criterios sao calculados apenas sobre as queries SKIPPABLE:
      - latencia_ms  : media de lat_media_ms
      - skipping_pct : media de pct_skipping (total: particao × indice)
    As full-scan leem tudo independentemente do layout, pelo que incluí-las
    enviesaria o score.
    """
    df = normalizar_tecnicas(df)
    base = df[df["tipo_acesso"] == "skippable"] if "tipo_acesso" in df.columns else df
    chaves = _chaves_agrupamento(df)

    lat = base.groupby(chaves)["lat_media_ms"].mean()
    skip = base.groupby(chaves)["pct_skipping"].mean()

    M = pd.DataFrame({"latencia_ms": lat, "skipping_pct": skip}).dropna()
    return _ordenar_indice(M, df)


# Direcao dos criterios de desempenho de query
BENEFICIO_DESEMPENHO = {"latencia_ms": False, "skipping_pct": True}


def score_dataset(df):
    """Atalho: matriz de desempenho + entropy-topsis para um dataset."""
    M = matriz_desempenho(df)
    return entropy_topsis(M, BENEFICIO_DESEMPENHO)


# ═══════════════════════════════════════════════════════════════════════════
# SEGUNDO SCORING — CUSTO DE CONSTRUCAO (tempo de build + espaco em disco)
# Mesmo principio (Entropy-Weight + TOPSIS), eixo ortogonal ao desempenho:
# nao mede "quao boa e a responder queries" mas "quao cara e de construir
# e armazenar". Ambos os criterios sao de CUSTO (menor = melhor).
# ═══════════════════════════════════════════════════════════════════════════

def matriz_custo(df):
    """
    Matriz de decisao para o score de custo.

    Fases 1/2: uma linha por particao. Fase 3: uma linha por COMBINACAO
    particao × indice — o indice acrescenta custo (tempo de construcao do
    proprio indice e espaco do sidecar), pelo que o custo passa a ser
    propriedade da combinacao, nao so da particao.

    Criterios (ambos CUSTO, menor e melhor):
      - tempo_build_s : tempo de construcao (s).
      - tamanho_mb    : espaco em disco (MB).

    Cada criterio e propriedade da variante (1 valor por combinacao), nao da
    query, por isso usa-se o primeiro valor de cada grupo.
    """
    df = normalizar_tecnicas(df)
    chaves = _chaves_agrupamento(df)
    cols_por_tecnica = {}

    if "tamanho_mb" in df.columns:
        mb = df.groupby(chaves)["tamanho_mb"].first()
        if mb.notna().any():
            cols_por_tecnica["tamanho_mb"] = mb

    if "tempo_build_s" in df.columns:
        tb = df.groupby(chaves)["tempo_build_s"].first()
        if tb.notna().any():
            cols_por_tecnica["tempo_build_s"] = tb

    if not cols_por_tecnica:
        raise ValueError(
            "Sem criterios de custo no CSV (faltam 'tamanho_mb' e "
            "'tempo_build_s'). Corre o benchmark atualizado primeiro."
        )

    M = pd.DataFrame(cols_por_tecnica).dropna()
    ordem_cols = [c for c in ("tempo_build_s", "tamanho_mb") if c in M.columns]
    M = M[ordem_cols]
    return _ordenar_indice(M, df)


# Direcao dos criterios de custo (ambos: menor e melhor)
BENEFICIO_CUSTO = {"tempo_build_s": False, "tamanho_mb": False}


def score_custo_dataset(df):
    """
    Atalho: matriz de custo + entropy-topsis para um dataset.
    Devolve (ResultadoScoring, lista_de_criterios_usados).
    A lista permite a quem chama saber se o tempo de build entrou ou nao.
    """
    M = matriz_custo(df)
    benef = {c: BENEFICIO_CUSTO[c] for c in M.columns}
    return entropy_topsis(M, benef), list(M.columns)


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def _carregar_csv():
    fs = sorted(glob.glob(os.path.join(RESULTADOS_PATH, "bruto_completo_*.csv")))
    if not fs:
        fs = sorted(glob.glob(os.path.join(RESULTADOS_PATH, "bruto_*.csv")))
    if not fs:
        raise SystemExit("Sem CSV de resultados em " + RESULTADOS_PATH)
    return ler_bruto(fs[-1])


def _csv_mais_recente_de(nome):
    """CSV bruto mais recente para um dataset especifico (ex.: 'normal_5x')."""
    fs = sorted(glob.glob(os.path.join(RESULTADOS_PATH, f"bruto_{nome}_*.csv")))
    return fs[-1] if fs else None


def _ordenar_volumes(nomes):
    """Ordena nomes de volume pelo multiplicador (normal_1x < normal_5x < ...)."""
    def mult(n):
        try:
            return int(n.rsplit("_", 1)[1].rstrip("xX"))
        except Exception:
            return 0
    return sorted(nomes, key=mult)


def comparar_volumes(nomes, out_dir=None):
    """
    Calcula o score de desempenho para cada volume e desenha um BUMP CHART
    que mostra como o ranking das tecnicas evolui com o volume de dados.
    Cada linha e uma tecnica; o eixo x sao os volumes (ordenados); o eixo y
    e a posicao no ranking (1 = melhor, no topo). Tambem grava um CSV com
    o score e o rank de cada tecnica em cada volume.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nomes = _ordenar_volumes(nomes)
    # recolher rank+score por volume
    registos = {}   # tecnica -> {volume: (rank, score)}
    ordem_tecnicas = []
    volumes_ok = []
    for nome in nomes:
        caminho = _csv_mais_recente_de(nome)
        if not caminho:
            print(f"  [aviso] sem CSV para {nome} — ignorado")
            continue
        df = ler_bruto(caminho)
        try:
            res = score_dataset(df)
        except Exception as e:
            print(f"  [aviso] score falhou para {nome}: {e}")
            continue
        volumes_ok.append(nome)
        for rank, (tec, linha) in enumerate(res.tabela.iterrows(), 1):
            registos.setdefault(tec, {})[nome] = (rank, float(linha["score"]))
            if tec not in ordem_tecnicas:
                ordem_tecnicas.append(tec)

    if len(volumes_ok) < 2:
        print("  [erro] sao precisos pelo menos 2 volumes com resultados.")
        return None

    # CSV comparativo
    linhas_csv = []
    for tec in ordem_tecnicas:
        for nome in volumes_ok:
            if nome in registos[tec]:
                r, s = registos[tec][nome]
                linhas_csv.append({"tecnica": tec, "volume": nome,
                                   "rank": r, "score": round(s, 4)})
    df_cmp = pd.DataFrame(linhas_csv)
    out_dir = out_dir or RESULTADOS_PATH
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "comparacao_volumes.csv")
    df_cmp.to_csv(csv_path, index=False, encoding="utf-8")

    # ── Bump chart ──────────────────────────────────────────────────────
    def _p(t):   # particao, mesmo quando a chave e (particao, indice)
        return t[0] if isinstance(t, tuple) else t
    def cor(p): return CORES_PART.get(_p(p), "#908a88")

    def lbl(t):
        if isinstance(t, tuple):
            return " + ".join(str(c).replace("_", "-") for c in t)
        return str(t).replace("_", "-")

    x = list(range(len(volumes_ok)))
    fig, ax = plt.subplots(figsize=(2.6 * len(volumes_ok) + 4, 7))
    n_tec = len(ordem_tecnicas)
    for tec in ordem_tecnicas:
        ys = [registos[tec][v][0] for v in volumes_ok if v in registos[tec]]
        xs = [i for i, v in enumerate(volumes_ok) if v in registos[tec]]
        ax.plot(xs, ys, "-o", color=cor(tec), lw=2.2, markersize=8,
                markeredgecolor="white", markeredgewidth=1.2, zorder=3)
        # etiqueta da tecnica nas pontas
        ax.text(xs[0] - 0.06, ys[0], lbl(tec), ha="right", va="center",
                fontsize=8.5, fontweight="bold", color=cor(tec))
        ax.text(xs[-1] + 0.06, ys[-1], f"{lbl(tec)}", ha="left", va="center",
                fontsize=8.5, fontweight="bold", color=cor(tec))

    ax.set_yticks(range(1, n_tec + 1))
    ax.set_ylim(n_tec + 0.5, 0.5)   # invertido: 1 (melhor) no topo
    ax.set_ylabel("Posicao no ranking de desempenho  (1 = melhor)")
    ax.set_xticks(x)
    ax.set_xticklabels([v.rsplit("_", 1)[-1] for v in volumes_ok], fontsize=11)
    ax.set_xlim(-0.9, len(volumes_ok) - 0.1 + 0.9)
    ax.set_xlabel("Volume de dados")
    ax.set_title("Evolucao do ranking de desempenho com o volume de dados\n"
                 "(Entropy-Weight + TOPSIS, sobre queries skippable)",
                 fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    png_path = os.path.join(out_dir, "comparacao_volumes_ranking.png")
    fig.savefig(png_path, dpi=140, bbox_inches="tight")
    plt.close()

    print(f"\n  Comparacao de volumes guardada:")
    print(f"    {csv_path}")
    print(f"    {png_path}")
    print(f"\n  Ranking por volume:")
    piv = df_cmp.pivot(index="tecnica", columns="volume", values="rank")
    piv = piv.reindex([t for t in ordem_tecnicas])[volumes_ok]
    print(piv.to_string())
    return df_cmp


def comparar_latencia_volumes(nomes, out_dir=None):
    """
    Desenha a evolucao do SCORE DE LATENCIA com o volume de dados, em dois
    paineis (queries skippable e full-scan).

    O score de latencia e a latencia media de cada tecnica reescalada para
    [0, 1], em que 1 = mais rapida e 0 = mais lenta. A normalizacao e
    POR VOLUME (cada volume e reescalado contra o seu proprio min/max), pelo
    que o foco e a POSICAO RELATIVA das tecnicas dentro de cada volume, e nao
    a degradacao absoluta. Linhas estaveis entre volumes indicam que a ordem
    das tecnicas nao muda com a escala; cruzamentos indicam reordenacoes.

    Formula por regime r e volume v:
        score(t, v) = (Lmax_{r,v} - L(t, v)) / (Lmax_{r,v} - Lmin_{r,v})
    onde Lmin/Lmax sao calculados dentro do proprio volume v.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nomes = _ordenar_volumes(nomes)
    def cor(t): return _cor_part(t)
    def lbl(t): return _lbl(t)

    # lat[regime][particao][volume]  = latencia da MELHOR combinacao P+I
    # melhor_idx[regime][particao][volume] = qual o indice vencedor
    # Para cada particao e volume, escolhe-se o indice de latencia MINIMA,
    # de modo que cada curva represente a melhor combinacao possivel dessa
    # particao (e a etiqueta na ponta diga qual e essa combinacao).
    regimes = ["skippable", "full_scan"]
    lat = {r: {} for r in regimes}
    melhor_idx = {r: {} for r in regimes}
    tem_indice = False
    volumes_ok = []
    for nome in nomes:
        caminho = _csv_mais_recente_de(nome)
        if not caminho:
            print(f"  [aviso] sem CSV para {nome} — ignorado")
            continue
        df = ler_bruto(caminho)
        if "tipo_acesso" not in df.columns:
            print(f"  [aviso] {nome} sem coluna tipo_acesso — ignorado")
            continue
        tem_i = "indexacao_id" in df.columns
        tem_indice = tem_indice or tem_i
        volumes_ok.append(nome)
        for r in regimes:
            sub = df[df["tipo_acesso"] == r]
            if tem_i:
                med = sub.groupby(["particao_id", "indexacao_id"])["lat_media_ms"].mean()
                # por particao, o indice de latencia minima
                for tec in med.index.get_level_values(0).unique():
                    serie = med.xs(tec, level=0)
                    i_venc = serie.idxmin()
                    lat[r].setdefault(tec, {})[nome] = float(serie.min())
                    melhor_idx[r].setdefault(tec, {})[nome] = i_venc
            else:
                med = sub.groupby("particao_id")["lat_media_ms"].mean()
                for tec, v in med.items():
                    lat[r].setdefault(tec, {})[nome] = float(v)

    if len(volumes_ok) < 2:
        print("  [erro] sao precisos pelo menos 2 volumes com tipo_acesso.")
        return None

    # min/max POR VOLUME e por regime (normalizacao relativa dentro de cada volume)
    extremos = {r: {} for r in regimes}   # extremos[r][volume] = (lo, hi)
    for r in regimes:
        for v in volumes_ok:
            vals = [lat[r][tec][v] for tec in lat[r] if v in lat[r][tec]]
            extremos[r][v] = (min(vals), max(vals)) if vals else (0.0, 1.0)

    def score(r, v, l):
        lo, hi = extremos[r][v]
        return 1.0 if hi == lo else (hi - l) / (hi - lo)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    titulos = {"skippable": "Queries SKIPPABLE", "full_scan": "Queries FULL-SCAN"}
    x = list(range(len(volumes_ok)))
    tecnicas = [t for t in ORDEM_TECNICAS if t in lat["skippable"] or t in lat["full_scan"]]

    # abreviatura curta do indice para anotar em cada ponto (I1..I4 / Sem).
    def _abrev_idx(i_id):
        if i_id == "SemIndex":
            return "Sem"
        return i_id.split("_")[0]   # 'I2_Bitmap' -> 'I2'

    for ax, r in zip(axes, regimes):
        for tec in tecnicas:
            if tec not in lat[r]:
                continue
            vols_t = [v for v in volumes_ok if v in lat[r][tec]]
            ys = [score(r, v, lat[r][tec][v]) for v in vols_t]
            xs = [i for i, v in enumerate(volumes_ok) if v in lat[r][tec]]
            mk, fill = ESTILO_PART.get(tec, ("o", True))
            c = cor(tec)
            ax.plot(xs, ys, "-", color=c, lw=2, marker=mk,
                    markersize=9, label=lbl(tec),
                    markerfacecolor=(c if fill else "white"),
                    markeredgecolor=c, markeredgewidth=1.6)
            # anotar, em cada ponto, o indice vencedor da combinacao (se houver)
            if tem_indice and tec in melhor_idx[r]:
                for xi, v, yi in zip(xs, vols_t, ys):
                    i_venc = melhor_idx[r][tec].get(v)
                    if i_venc is not None:
                        ax.annotate(_abrev_idx(i_venc), (xi, yi),
                                    textcoords="offset points", xytext=(0, 6),
                                    ha="center", fontsize=6, color=c, fontweight="bold")
        ax.set_title(titulos[r], fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([v.rsplit("_", 1)[-1] for v in volumes_ok], fontsize=11)
        ax.set_xlabel("Volume de dados")
        ax.grid(alpha=0.25)
        ax.set_ylim(-0.05, 1.05)
        ax.margins(x=0.08)   # espaco para os marcadores nas pontas

    axes[0].set_ylabel("Score de latencia relativo  (1 = mais rapida do volume)")
    legenda_titulo = "Particao (etiqueta = indice vencedor)" if tem_indice else "Tecnica"
    axes[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5),
                   title=legenda_titulo)
    subt = ("cada curva = melhor combinacao P+I da particao · etiqueta em cada "
            "ponto = indice vencedor" if tem_indice
            else "normalizacao por volume — foco na ordem das tecnicas, nao na degradacao absoluta")
    fig.suptitle("Evolucao da posicao relativa de latencia com o volume de dados\n"
                 f"({subt})",
                 fontsize=13, fontweight="bold", y=1.04)
    fig.tight_layout()

    out_dir = out_dir or RESULTADOS_PATH
    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir, "comparacao_volumes_latencia.png")
    fig.savefig(png, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"\n  Score de latencia por volume guardado:\n    {png}")
    return png


def _fmt_vencedor(chave):
    """
    Formata a chave do vencedor. Nas fases 1/2 e uma string (a particao);
    na fase 3 e um tuplo (particao, indice) — daqui o formato 'P + I'.
    """
    if isinstance(chave, tuple):
        return " + ".join(str(c).replace("_", "-") for c in chave)
    return str(chave).replace("_", "-")

def _recolher_lat_por_pi(nomes, regime="skippable"):
    """
    Recolhe latencia media por (indice, particao, volume) para um dado
    regime de acesso ('skippable' ou 'full_scan'). Se um CSV nao tiver a
    coluna 'tipo_acesso', usa todas as linhas (comportamento das fases
    antigas). So considera CSVs com matriz P×I.
    Devolve (lat, volumes_ok, idxs) onde lat[i_id][particao][volume] = ms.
    """
    nomes = _ordenar_volumes(nomes)
    lat = {}                       # indice -> particao -> volume -> ms
    volumes_ok, idxs_vistos = [], set()
    for nome in nomes:
        caminho = _csv_mais_recente_de(nome)
        if not caminho:
            print(f"  [aviso] sem CSV para {nome} — ignorado"); continue
        df = ler_bruto(caminho)
        if "indexacao_id" not in df.columns:
            print(f"  [aviso] {nome} sem coluna indexacao_id — ignorado"); continue
        if "tipo_acesso" in df.columns:
            df = df[df["tipo_acesso"] == regime]
        if df.empty:
            print(f"  [aviso] {nome} sem linhas para regime '{regime}' — ignorado")
            continue
        volumes_ok.append(nome)
        med = df.groupby(["indexacao_id", "particao_id"])["lat_media_ms"].mean()
        for (i_id, part), v in med.items():
            idxs_vistos.add(i_id)
            lat.setdefault(i_id, {}).setdefault(part, {})[nome] = float(v)
    idxs = [i for i in ORDEM_IDX if i in idxs_vistos] + \
           [i for i in sorted(idxs_vistos) if i not in ORDEM_IDX]
    return lat, volumes_ok, idxs


_ROTULO_REGIME = {"skippable": "queries SKIPPABLE", "full_scan": "queries FULL-SCAN"}


def comparar_latencia_volumes_por_indice(nomes, out_dir=None, regime="skippable"):
    """
    Um PAINEL por tecnica de indexacao. Dentro de cada painel, uma curva por
    particao (P1..P8) mostrando o SCORE DE LATENCIA relativo ao volume
    (1 = mais rapida do painel/volume, 0 = mais lenta), com a MESMA
    normalizacao por volume de comparar_latencia_volumes, mas aplicada
    dentro de cada indice (cada painel reescala contra o seu proprio
    min/max por volume). O foco e a posicao relativa das particoes e como
    ela muda com a escala, isolada por tecnica de indexacao.

    'regime' escolhe o tipo de acesso ('skippable' ou 'full_scan'); o nome
    do ficheiro leva o sufixo do regime.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lat, volumes_ok, idxs = _recolher_lat_por_pi(nomes, regime=regime)
    if len(volumes_ok) < 2:
        print(f"  [erro] ({regime}) sao precisos pelo menos 2 volumes com indexacao.")
        return None
    if not idxs:
        print(f"  [erro] ({regime}) nenhum CSV tinha matriz P×I."); return None

    n = len(idxs)
    ncols = 2 if n == 4 else min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2*ncols, 4.6*nrows),
                             sharey=True, squeeze=False)
    axes = axes.reshape(-1)
    x = list(range(len(volumes_ok)))

    for k, i_id in enumerate(idxs):
        ax = axes[k]
        # normalizacao por volume, dentro deste indice
        extremos = {}
        for v in volumes_ok:
            vals = [lat[i_id][p][v] for p in lat[i_id] if v in lat[i_id][p]]
            extremos[v] = (min(vals), max(vals)) if vals else (0.0, 1.0)
        def score(v, l):
            lo, hi = extremos[v]
            return 1.0 if hi == lo else (hi - l) / (hi - lo)

        parts = [p for p in ORDEM_TECNICAS if p in lat[i_id]]
        for tec in parts:
            xs = [i for i, v in enumerate(volumes_ok) if v in lat[i_id][tec]]
            ys = [score(v, lat[i_id][tec][v]) for v in volumes_ok if v in lat[i_id][tec]]
            mk, fill = ESTILO_PART.get(tec, ("o", True))
            c = _cor_part(tec)
            ax.plot(xs, ys, "-", color=c, lw=2, marker=mk, markersize=8, label=_lbl(tec),
                    markerfacecolor=(c if fill else "white"),
                    markeredgecolor=c, markeredgewidth=1.5)
        ax.set_title(_lbl(i_id), fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([v.rsplit("_", 1)[-1] for v in volumes_ok], fontsize=10)
        ax.set_ylim(-0.05, 1.05); ax.grid(alpha=0.25); ax.margins(x=0.08)
        if k % ncols == 0:
            ax.set_ylabel("Score de latencia  (1 = mais rapida)")

    for j in range(n, len(axes)):
        axes[j].axis("off")
    # legenda unica
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, ncol=max(1, len(l)), loc="lower center",
               bbox_to_anchor=(0.5, -0.02), title="Particao")
    fig.suptitle("Score de latencia por volume, um painel por tecnica de indexacao\n"
                 f"({_ROTULO_REGIME.get(regime, regime)} · normalizacao por volume "
                 "dentro de cada indice — foco na ordem das particoes)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0.03, 1, 1])

    out_dir = out_dir or RESULTADOS_PATH
    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir,
                       f"comparacao_volumes_latencia_por_indice_{regime}.png")
    fig.savefig(png, dpi=140, bbox_inches="tight"); plt.close()
    print(f"\n  Score de latencia por indice ({regime}) guardado:\n    {png}")
    return png


def comparar_latencia_volumes_por_particao(nomes, out_dir=None, regime="skippable"):
    """
    O INVERSO do grafico por-indice: um PAINEL por tecnica de particionamento
    (P1..P8). Dentro de cada painel, uma curva por tecnica de indexacao
    (SemIndex, I1..I4) mostrando o SCORE DE LATENCIA relativo ao volume
    (1 = mais rapida do painel/volume). A normalizacao por volume e feita
    DENTRO de cada particao (cada painel reescala contra o seu proprio
    min/max por volume), pelo que o foco e qual o indice mais rapido para
    aquela particao e se essa ordem muda com a escala.

    'regime' escolhe o tipo de acesso; o ficheiro leva o sufixo do regime.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lat, volumes_ok, idxs = _recolher_lat_por_pi(nomes, regime=regime)
    if len(volumes_ok) < 2:
        print(f"  [erro] ({regime}) sao precisos pelo menos 2 volumes com indexacao.")
        return None
    if not idxs:
        print(f"  [erro] ({regime}) nenhum CSV tinha matriz P×I."); return None

    # reindexar: particao -> indice -> volume -> ms
    parts = [p for p in ORDEM_TECNICAS if any(p in lat[i] for i in idxs)]
    lat_p = {}
    for i_id in idxs:
        for p in lat[i_id]:
            for v, ms in lat[i_id][p].items():
                lat_p.setdefault(p, {}).setdefault(i_id, {})[v] = ms

    n = len(parts)
    ncols = 2 if n == 4 else min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2*ncols, 4.6*nrows),
                             sharey=True, squeeze=False)
    axes = axes.reshape(-1)
    x = list(range(len(volumes_ok)))

    for k, p in enumerate(parts):
        ax = axes[k]
        # normalizacao por volume, dentro desta particao
        extremos = {}
        for v in volumes_ok:
            vals = [lat_p[p][i][v] for i in lat_p[p] if v in lat_p[p][i]]
            extremos[v] = (min(vals), max(vals)) if vals else (0.0, 1.0)
        def score(v, l):
            lo, hi = extremos[v]
            return 1.0 if hi == lo else (hi - l) / (hi - lo)

        idxs_desta = [i for i in idxs if i in lat_p[p]]
        for i_id in idxs_desta:
            xs = [j for j, v in enumerate(volumes_ok) if v in lat_p[p][i_id]]
            ys = [score(v, lat_p[p][i_id][v]) for v in volumes_ok if v in lat_p[p][i_id]]
            mk, fill = ESTILO_IDX.get(i_id, ("o", True))
            c = _cor_idx(i_id)
            ax.plot(xs, ys, "-", color=c, lw=2, marker=mk, markersize=8, label=_lbl(i_id),
                    markerfacecolor=(c if fill else "white"),
                    markeredgecolor=c, markeredgewidth=1.5)
        ax.set_title(_lbl(p), fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([v.rsplit("_", 1)[-1] for v in volumes_ok], fontsize=10)
        ax.set_ylim(-0.05, 1.05); ax.grid(alpha=0.25); ax.margins(x=0.08)
        if k % ncols == 0:
            ax.set_ylabel("Score de latencia  (1 = mais rapida)")

    for j in range(n, len(axes)):
        axes[j].axis("off")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, ncol=len(idxs), loc="lower center",
               bbox_to_anchor=(0.5, -0.02), title="Indexacao")
    fig.suptitle("Score de latencia por volume, um painel por tecnica de particionamento\n"
                 f"({_ROTULO_REGIME.get(regime, regime)} · normalizacao por volume "
                 "dentro de cada particao — foco na ordem dos indices)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0.03, 1, 1])

    out_dir = out_dir or RESULTADOS_PATH
    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir,
                       f"comparacao_volumes_latencia_por_particao_{regime}.png")
    fig.savefig(png, dpi=140, bbox_inches="tight"); plt.close()
    print(f"\n  Score de latencia por particao ({regime}) guardado:\n    {png}")
    return png


def comparar_melhor_indice_por_particao(nomes, out_dir=None):
    """
    Para cada particao P1..P8, escolhe em cada volume o indice de LATENCIA
    MINIMA (a melhor combinacao P+I desse volume) e desenha a latencia
    absoluta desse vencedor ao longo dos volumes. Anota, em cada ponto, qual
    o indice vencedor — mostrando se a melhor escolha de indice muda com a
    escala. Eixo y em ms (menor = melhor); latencia absoluta, nao score,
    porque aqui interessa a magnitude da melhor combinacao possivel.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lat, volumes_ok, idxs = _recolher_lat_por_pi(nomes)
    if len(volumes_ok) < 2:
        print("  [erro] sao precisos pelo menos 2 volumes com indexacao."); return None
    if not idxs:
        print("  [erro] nenhum CSV tinha matriz P×I."); return None

    def cor(t): return CORES_PART.get(t, "#908a88")
    def lbl(t): return t.replace("_", "-")
    def lbl_i(i): return i.replace("_", "-")

    # reorganizar: por particao, por volume -> (melhor_indice, latencia)
    parts = [p for p in ORDEM_TECNICAS
             if any(p in lat[i] for i in idxs)]
    melhor = {}  # particao -> volume -> (i_id, ms)
    for p in parts:
        for v in volumes_ok:
            candidatos = [(i, lat[i][p][v]) for i in idxs
                          if p in lat[i] and v in lat[i][p]]
            if candidatos:
                melhor.setdefault(p, {})[v] = min(candidatos, key=lambda t: t[1])

    x = list(range(len(volumes_ok)))
    fig, ax = plt.subplots(figsize=(2.6 * len(volumes_ok) + 5, 7))
    for p in parts:
        if p not in melhor:
            continue
        xs = [i for i, v in enumerate(volumes_ok) if v in melhor[p]]
        ys = [melhor[p][v][1] for v in volumes_ok if v in melhor[p]]
        ax.plot(xs, ys, "-o", color=cor(p), lw=2.2, markersize=8,
                markeredgecolor="white", markeredgewidth=1.2, label=lbl(p))
        # anotar o indice vencedor em cada ponto
        for xi, v in zip(xs, [v for v in volumes_ok if v in melhor[p]]):
            i_id, ms = melhor[p][v]
            ax.annotate(lbl_i(i_id), (xi, ms), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=6.5,
                        color=cor(p), fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([v.rsplit("_", 1)[-1] for v in volumes_ok], fontsize=11)
    ax.set_xlabel("Volume de dados")
    ax.set_ylabel("Latencia da melhor combinacao P+I (ms) — menor e melhor")
    ax.grid(alpha=0.25); ax.margins(x=0.10)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5),
              title="Particao")
    ax.set_title("Melhor combinacao por particao ao longo do volume\n"
                 "(indice de latencia minima em cada volume; etiqueta = indice vencedor)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()

    out_dir = out_dir or RESULTADOS_PATH
    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir, "comparacao_volumes_melhor_indice_por_particao.png")
    fig.savefig(png, dpi=140, bbox_inches="tight"); plt.close()
    print(f"\n  Melhor combinacao por particao guardada:\n    {png}")
    return png




if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Scoring Entropy-Weight + TOPSIS")
    ap.add_argument("--dataset", default=None, help="filtrar um dataset")
    ap.add_argument("--csv", default=None, help="caminho explicito de um CSV bruto")
    ap.add_argument("--comparar-volumes", default=None,
                    help="lista de datasets-volume separados por virgula "
                         "(ex.: normal_1x,normal_5x,normal_25x)")
    args = ap.parse_args()

    # Modo comparacao de volumes
    if args.comparar_volumes:
        nomes = [s.strip() for s in args.comparar_volumes.split(",") if s.strip()]
        comparar_volumes(nomes)
        comparar_latencia_volumes(nomes)
        # score de latencia por indice e por particao, em ambos os regimes
        for regime in ("skippable", "full_scan"):
            comparar_latencia_volumes_por_indice(nomes, regime=regime)
            comparar_latencia_volumes_por_particao(nomes, regime=regime)
        comparar_melhor_indice_por_particao(nomes)
        raise SystemExit(0)

    df = ler_bruto(args.csv) if args.csv else _carregar_csv()
    datasets = [args.dataset] if args.dataset else (
        sorted(df["dataset"].unique()) if "dataset" in df.columns else [None])

    for nome in datasets:
        sub = df[df["dataset"] == nome] if nome else df
        if sub.empty:
            continue

        # ── Scoring 1: desempenho de query ──────────────────────────────
        res = score_dataset(sub)
        print("\n" + "=" * 64)
        print(f"  RANKING 1 · DESEMPENHO (latencia + skipping)"
              + (f"  ·  {nome}" if nome else ""))
        print("=" * 64)
        print("  Pesos por entropia (objetivos):")
        for c, w in res.pesos.items():
            print(f"    {c:14s}  peso={w:.4f}   (entropia E={res.entropia[c]:.4f})")
        print()
        cols = ["rank", "latencia_ms", "skipping_pct", "D+", "D-", "score"]
        print(res.tabela[cols].round(4).to_string())
        venc = res.tabela.index[0]
        print(f"\n  >> Melhor (desempenho): {_fmt_vencedor(venc)} "
              f"(score = {res.tabela.iloc[0]['score']:.4f})")

        # ── Scoring 2: custo de construcao ──────────────────────────────
        print("\n" + "=" * 64)
        print(f"  RANKING 2 · CUSTO (tempo de build + espaco)"
              + (f"  ·  {nome}" if nome else ""))
        print("=" * 64)
        try:
            res_c, crit_usados = score_custo_dataset(sub)
            if "tempo_build_s" not in crit_usados:
                print("  [aviso] sem 'tempo_build_s' no CSV — scoring de custo")
                print("          feito SO com o espaco em disco. Corre o benchmark")
                print("          atualizado para incluir o tempo de construcao.\n")
            print("  Pesos por entropia (objetivos):")
            for c, w in res_c.pesos.items():
                print(f"    {c:14s}  peso={w:.4f}   (entropia E={res_c.entropia[c]:.4f})")
            print()
            cols_c = ["rank"] + crit_usados + ["D+", "D-", "score"]
            print(res_c.tabela[cols_c].round(4).to_string())
            venc_c = res_c.tabela.index[0]
            print(f"\n  >> Melhor (custo): {_fmt_vencedor(venc_c)} "
                  f"(score = {res_c.tabela.iloc[0]['score']:.4f})")
        except Exception as e:
            print(f"  [indisponivel] {e}")
