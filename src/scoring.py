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

# Reutiliza o caminho de resultados do projeto, se disponivel.
try:
    from config import BASE_DIR
    RESULTADOS_PATH = os.path.join(BASE_DIR, "resultados", "completo")
except Exception:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    RESULTADOS_PATH = os.path.join(BASE_DIR, "resultados", "completo")


ORDEM_TECNICAS = ["P1_Range", "P2_Quantis", "P3_Gini", "P4_SOP", "P5_Zorder",
                  "P6_Hilbert", "P7_AQWA", "P8_QUILTS", "P9_CompSort"]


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

def matriz_desempenho(df):
    """
    Constroi a matriz de decisao (tecnica × {latencia_ms, skipping_pct}) a
    partir do DataFrame bruto de um dataset.

    O score de desempenho avalia a capacidade de responder a consultas que
    PODEM beneficiar do particionamento, pelo que ambos os criterios sao
    calculados apenas sobre as queries SKIPPABLE:
      - latencia_ms  : media de lat_media_ms sobre queries skippable.
      - skipping_pct : media de pct_skipping sobre queries skippable.
    As full-scan leem tudo independentemente do layout (skipping sempre 0 e
    latencia insensivel a tecnica no que toca a poda), por isso incluí-las
    enviesaria o score; sao analisadas a parte no grafico M1.
    """
    if "tipo_acesso" in df.columns:
        base = df[df["tipo_acesso"] == "skippable"]
    else:
        base = df
    lat = base.groupby("particao_id")["lat_media_ms"].mean()
    skip = base.groupby("particao_id")["pct_skipping"].mean()

    M = pd.DataFrame({"latencia_ms": lat, "skipping_pct": skip}).dropna()
    ordem = [p for p in ORDEM_TECNICAS if p in M.index]
    extra = [p for p in M.index if p not in ordem]
    return M.reindex(ordem + extra)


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
    Constroi a matriz de decisao (tecnica × criterios de custo) a partir do
    DataFrame bruto. Cada criterio e uma propriedade da TECNICA (1 valor por
    tecnica), nao da query, por isso usa-se o primeiro valor por grupo.

    Criterios (ambos CUSTO, menor e melhor):
      - tempo_build_s : tempo de construcao das particoes (s).
      - tamanho_mb    : espaco em disco ocupado (MB).

    O tempo_build_s so existe se o benchmark foi corrido com a versao que
    o regista. Se a coluna nao existir (ou for toda nula), a matriz usa
    apenas o espaco — e quem chama deve avisar o utilizador.
    """
    cols_por_tecnica = {}

    if "tamanho_mb" in df.columns:
        mb = df.groupby("particao_id")["tamanho_mb"].first()
        if mb.notna().any():
            cols_por_tecnica["tamanho_mb"] = mb

    if "tempo_build_s" in df.columns:
        tb = df.groupby("particao_id")["tempo_build_s"].first()
        if tb.notna().any():
            cols_por_tecnica["tempo_build_s"] = tb

    if not cols_por_tecnica:
        raise ValueError(
            "Sem criterios de custo no CSV (faltam 'tamanho_mb' e "
            "'tempo_build_s'). Corre o benchmark atualizado primeiro."
        )

    M = pd.DataFrame(cols_por_tecnica).dropna()
    # ordem preferida das colunas: tempo primeiro, espaco depois (se ambos)
    ordem_cols = [c for c in ("tempo_build_s", "tamanho_mb") if c in M.columns]
    M = M[ordem_cols]
    ordem = [p for p in ORDEM_TECNICAS if p in M.index]
    extra = [p for p in M.index if p not in ordem]
    return M.reindex(ordem + extra)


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
    return pd.read_csv(fs[-1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Scoring Entropy-Weight + TOPSIS")
    ap.add_argument("--dataset", default=None, help="filtrar um dataset")
    ap.add_argument("--csv", default=None, help="caminho explicito de um CSV bruto")
    args = ap.parse_args()

    df = pd.read_csv(args.csv) if args.csv else _carregar_csv()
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
        print(f"\n  >> Melhor (desempenho): {venc.replace('_','-')} "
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
            print(f"\n  >> Melhor (custo): {venc_c.replace('_','-')} "
                  f"(score = {res_c.tabela.iloc[0]['score']:.4f})")
        except Exception as e:
            print(f"  [indisponivel] {e}")
