"""
11_construir_matrices.py
Aplica a matriz completa P×I (8×4=32 combinacoes) a cada dataset.

Estrutura de saida:
  data/gold/
    normal/matrix/P1_Range_I1_ZoneMaps/  ...  P8_CompSort_I4_ColSketch/
    bt_g1/matrix/  (idem)
    bt_g2/matrix/  (idem)
    bt_g3/matrix/  (idem)
    bt_g4/matrix/  (idem)

Le a Silver unificada de cada dataset.

Nota: a tecnica QUILTS foi retirada do estudo (na implementacao adotada
selecionava as mesmas colunas e gerava as mesmas particoes que a AQWA).
A CompSort, antes P9, passou a ser a P8. Na proxima execucao, as pastas
'P8_QUILTS_*' sao removidas e as 'P9_CompSort_*' renomeadas para
'P8_CompSort_*' sem reconstruir os dados (ver _migrar_nomes_antigos).

Construcao parcial e mudanca de modo:
    python construir_matrices.py --dataset normal_25x --tecnicas P5,P6
        reconstroi so a Z-order e a Hilbert; as restantes ficam como estao.
        (a variavel de ambiente DL_TECNICAS=P5,P6 tem o mesmo efeito e e
        tambem lida pelo benchmark_completo.py)
    python construir_matrices.py --dataset normal_25x --tecnicas nenhuma
        nao constroi nada; so arruma a pasta matrix para o modo em curso
        (SEM_INDEXACAO), repondo as variantes desse modo que tinham sido
        guardadas. Mudar de modo ja nao apaga as variantes do outro modo.
"""
import os
import re
import sys
import glob
import json
import shutil
import time
import math
import base64
import hashlib
import logging
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import duckdb

from config import BASE_DIR, LOG_DIR, datasets_a_processar as cfg_datasets
from config import SEM_INDEXACAO
from queries import QUERIES_BASE
from tecnicas import TECNICAS_REMOVIDAS, TECNICAS_RENOMEADAS

# ── Caminhos ─────────────────────────────────────────────────
SILVER_PATH = os.path.join(BASE_DIR, "data", "silver")
GOLD_PATH   = os.path.join(BASE_DIR, "data", "gold")

DATASETS = ["normal", "bt_g1", "bt_g2", "bt_g3", "bt_g4"]

# ── Logging ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            os.path.join(LOG_DIR, "construir_matrices.log"), encoding="utf-8"
        ),
    ],
)
log = logging.getLogger("construir_matrices")

# ── Colunas ───────────────────────────────────────────────────
COLS_BAIXA_CARD = ["estado", "categoria", "regiao", "metodo_pagamento",
                   "_fonte", "canal"]
COLS_ALTA_CARD  = ["cliente_id", "produto_id"]
COLS_TEMPORAIS  = ["ano", "mes", "dia"]

# Workload derivado do catalogo real de queries (queries.py).
# A AQWA usa a frequencia de colunas de filtro deste workload para decidir
# as colunas de particao — reflecte as 62 queries do catalogo.
def workload_frequencias():
    """Conta a frequencia de cada coluna de filtro no catalogo de queries."""
    freq = Counter()
    for q in QUERIES_BASE:
        for col in q.get("filtro_cols", []):
            freq[col] += 1
    return freq

# ═══════════════════════════════════════════════════════════════
# LER DATASET
# ═══════════════════════════════════════════════════════════════

def ler_dataset(nome):
    """Lê a Silver unificada de um dataset via DuckDB."""
    pasta = os.path.join(SILVER_PATH, nome, "transacoes")
    pasta_norm = pasta.replace("\\", "/")
    ficheiros = glob.glob(os.path.join(pasta, "*.parquet"))
    if not ficheiros:
        log.error(f"Sem dados em {pasta}. Corre primeiro 10d_silver.py")
        sys.exit(1)
    con = duckdb.connect()
    df = con.execute(
        f"SELECT * FROM read_parquet('{pasta_norm}/*.parquet', union_by_name=true)"
    ).df()
    con.close()

    # Garantir tipos
    for col in ["ano", "mes", "dia"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    if "valor_total" in df.columns:
        df["valor_total"] = pd.to_numeric(df["valor_total"], errors="coerce")

    log.info(f"  [{nome}] {len(df):,} linhas | {len(df.columns)} colunas")
    return df

# ═══════════════════════════════════════════════════════════════
# ESCRITA PARQUET
# ═══════════════════════════════════════════════════════════════

def escrever_parquet(df, path, partition_cols=None, bloom_cols=None,
                     bloom_fpp=0.01, row_group_size=50_000, sort_cols=None):
    os.makedirs(path, exist_ok=True)
    for f in glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True):
        try:
            os.remove(f)
        except Exception:
            pass

    df_w = df.copy()
    if sort_cols:
        valid = [c for c in sort_cols if c in df_w.columns]
        if valid:
            df_w = df_w.sort_values(valid)

    table = pa.Table.from_pandas(df_w, preserve_index=False)

    def _write(tbl, fpath, rg_size):
        os.makedirs(os.path.dirname(fpath), exist_ok=True)
        pq.write_table(tbl, fpath,
                       compression="snappy",
                       write_statistics=True,
                       row_group_size=rg_size)

    if partition_cols:
        valid_parts = [c for c in partition_cols if c in df_w.columns]
        if valid_parts:
            for keys, grupo in df_w.groupby(valid_parts, observed=True):
                if not isinstance(keys, tuple):
                    keys = (keys,)
                sub = path
                for col, val in zip(valid_parts, keys):
                    sub = os.path.join(sub, f"{col}={val}")
                os.makedirs(sub, exist_ok=True)
                _write(pa.Table.from_pandas(
                    grupo.reset_index(drop=True), preserve_index=False),
                    os.path.join(sub, "data.parquet"), row_group_size)
            return

    _write(table, os.path.join(path, "data.parquet"), row_group_size)

def tamanho_mb(path):
    """
    Espaco TOTAL da variante em MB: ficheiros Parquet + sidecars de indice.

    Antes contava so os .parquet, o que fazia os indices parecerem gratuitos
    (todas as combinacoes da mesma particao tinham o mesmo tamanho). Os
    sidecars (_idx_*.json, union_vectors.json) sao parte do custo real do
    layout e tem de ser contabilizados.
    """
    return (tamanho_parquet_mb(path) + tamanho_indice_mb(path))


def tamanho_parquet_mb(path):
    """So os ficheiros de dados (.parquet)."""
    return sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, files in os.walk(path)
        for f in files if f.endswith(".parquet")
    ) / 1e6


def tamanho_indice_mb(path):
    """
    So as estruturas auxiliares do indice: os sidecars _idx_*.json e, no
    caso do SOP, os union_vectors.json. E o custo em espaco que o indice
    (ou a tecnica de particao) acrescenta aos dados.
    """
    total = 0
    for dp, _, files in os.walk(path):
        for f in files:
            if f.startswith("_idx_") and f.endswith(".json"):
                total += os.path.getsize(os.path.join(dp, f))
            elif f == "union_vectors.json":
                total += os.path.getsize(os.path.join(dp, f))
    return total / 1e6

def n_ficheiros(path):
    return len(glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True))

def guardar_meta(path, meta):
    with open(os.path.join(path, "_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)

# ═══════════════════════════════════════════════════════════════
# TÉCNICAS DE PARTICIONAMENTO
# ═══════════════════════════════════════════════════════════════

def gini(series, max_null_pct=0.5):
    """
    Gini Impurity robusto a colunas esparsas.
    Colunas com mais de max_null_pct de nulos sao penalizadas (devolve 1.0)
    porque particionar por uma coluna maioritariamente nula cria uma
    particao gigante de nulos e particoes minusculas com valores.
    """
    n_total = len(series)
    if n_total == 0:
        return 1.0
    pct_null = series.isna().mean()
    if pct_null > max_null_pct:
        return 1.0  # coluna esparsa — ma candidata a particao
    cnt = Counter(series.dropna().astype(str))
    total = sum(cnt.values())
    if total == 0:
        return 1.0
    return 1.0 - sum((c / total) ** 2 for c in cnt.values())

def p1_range(df):
    return df.copy(), ["ano", "mes"], None

def p2_quantis(df, n=12):
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df_s = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    n_total = len(df_s)
    chunk = max(1, n_total // n)
    limites = [df_s.iloc[min(i * chunk, n_total - 1)]["timestamp"] for i in range(1, n)]
    def atribuir(ts):
        if pd.isna(ts): return n
        for i, lim in enumerate(limites):
            if ts <= lim: return i
        return n - 1
    df["particao_quantil"] = df["timestamp"].apply(atribuir)
    df["ano"] = pd.to_datetime(df["timestamp"], errors="coerce").dt.year.astype("Int64")
    return df, ["ano", "particao_quantil"], None

def p3_gini(df):
    candidatas = [c for c in COLS_BAIXA_CARD + COLS_TEMPORAIS if c in df.columns]
    ginis = {c: gini(df[c]) for c in candidatas}
    ordenadas = sorted(ginis.items(), key=lambda x: x[1])
    col1, col2 = ordenadas[0][0], ordenadas[1][0]
    log.info(f"    P3 Gini: {col1}={ginis[col1]:.3f}, {col2}={ginis[col2]:.3f}")
    return df.copy(), [col1, col2], None

def p4_sop(df, n_blocos=20):
    df = df.copy()
    # Features derivadas dos predicados mais frequentes do workload
    # (queries.py). Inclui as fontes — 12+ queries filtram por _fonte,
    # e os predicados especificos de reviews e streaming.
    features = [
        # Predicados de transacoes (workload original)
        ("ano_2024",         lambda d: d.get("ano", pd.Series()) == 2024),
        ("ano_2023",         lambda d: d.get("ano", pd.Series()) == 2023),
        ("mes_nov_dez",      lambda d: d.get("mes", pd.Series()).isin([11, 12])),
        ("regiao_Lisboa",    lambda d: d.get("regiao", pd.Series()) == "Lisboa"),
        ("regiao_Porto",     lambda d: d.get("regiao", pd.Series()) == "Porto"),
        ("estado_Concluida", lambda d: d.get("estado", pd.Series()) == "Concluida"),
        ("cat_Electronica",  lambda d: d.get("categoria", pd.Series()) == "Electronica"),
        ("cat_Moda",         lambda d: d.get("categoria", pd.Series()) == "Moda"),
        ("valor_gt500",      lambda d: d.get("valor_total", pd.Series()) > 500),
        ("pag_MBWay",        lambda d: d.get("metodo_pagamento", pd.Series()) == "MBWay"),
        # Predicados de fonte (queries TXT/REV/STR filtram por _fonte)
        ("fonte_batch",      lambda d: d.get("_fonte", pd.Series()) == "batch"),
        ("fonte_streaming",  lambda d: d.get("_fonte", pd.Series()) == "streaming"),
        ("fonte_reviews",    lambda d: d.get("_fonte", pd.Series()) == "nao_estruturado"),
        # Predicados especificos de reviews
        ("rating_baixo",     lambda d: pd.to_numeric(d.get("rating", pd.Series()), errors="coerce") <= 2),
        # Predicados especificos de streaming
        ("canal_mobile",     lambda d: d.get("canal", pd.Series()).isin(["app_ios", "app_android"])),
        ("late_arrival",     lambda d: d.get("is_late_arrival", pd.Series()).astype(str) == "true"),
    ]
    for nome, fn in features:
        try:
            df[f"_f_{nome}"] = fn(df).fillna(False).astype(int)
        except Exception:
            df[f"_f_{nome}"] = 0

    # ── Feature selection (fiel ao artigo SOP) ──
    # Com 16 features, 2^16 vectors possiveis fragmentam o blocking:
    # quase nenhum vector atinge a frequencia minima e tudo colapsa no
    # bloco overflow (skipping → 0). Solucao do artigo: usar apenas as
    # features mais frequentes no WORKLOAD para formar o vector de
    # blocking. O union vector continua a registar TODAS as features.
    freq_workload = Counter()
    for q in QUERIES_BASE:
        for feat in q.get("sop_features", []):
            freq_workload[feat] += 1
    nomes_features = [n for n, _ in features]
    top_blocking = [f for f, _ in freq_workload.most_common()
                    if f in nomes_features][:8]
    if not top_blocking:
        top_blocking = nomes_features[:8]
    log.info(f"    P4 SOP blocking features: {top_blocking}")

    fcols_blocking = [f"_f_{n}" for n in top_blocking]
    df["_vector"] = df[fcols_blocking].astype(str).agg("".join, axis=1)
    freq = df["_vector"].value_counts()
    total = len(df)
    min_t = total // (n_blocos * 2)
    mapa, bloco, acc = {}, 0, 0
    for vec, cnt in freq.items():
        if cnt < min_t:
            mapa[vec] = n_blocos
        else:
            mapa[vec] = bloco
            acc += cnt
            if acc >= total // n_blocos:
                bloco = min(bloco + 1, n_blocos - 1)
                acc = 0
    df["_bloco_sop"] = df["_vector"].map(mapa).fillna(n_blocos).astype(int)

    # Union vectors com TODAS as features + n.o de linhas por bloco
    # (o 12 usa _n_linhas para ponderar o skipping por volume real)
    union_vecs = {}
    for bl, grp in df.groupby("_bloco_sop"):
        uv = {}
        for nome, _ in features:
            col = f"_f_{nome}"
            if col in grp.columns:
                uv[nome] = int(grp[col].max())
        uv["_n_linhas"] = int(len(grp))
        union_vecs[int(bl)] = uv
    df["ano"] = pd.to_numeric(
        pd.to_datetime(df["timestamp"], errors="coerce").dt.year,
        errors="coerce").astype("Int64")
    drop = [c for c in df.columns if c.startswith("_f_") or c == "_vector"]
    df = df.drop(columns=drop)
    return df, ["_bloco_sop", "ano"], union_vecs

# ───────────────────────────────────────────────────────────────
# Curvas de preenchimento do espaco (P5 Z-order e P6 Hilbert)
#
# As duas tecnicas partilham tudo exceto a curva, para que a comparacao
# isole o efeito da curva:
#   1. COLUNAS — as N_COLS_CURVA colunas mais frequentes nos filtros do
#      catalogo de queries, como na linha de base de Gao et al. (2024),
#      "equal-weight Z-order": igual numero de bits para as tres colunas
#      mais frequentes do workload.
#   2. CODIFICACAO — cada coluna e convertida num inteiro de N_BITS_CURVA
#      bits (texto: ordem alfabetica dos valores distintos; numeros: escala
#      min-max). O artigo nao especifica a codificacao.
#   3. CURVA — Z-order (bits intercalados em rotacao) ou Hilbert a N
#      dimensoes; os registos sao ordenados pelo valor da curva.
#   4. BLOCOS — dentro de cada ano, a ordem da curva e cortada em
#      N_BLOCOS_CURVA blocos CONTIGUOS com igual numero de registos, cada
#      um escrito num ficheiro. Aproxima os blocos de tamanho fixo do
#      artigo. O nivel 'ano' nas diretorias NAO vem do artigo: e mantido
#      por todas as tecnicas deste estudo particionarem por diretorias.
#
# A exclusao de dados destas tecnicas faz-se pelas estatisticas min/max do
# Parquet dentro dos ficheiros (zone maps), e nao pelas diretorias — o
# identificador do bloco nao e uma coluna que as queries filtrem.
# ───────────────────────────────────────────────────────────────

N_COLS_CURVA   = 3     # colunas da curva (Gao et al.: as tres mais frequentes)
N_BITS_CURVA   = 12    # bits por coluna
N_BLOCOS_CURVA = 8     # blocos contiguos por ano


def colunas_curva(df, n=N_COLS_CURVA):
    """
    As n colunas mais frequentes nos filtros do catalogo de queries, entre as
    de baixa/media cardinalidade e temporais presentes no DataFrame.
    Empates resolvem-se pela ordem em que as colunas aparecem pela primeira
    vez no catalogo (Counter.most_common e estavel), para o resultado ser
    deterministico.
    """
    elegiveis = set(COLS_BAIXA_CARD + COLS_TEMPORAIS)
    freq = workload_frequencias()
    cols = [c for c, _ in freq.most_common() if c in df.columns and c in elegiveis][:n]
    if len(cols) < n:   # catalogo sem filtros suficientes: completa com as restantes
        cols += [c for c in COLS_BAIXA_CARD + COLS_TEMPORAIS
                 if c in df.columns and c not in cols][:n - len(cols)]
    return cols


def codificar_coluna(serie, n_bits=N_BITS_CURVA):
    """
    Converte uma coluna num inteiro em [0, 2^n_bits - 1].

    Texto (qualquer dtype nao numerico — no pandas 3 o texto tem dtype 'str',
    nao 'object'): codigo pela ordem alfabetica dos valores distintos, com os
    nulos num codigo proprio no fim. Numeros: escala min-max, nulos no minimo.
    """
    topo = (1 << n_bits) - 1
    if not pd.api.types.is_numeric_dtype(serie):
        txt = serie.astype("string")
        valores = sorted(txt.dropna().unique())
        mapa = {v: i for i, v in enumerate(valores)}
        cod = txt.map(mapa).astype("float64").fillna(len(valores)).to_numpy(dtype=np.int64)
        k = int(cod.max()) if len(cod) else 0
        return (cod * topo // k).astype(np.int64) if k > 0 else np.zeros(len(serie), dtype=np.int64)
    vals = pd.to_numeric(serie, errors="coerce").astype("float64")
    mn, mx = vals.min(), vals.max()
    if not (mx > mn):
        return np.zeros(len(serie), dtype=np.int64)
    return ((vals.fillna(mn) - mn) / (mx - mn) * topo).to_numpy().astype(np.int64)


def zorder_index(coords, n_bits=N_BITS_CURVA):
    """
    Valor Z-order de um ponto: bits das coordenadas intercalados em rotacao
    (round-robin), com igual numero de bits por coluna.
    """
    z = 0
    for bit in range(n_bits - 1, -1, -1):
        for c in coords:
            z = (z << 1) | ((int(c) >> bit) & 1)
    return z


def hilbert_index(coords, n_bits=N_BITS_CURVA):
    """
    Posicao de um ponto na curva de Hilbert a N dimensoes (algoritmo de
    Skilling, "Programming the Hilbert curve", 2004). Ao contrario da
    Z-order, pontos consecutivos na curva sao sempre celulas adjacentes.
    """
    x = [int(c) for c in coords]
    n = len(x)
    m = 1 << (n_bits - 1)
    q = m
    while q > 1:                      # desfazer o excesso de trabalho
        p = q - 1
        for i in range(n):
            if x[i] & q:
                x[0] ^= p
            else:
                t = (x[0] ^ x[i]) & p
                x[0] ^= t
                x[i] ^= t
        q >>= 1
    for i in range(1, n):             # codigo de Gray
        x[i] ^= x[i - 1]
    t = 0
    q = m
    while q > 1:
        if x[n - 1] & q:
            t ^= q - 1
        q >>= 1
    for i in range(n):
        x[i] ^= t
    h = 0                             # intercalar a forma transposta
    for bit in range(n_bits - 1, -1, -1):
        for i in range(n):
            h = (h << 1) | ((x[i] >> bit) & 1)
    return h


def _valor_curva(df, cols, fn_indice, n_bits=N_BITS_CURVA):
    """
    Valor da curva para cada linha. A curva e calculada uma vez por
    combinacao DISTINTA de coordenadas e propagada as linhas, o que evita
    um ciclo Python por registo (as colunas tem poucos valores distintos).
    """
    coords = np.column_stack([codificar_coluna(df[c], n_bits) for c in cols])
    unicos, inverso = np.unique(coords, axis=0, return_inverse=True)
    valores = np.array([fn_indice(u, n_bits) for u in unicos], dtype=np.int64)
    return valores[np.asarray(inverso).reshape(-1)]


def _particionar_por_curva(df, fn_indice, col_bloco, rotulo):
    """
    Passos comuns a Z-order e Hilbert: escolher colunas, calcular a curva,
    ordenar e cortar em blocos contiguos de igual numero de registos por ano.
    """
    df = df.copy()
    cols = colunas_curva(df)
    log.info(f"    {rotulo}: {cols}")
    df["ano"] = pd.to_numeric(
        pd.to_datetime(df["timestamp"], errors="coerce").dt.year,
        errors="coerce").astype("Int64")
    df["_curva"] = _valor_curva(df, cols, fn_indice)
    df = df.sort_values(["ano", "_curva"], kind="stable")
    grupos = df.groupby("ano", dropna=False)
    posicao = grupos.cumcount().to_numpy(dtype=np.int64)
    tamanho = grupos["_curva"].transform("size").to_numpy(dtype=np.int64)
    df[col_bloco] = (posicao * N_BLOCOS_CURVA // np.maximum(tamanho, 1)).astype(int)
    df = df.drop(columns=["_curva"])
    return df, ["ano", col_bloco], None


def p5_zorder(df):
    """
    Z-order — linha de base "equal-weight" de Gao et al. (2024): igual numero
    de bits para as tres colunas mais frequentes do workload, intercalados em
    rotacao; ordem cortada em blocos contiguos. Nao implementa a alocacao
    aprendida de bits, que e a contribuicao do artigo.
    """
    return _particionar_por_curva(df, zorder_index, "_zbucket", "P5 Z-order")


def p6_hilbert(df):
    """
    Curva de Hilbert sobre as MESMAS colunas e com os MESMOS blocos que a
    Z-order: so muda a curva. Do HCIndex (Wang et al., 2023) reproduz apenas
    o principio de linearizacao por curva de Hilbert; o sistema-alvo (HBase)
    e os algoritmos de pre-particao e de particao em subespacos nao foram
    implementados.
    """
    return _particionar_por_curva(df, hilbert_index, "_hbucket", "P6 Hilbert")

def p7_aqwa(df):
    """
    AQWA — workload-aware: deriva as colunas de particao da frequencia
    de colunas de filtro no catalogo real de queries (queries.py).
    So considera colunas com cardinalidade adequada a particao
    (evita particionar por texto livre ou IDs de alta cardinalidade).
    """
    freq_cols = workload_frequencias()
    # Colunas elegiveis: baixa/media cardinalidade, nao texto livre
    elegiveis = set(COLS_BAIXA_CARD + COLS_TEMPORAIS)
    top = [c for c, _ in freq_cols.most_common()
           if c in df.columns and c in elegiveis][:2]
    if len(top) < 2:
        top = [c for c in COLS_BAIXA_CARD if c in df.columns][:2]
    log.info(f"    P7 AQWA: {top}")
    df = df.copy()
    for col in top:
        if df[col].dtype in ["int64", "Int64", "float64"] and col not in COLS_BAIXA_CARD:
            df[f"_aqwa_{col}"] = pd.qcut(
                pd.to_numeric(df[col], errors="coerce"), q=6,
                labels=False, duplicates="drop"
            ).fillna(0).astype(int)
            top[top.index(col)] = f"_aqwa_{col}"
    return df, top, None

def p8_compsort(df):
    df = df.copy()
    sort_order = [c for c, _ in sorted(
        {c: gini(df[c]) for c in COLS_BAIXA_CARD if c in df.columns}.items(),
        key=lambda x: x[1]
    )]
    if sort_order:
        df = df.sort_values(sort_order)
    log.info(f"    P8 CompSort: {sort_order}")
    return df, ["ano", "mes"], sort_order

PARTICOES = {
    "P1_Range":    (p1_range,    "Range manual (ano/mes)"),
    "P2_Quantis":  (p2_quantis,  "Quantis — Jigsaw"),
    "P3_Gini":     (p3_gini,     "Gini Impurity — data-driven"),
    "P4_SOP":      (p4_sop,      "SOP — workload-driven"),
    "P5_Zorder":   (p5_zorder,   "Z-order — 3 colunas do workload, blocos contiguos"),
    "P6_Hilbert":  (p6_hilbert,  "Hilbert 3D — mesmas colunas e blocos da Z-order"),
    "P7_AQWA":     (p7_aqwa,     "AQWA — adaptive workload-aware"),
    "P8_CompSort": (p8_compsort, "Compression sort — Partition Don't Sort!"),
}

# ═══════════════════════════════════════════════════════════════
# TÉCNICAS DE INDEXAÇÃO
#
# As quatro tecnicas cobrem mecanismos de pruning complementares:
#   I1 Zone Maps    — estatisticas de intervalo (min/max) por row group
#   I2 Bitmap       — colunas de baixa cardinalidade (bitmaps por valor)
#   I3 Bloom        — teste de pertenca em colunas de alta cardinalidade
#   I4 ColSketch    — predicados robustos independentes da distribuicao
#
# Cada tecnica grava um sidecar JSON por variante, com a estrutura do
# indice ao nivel de ROW GROUP. O benchmark consulta esses sidecars para
# estimar quanto skipping o indice acrescenta ao da particao (ver
# benchmark_completo.estimar_skipping_indice).
# ═══════════════════════════════════════════════════════════════

RG_SIZE_INDEX = 50_000     # row group de referencia para todos os indices


def _row_groups(df, rg_size=RG_SIZE_INDEX):
    """Divide o df em blocos do tamanho de um row group."""
    for i in range(0, len(df), rg_size):
        yield i // rg_size, df.iloc[i:i + rg_size]


# ── I1 · ZONE MAPS ───────────────────────────────────────────────
def i1_zonemaps(df, path, partition_cols, aux=None):
    """
    Zone maps: indexacao por estatisticas de intervalo.

    Fundamentacao: Melnik et al., "Dremel: A Decade of Interactive SQL
    Analysis at Web Scale", PVLDB 13(12), 2020 — o formato do Dremel e
    auto-descritivo, embebendo em cada ficheiro metadados derivados,
    incluindo os INTERVALOS DE VALORES das colunas, usados para descartar
    blocos que nao podem satisfazer um predicado.

    Implementacao: para cada row group, guarda-se o minimo, o maximo e a
    contagem de nulos de cada coluna. Um predicado sobre uma coluna permite
    descartar todos os row groups cujo intervalo [min, max] nao intersecta
    o intervalo procurado. E o mecanismo classico de zone map / min-max
    pruning.
    """
    escrever_parquet(df, path, partition_cols, row_group_size=RG_SIZE_INDEX)

    zonas = []
    for rg_id, chunk in _row_groups(df):
        stats = {}
        for col in df.columns:
            s = chunk[col].dropna()
            if s.empty:
                stats[col] = {"min": None, "max": None, "nulls": int(chunk[col].isna().sum())}
                continue
            if pd.api.types.is_numeric_dtype(s):
                stats[col] = {"min": float(s.min()), "max": float(s.max()),
                              "nulls": int(chunk[col].isna().sum())}
            else:
                stats[col] = {"min": str(s.min()), "max": str(s.max()),
                              "nulls": int(chunk[col].isna().sum())}
        zonas.append({"rg": rg_id, "rows": len(chunk), "cols": stats})

    with open(os.path.join(path, "_idx_zonemaps.json"), "w") as fh:
        json.dump({"tipo": "zonemaps", "rg_size": RG_SIZE_INDEX,
                   "n_row_groups": len(zonas), "zonas": zonas}, fh, default=str)


# ── I2 · BITMAP ─────────────────────────────────────────────────
def i2_bitmap(df, path, partition_cols, aux=None):
    """
    Bitmap index sobre colunas de BAIXA CARDINALIDADE.

    Fundamentacao: Chan & Ioannidis, "Bitmap Index Design and Evaluation",
    SIGMOD 1998; e a variante comprimida Roaring usada no Druid (Wang et
    al., "Optimizing Druid with Roaring Bitmaps"). A ideia central de um
    bitmap index e manter, para cada valor distinto de uma coluna, um vetor
    de bits que marca em que posicoes esse valor ocorre — permitindo
    resolver predicados de igualdade por operacoes bitwise, e sendo
    eficiente precisamente quando a cardinalidade e baixa (poucos vetores).

    Implementacao: para cada coluna de baixa cardinalidade, constroi-se um
    bitmap por valor distinto, ao nivel de ROW GROUP: o bit i indica se o
    valor ocorre no row group i. Os bitmaps sao guardados como listas de
    row groups (equivalente a um bitmap esparso, na linha da compressao
    Roaring, que armazena apenas os blocos com bits ativos, em vez do vetor
    denso). Um predicado de igualdade permite descartar todos os row groups
    cujo bit esta a 0.
    """
    cols = [c for c in COLS_BAIXA_CARD if c in df.columns]
    escrever_parquet(df, path, partition_cols, sort_cols=cols,
                     row_group_size=RG_SIZE_INDEX)

    # bitmaps[col][valor] = [row groups onde o valor ocorre]
    bitmaps = {c: {} for c in cols}
    n_rg = 0
    for rg_id, chunk in _row_groups(df):
        n_rg += 1
        for c in cols:
            for v in chunk[c].dropna().unique():
                bitmaps[c].setdefault(str(v), []).append(rg_id)

    # densidade: fracao de row groups em que cada valor ocorre (diagnostico)
    card = {c: len(bitmaps[c]) for c in cols}

    with open(os.path.join(path, "_idx_bitmap.json"), "w") as fh:
        json.dump({"tipo": "bitmap", "rg_size": RG_SIZE_INDEX,
                   "n_row_groups": n_rg, "cardinalidade": card,
                   "bitmaps": bitmaps}, fh, default=str)


# ── I3 · BLOOM FILTER ────────────────────────────────────────────
def _bloom_params(n, fpp):
    """
    Parametros otimos de um filtro de Bloom (Bloom, 1970):
        m = -n * ln(p) / (ln 2)^2      (bits)
        k = (m / n) * ln 2             (funcoes de hash)
    onde n = nº de elementos, p = taxa de falsos positivos desejada.
    """
    if n <= 0:
        return 8, 1
    m = int(math.ceil(-n * math.log(fpp) / (math.log(2) ** 2)))
    k = max(1, int(round((m / n) * math.log(2))))
    return max(m, 8), k


def _bloom_hashes(valor, m, k):
    """k posicoes de bit para um valor (double hashing sobre MD5)."""
    h = hashlib.md5(str(valor).encode()).digest()
    h1 = int.from_bytes(h[:8], "little")
    h2 = int.from_bytes(h[8:], "little") | 1   # impar, para boa dispersao
    return [(h1 + i * h2) % m for i in range(k)]


def _bloom_add(bits, m, k, valor):
    """Insere um valor: liga os k bits correspondentes (bits empacotados)."""
    for pos in _bloom_hashes(valor, m, k):
        bits[pos >> 3] |= (1 << (pos & 7))


def bloom_contem(bits, m, k, valor):
    """
    Testa a pertenca. Devolve False => o valor DE CERTEZA nao esta
    (sem falsos negativos, garantia do artigo de Bloom); True => pode
    estar (sujeito a falsos positivos, com a taxa p configurada).
    """
    for pos in _bloom_hashes(valor, m, k):
        if not (bits[pos >> 3] >> (pos & 7)) & 1:
            return False
    return True


def i3_bloom(df, path, partition_cols, aux=None):
    """
    Filtro de Bloom sobre colunas de ALTA CARDINALIDADE.

    Fundamentacao: Bloom, B. H., "Space/Time Trade-offs in Hash Coding with
    Allowable Errors", CACM 13(7), 1970. O filtro e uma estrutura
    probabilistica compacta que responde a testes de pertenca com falsos
    positivos mas SEM falsos negativos: se responder "nao esta", o valor
    de certeza nao esta, o que permite descartar blocos com seguranca.
    O artigo formaliza o trade-off entre o espaco (m bits), o tempo (k
    funcoes de hash) e a taxa de erro admissivel (p).

    Implementacao: constroi-se um filtro por (coluna de alta cardinalidade,
    row group), dimensionado pelas formulas otimas do artigo para
    p = 1%. O filtro e guardado como a lista de posicoes de bits ativas
    (representacao esparsa, para o sidecar ser legivel e compacto). Um
    predicado de igualdade sobre a coluna permite descartar todos os row
    groups cujo filtro responde negativamente.
    """
    cols = [c for c in COLS_ALTA_CARD if c in df.columns]
    escrever_parquet(df, path, partition_cols, row_group_size=RG_SIZE_INDEX)

    FPP = 0.01
    filtros = {c: [] for c in cols}
    params = {}
    n_rg = 0
    for rg_id, chunk in _row_groups(df):
        n_rg += 1
        for c in cols:
            vals = chunk[c].dropna().unique()
            m, k = _bloom_params(len(vals), FPP)
            params[c] = {"m": m, "k": k, "fpp": FPP}
            # vetor de bits compacto: 1 bit por posicao, empacotado em bytes
            bits = bytearray((m + 7) // 8)
            for v in vals:
                _bloom_add(bits, m, k, v)
            filtros[c].append({
                "rg": rg_id, "m": m, "k": k,
                "bits_b64": base64.b64encode(bytes(bits)).decode("ascii"),
            })

    with open(os.path.join(path, "_idx_bloom.json"), "w") as fh:
        json.dump({"tipo": "bloom", "rg_size": RG_SIZE_INDEX,
                   "n_row_groups": n_rg, "params": params,
                   "filtros": filtros}, fh, default=str)


# ── I4 · COLUMN SKETCH ──────────────────────────────────────────
def i4_colsketch(df, path, partition_cols, aux=None):
    """
    Column Sketch: acelerador de scan robusto a distribuicao.

    Fundamentacao: Hentschel, Kester & Idreos, "Column Sketches: A Scan
    Accelerator for Rapid and Robust Predicate Evaluation", SIGMOD 2018.
    Um Column Sketch aplica uma COMPRESSAO COM PERDA valor-a-valor, mapeando
    os valores da coluna base para codigos de largura fixa mais pequenos
    numa coluna auxiliar ("sketched column"). O mapa preserva a ordenacao,
    o que permite avaliar predicados (igualdade e intervalo) diretamente
    sobre os codigos: a maioria dos valores e decidida afirmativa ou
    negativamente sem tocar nos dados base, e so os casos ambiguos — os que
    caem no codigo de fronteira do predicado — exigem verificacao. O ganho
    e independente da seletividade, da distribuicao e do clustering dos
    dados, ao contrario de zone maps ou bitmaps.

    Implementacao: usa-se um codigo de b = 8 bits (256 codigos). O mapa de
    compressao e construido por QUANTIS da coluna (equi-depth), de modo a
    que cada codigo receba aproximadamente o mesmo numero de valores — e a
    forma de garantir que os codigos sao sempre informativos independente-
    mente da distribuicao, como o artigo requer. Por row group guarda-se o
    conjunto de codigos presentes; um predicado e traduzido para o intervalo
    de codigos correspondente e descartam-se os row groups sem intersecao.
    """
    B_BITS = 8
    N_CODES = 2 ** B_BITS

    escrever_parquet(df, path, partition_cols, row_group_size=RG_SIZE_INDEX)

    # colunas indexaveis: numericas + baixa/alta cardinalidade relevantes
    cols = [c for c in df.columns
            if c in COLS_BAIXA_CARD + COLS_ALTA_CARD
            or pd.api.types.is_numeric_dtype(df[c])]
    cols = [c for c in cols if c not in ("registo_id",)]

    mapas = {}    # col -> fronteiras do mapa de compressao
    for c in cols:
        s = df[c].dropna()
        if s.empty:
            continue
        if pd.api.types.is_numeric_dtype(s):
            # mapa por quantis: preserva a ordem e equilibra a ocupacao
            qs = np.linspace(0, 1, N_CODES + 1)[1:-1]
            fronteiras = np.unique(np.quantile(s.astype(float), qs)).tolist()
            mapas[c] = {"tipo": "numerico", "fronteiras": fronteiras}
        else:
            # categorico: codigo por ordem lexicografica (preserva ordem)
            vals = sorted(s.astype(str).unique())
            # se houver mais valores que codigos, agrupam-se em buckets iguais
            if len(vals) <= N_CODES:
                mapas[c] = {"tipo": "categorico",
                            "valores": {v: i for i, v in enumerate(vals)}}
            else:
                passo = math.ceil(len(vals) / N_CODES)
                mapas[c] = {"tipo": "categorico_bucket", "passo": passo,
                            "valores": {v: i // passo for i, v in enumerate(vals)}}

    def codificar(col, serie):
        m = mapas.get(col)
        if m is None:
            return None
        if m["tipo"] == "numerico":
            return np.searchsorted(m["fronteiras"],
                                   serie.dropna().astype(float).values, side="right")
        vmap = m["valores"]
        return np.array([vmap.get(str(v), -1) for v in serie.dropna()])

    # por row group: conjunto de codigos presentes em cada coluna
    sketches = []
    n_rg = 0
    for rg_id, chunk in _row_groups(df):
        n_rg += 1
        entry = {"rg": rg_id, "rows": len(chunk), "cols": {}}
        for c in mapas:
            codes = codificar(c, chunk[c])
            if codes is None or len(codes) == 0:
                continue
            entry["cols"][c] = {"min": int(np.min(codes)), "max": int(np.max(codes)),
                                "codigos": sorted(set(int(x) for x in np.unique(codes)))}
        sketches.append(entry)

    with open(os.path.join(path, "_idx_colsketch.json"), "w") as fh:
        json.dump({"tipo": "colsketch", "bits": B_BITS, "n_codigos": N_CODES,
                   "rg_size": RG_SIZE_INDEX, "n_row_groups": n_rg,
                   "mapas": mapas, "sketches": sketches}, fh, default=str)


def _sem_indice(df, path, partition_cols, aux=None):
    """
    Escrita Parquet simples, sem construir qualquer indice adicional.
    Usada apenas no modo SEM_INDEXACAO=True (fase focada so no
    particionamento), em que nao ha matriz P×I. Nao e uma tecnica de
    indexacao: nao produz sidecar nem estrutura auxiliar.
    """
    escrever_parquet(df, path, partition_cols, row_group_size=RG_SIZE_INDEX)


INDEXACOES = {
    "I1_ZoneMaps":  (i1_zonemaps,  "Zone maps — estatisticas de intervalo (Dremel)"),
    "I2_Bitmap":    (i2_bitmap,    "Bitmap — baixa cardinalidade (Chan & Ioannidis / Roaring)"),
    "I3_Bloom":     (i3_bloom,     "Bloom filter — alta cardinalidade (Bloom, 1970)"),
    "I4_ColSketch": (i4_colsketch, "Column Sketch — robusto a distribuicao (Hentschel et al.)"),
}

# ═══════════════════════════════════════════════════════════════
# METRICA: DATA SKEW RATIO
# ═══════════════════════════════════════════════════════════════

def calcular_skew_ratio(path):
    """
    Mede quao desigual e a distribuicao de dados pelas particoes (ficheiros).
    Devolve um dict com:
      - cv: coeficiente de variacao (std/media) dos tamanhos de ficheiro.
            0 = particoes perfeitamente iguais; >1 = muito desigual.
      - max_min_ratio: razao entre a maior e a menor particao.
      - n_particoes: numero de ficheiros parquet.
    A Data Skew Ratio do artigo corresponde ao CV (quanto menor, mais
    equilibradas as particoes).
    """
    import glob as _glob
    ficheiros = _glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True)
    tamanhos = [os.path.getsize(f) for f in ficheiros if os.path.getsize(f) > 0]
    if len(tamanhos) < 1:
        return {"cv": 0.0, "max_min_ratio": 1.0, "n_particoes": 0}
    arr = np.array(tamanhos, dtype=float)
    media = arr.mean()
    cv = float(arr.std() / media) if media > 0 else 0.0
    max_min = float(arr.max() / arr.min()) if arr.min() > 0 else float("inf")
    return {
        "cv": round(cv, 4),
        "max_min_ratio": round(max_min, 2),
        "n_particoes": len(tamanhos),
    }

# ═══════════════════════════════════════════════════════════════
# PREPARACAO DA PASTA 'matrix' (modos e nomes antigos)
#
# O benchmark e as validacoes percorrem TODAS as pastas de
# data/gold/<dataset>/matrix. Por isso essa pasta so pode conter as
# variantes do modo em curso:
#   - sem indexacao : uma pasta por particao      (ex.: P5_Zorder)
#   - com indexacao : uma pasta por combinacao    (ex.: P5_Zorder_I2_Bitmap)
#
# Antes, mudar de modo APAGAVA as variantes do outro modo, o que obrigava
# a reconstruir tudo (horas, no volume maior) so para voltar atras. Agora
# as variantes do outro modo sao MOVIDAS para uma pasta ao lado e repostas
# quando se volta a esse modo:
#   data/gold/<dataset>/_matrix_sem_indexacao/
#   data/gold/<dataset>/_matrix_com_indexacao/
# ═══════════════════════════════════════════════════════════════

_PASTA_GUARDADA = {True: "_matrix_sem_indexacao", False: "_matrix_com_indexacao"}
_RE_COMBINACAO = re.compile(r"_I\d+_")   # 'P5_Zorder_I2_Bitmap' tem indice; 'P5_Zorder' nao


def _variantes(pasta):
    """Subpastas de variantes (ignora ficheiros e nomes comecados por '_')."""
    if not os.path.isdir(pasta):
        return []
    return [d for d in os.scandir(pasta) if d.is_dir() and not d.name.startswith("_")]


def _e_sem_indexacao(nome_pasta):
    """True se a variante e do modo sem indexacao (nome sem '_I<n>_')."""
    return _RE_COMBINACAO.search(nome_pasta) is None


def _migrar_nomes_antigos(pasta):
    """
    Atualiza variantes gravadas antes de a QUILTS sair do estudo:
      - 'P8_QUILTS*'   -> removidas (a tecnica ja nao e avaliada);
      - 'P9_CompSort*' -> renomeadas para 'P8_CompSort*', com o _meta.json
        corrigido, SEM reconstruir os dados.
    """
    for d in _variantes(pasta):
        if any(d.name == t or d.name.startswith(t + "_") for t in TECNICAS_REMOVIDAS):
            log.warning(f"    a remover variante de tecnica retirada: {d.name}")
            shutil.rmtree(d.path, ignore_errors=True)
            continue
        for antigo, novo in TECNICAS_RENOMEADAS.items():
            if d.name == antigo or d.name.startswith(antigo + "_"):
                novo_nome = novo + d.name[len(antigo):]
                destino = os.path.join(pasta, novo_nome)
                if os.path.exists(destino):
                    shutil.rmtree(d.path, ignore_errors=True)   # ja existe a atual
                    break
                shutil.move(d.path, destino)
                meta_path = os.path.join(destino, "_meta.json")
                if os.path.isfile(meta_path):
                    with open(meta_path, encoding="utf-8") as fh:
                        meta = json.load(fh)
                    meta["particao_id"] = novo
                    meta["combinacao"] = novo_nome
                    guardar_meta(destino, meta)
                log.info(f"    variante renomeada: {d.name} -> {novo_nome}")
                break


def preparar_matrix(nome):
    """
    Deixa data/gold/<nome>/matrix apenas com as variantes do modo em curso
    (SEM_INDEXACAO), guardando as do outro modo e repondo as deste.
    Devolve o caminho da pasta matrix. Nao constroi nem apaga dados validos.
    """
    base = os.path.join(GOLD_PATH, nome)
    matrix_path = os.path.join(base, "matrix")
    os.makedirs(matrix_path, exist_ok=True)
    guardada_outro = os.path.join(base, _PASTA_GUARDADA[not SEM_INDEXACAO])
    guardada_este = os.path.join(base, _PASTA_GUARDADA[SEM_INDEXACAO])

    for pasta in (matrix_path, guardada_outro, guardada_este):
        _migrar_nomes_antigos(pasta)

    # 1) variantes do OUTRO modo saem da matrix (guardadas, nao apagadas)
    do_outro = [d for d in _variantes(matrix_path)
                if _e_sem_indexacao(d.name) != SEM_INDEXACAO]
    if do_outro:
        os.makedirs(guardada_outro, exist_ok=True)
        for d in do_outro:
            destino = os.path.join(guardada_outro, d.name)
            if os.path.exists(destino):
                shutil.rmtree(destino, ignore_errors=True)   # fica a mais recente
            shutil.move(d.path, destino)
        log.info(f"  {len(do_outro)} variante(s) do outro modo guardada(s) em "
                 f"{os.path.basename(guardada_outro)}/")

    # 2) variantes DESTE modo, guardadas numa mudanca anterior, sao repostas
    repostas = 0
    for d in _variantes(guardada_este):
        destino = os.path.join(matrix_path, d.name)
        if os.path.exists(destino):
            continue                                          # a da matrix e a atual
        shutil.move(d.path, destino)
        repostas += 1
    if repostas:
        log.info(f"  {repostas} variante(s) deste modo reposta(s) de "
                 f"{os.path.basename(guardada_este)}/")
    return matrix_path


def resolver_tecnicas(texto):
    """
    Converte o argumento --tecnicas numa lista de ids de PARTICOES.
    Aceita o id completo ('P5_Zorder') ou so o prefixo ('P5'). O valor
    'nenhuma' devolve lista vazia (so prepara a pasta matrix, sem construir).
    Devolve None quando nao ha filtro (constroi todas).
    """
    if texto is None:
        return None
    if texto.strip().lower() in ("nenhuma", "none", ""):
        return []
    escolhidas = []
    for t in (x.strip() for x in texto.split(",") if x.strip()):
        achadas = [p for p in PARTICOES
                   if p.lower() == t.lower() or p.lower().startswith(t.lower() + "_")]
        if len(achadas) != 1:
            raise SystemExit(f"Tecnica desconhecida ou ambigua: '{t}'. "
                             f"Validas: {', '.join(PARTICOES)}")
        if achadas[0] not in escolhidas:
            escolhidas.append(achadas[0])
    return escolhidas


# ═══════════════════════════════════════════════════════════════
# CONSTRUÇÃO DA MATRIZ PARA UM DATASET
# ═══════════════════════════════════════════════════════════════

def construir_matriz_dataset(nome, df, tecnicas=None):
    """
    Aplica as combinacoes de tecnicas ao dataset.
    - Modo normal: matriz P×I (8 particoes × 4 indices = 32 combinacoes).
    - SEM_INDEXACAO=True: apenas as 8 tecnicas de particionamento,
      com escrita Parquet simples (sem sidecars de indice).

    'tecnicas' (lista de ids de PARTICOES) restringe a construcao a essas
    tecnicas; as variantes das restantes ficam como estao. Serve para
    reconstruir so o que mudou (ex.: P5_Zorder e P6_Hilbert) sem repetir a
    construcao completa. None = todas.
    """
    matrix_path = preparar_matrix(nome)
    particoes_usar = {p: v for p, v in PARTICOES.items()
                      if tecnicas is None or p in tecnicas}

    # Em modo sem indexacao: escrita simples, sem construir indices
    if SEM_INDEXACAO:
        indexacoes_usar = {"SemIndex": (_sem_indice, "Sem indexacao (escrita Parquet simples)")}
    else:
        indexacoes_usar = INDEXACOES

    # ── Limpar combinacoes OBSOLETAS ────────────────────────────
    # O benchmark percorre TODAS as pastas da matrix. Se ficarem pastas de
    # execucoes anteriores (ex.: tecnicas entretanto removidas ou renumeradas,
    # como 'P8_QUILTS_*' e 'P9_CompSort_*'), elas seriam testadas na mesma,
    # poluindo os resultados com combinacoes que ja nao existem. Aqui
    # removem-se as que nao correspondem a nenhuma combinacao atual.
    esperadas = {
        (p_id if SEM_INDEXACAO else f"{p_id}_{i_id}")
        for p_id in PARTICOES
        for i_id in indexacoes_usar
    }
    obsoletas = []
    for d in os.scandir(matrix_path):
        if d.is_dir() and not d.name.startswith("_") and d.name not in esperadas:
            obsoletas.append(d.path)
    if obsoletas:
        log.warning(f"  A remover {len(obsoletas)} combinacao(oes) obsoleta(s) "
                    f"de execucoes anteriores:")
        for p in obsoletas:
            log.warning(f"    - {os.path.basename(p)}")
            shutil.rmtree(p, ignore_errors=True)

    total = len(particoes_usar) * len(indexacoes_usar)
    done = 0
    resultados = []

    for p_id, (p_fn, p_desc) in particoes_usar.items():
        for i_id, (i_fn, i_desc) in indexacoes_usar.items():
            done += 1
            # Em modo sem indexacao, o nome da combinacao e so a particao
            nome_combo = p_id if SEM_INDEXACAO else f"{p_id}_{i_id}"
            path = os.path.join(matrix_path, nome_combo)
            log.info(f"  ({done}/{total}) {nome_combo}")

            t0 = time.perf_counter()
            try:
                df_p, partition_cols, aux = p_fn(df)
                i_fn(df_p, path, partition_cols, aux)

                # Guardar union_vectors para SOP
                # (antes da medicao de espaco, para entrar na contagem)
                if aux and isinstance(aux, dict) and p_id == "P4_SOP":
                    with open(os.path.join(path, "union_vectors.json"), "w") as fh:
                        json.dump(aux, fh, indent=2)

                # t inclui a construcao da particao E do indice (t0 esta antes
                # de p_fn/i_fn), que e o custo de build correto da combinacao.
                t = time.perf_counter() - t0

                n_f      = n_ficheiros(path)
                mb_pq    = tamanho_parquet_mb(path)
                mb_idx   = tamanho_indice_mb(path)
                mb       = mb_pq + mb_idx
                skew     = calcular_skew_ratio(path)

                meta = {
                    "dataset":        nome,
                    "combinacao":     nome_combo,
                    "particao_id":    p_id,
                    "particao_desc":  p_desc,
                    "indexacao_id":   i_id,
                    "indexacao_desc": i_desc,
                    "partition_cols": partition_cols,
                    "n_ficheiros":    n_f,
                    "tamanho_mb":       round(mb, 2),      # total (dados + indice)
                    "tamanho_parquet_mb": round(mb_pq, 2), # so os dados
                    "tamanho_indice_mb":  round(mb_idx, 3),# so as estruturas do indice
                    "tempo_build_s":  round(t, 2),
                    "n_linhas":       len(df_p),
                    "skew_cv":        skew["cv"],
                    "skew_max_min":   skew["max_min_ratio"],
                }
                guardar_meta(path, meta)
                extra = f" (+{mb_idx:.2f} MB indice)" if mb_idx > 0.001 else ""
                log.info(f"     {n_f} ficheiros · {mb:.1f} MB{extra} · {t:.1f}s")
                resultados.append(meta)

            except Exception as e:
                log.error(f"     FALHOU: {e}")
                resultados.append({"dataset": nome, "combinacao": nome_combo, "erro": str(e)})

    # Sumário por dataset. Numa construcao parcial, as linhas das variantes
    # nao reconstruidas sao mantidas (lidas dos respetivos _meta.json), para
    # o sumario descrever sempre o conteudo completo da pasta matrix.
    reconstruidas = {r["combinacao"] for r in resultados}
    anteriores = []
    for d in _variantes(matrix_path):
        if d.name in reconstruidas or d.name not in esperadas:
            continue
        meta_path = os.path.join(d.path, "_meta.json")
        if os.path.isfile(meta_path):
            with open(meta_path, encoding="utf-8") as fh:
                anteriores.append(json.load(fh))
    df_res = pd.DataFrame(anteriores + resultados)
    if "combinacao" in df_res.columns:
        ordem = {c: i for i, c in enumerate(sorted(esperadas))}
        df_res = df_res.sort_values(
            "combinacao", key=lambda s: s.map(ordem).fillna(len(ordem))
        )
    df_res.to_csv(
        os.path.join(matrix_path, "_sumario_build.csv"),
        index=False, encoding="utf-8"
    )
    log.info(f"  [{nome}] {done} combinacoes construidas")

    # A pasta matrix tem de ficar com TODAS as variantes do modo em curso,
    # senao o benchmark mede um conjunto incompleto de tecnicas.
    presentes = {d.name for d in _variantes(matrix_path)}
    em_falta = sorted(esperadas - presentes)
    if em_falta:
        log.warning(f"  [{nome}] ATENCAO: faltam {len(em_falta)} variante(s) deste "
                    f"modo na pasta matrix: {', '.join(em_falta)}")
        log.warning("           Corre a construcao sem --tecnicas (ou com as tecnicas "
                    "em falta) antes do benchmark.")
    return resultados

# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None,
                        help="Nome do dataset a processar (all | normal | bt_g1 | ...)")
    parser.add_argument("--tecnicas", default=None,
                        help="Construir so estas tecnicas de particionamento, separadas "
                             "por virgula (ex.: P5_Zorder,P6_Hilbert ou P5,P6). As "
                             "restantes variantes ficam como estao. 'nenhuma' = so "
                             "prepara a pasta matrix para o modo em curso, sem construir.")
    args = parser.parse_args()
    # --tecnicas tem prioridade; sem ele, usa a variavel de ambiente
    # DL_TECNICAS (o menu passa o ambiente aos scripts que lanca).
    tecnicas = resolver_tecnicas(args.tecnicas or os.environ.get("DL_TECNICAS") or None)

    if args.dataset == "all":
        datasets_a_processar = list(DATASETS)
    elif args.dataset:
        datasets_a_processar = [args.dataset]
    else:
        datasets_a_processar = cfg_datasets()

    n_idx = 1 if SEM_INDEXACAO else len(INDEXACOES)
    n_part = len(PARTICOES) if tecnicas is None else len(tecnicas)
    print("=" * 60)
    print(f"  Construir matrizes P×I — {len(datasets_a_processar)} dataset(s)")
    if tecnicas is not None:
        print(f"  Construcao PARCIAL: {', '.join(tecnicas) if tecnicas else 'nenhuma tecnica'}")
    if SEM_INDEXACAO:
        print(f"  {n_part} particoes, sem indexacao")
    else:
        print(f"  {n_part} particoes × {n_idx} indexacoes = "
              f"{n_part * n_idx} combos cada")
    print("=" * 60)

    t_total = time.perf_counter()

    for nome in datasets_a_processar:
        log.info(f"\n{'='*50}")
        log.info(f"[{nome.upper()}]")
        log.info(f"{'='*50}")
        if tecnicas == []:
            # so arrumar a pasta matrix para o modo em curso (troca de modo
            # e nomes antigos); nao le a Silver nem constroi nada
            mp = preparar_matrix(nome)
            log.info(f"  [{nome}] pasta matrix preparada: "
                     f"{len(_variantes(mp))} variante(s) do modo em curso")
            continue
        df = ler_dataset(nome)
        construir_matriz_dataset(nome, df, tecnicas=tecnicas)

    t_total = time.perf_counter() - t_total
    print(f"\n  [DONE] {len(datasets_a_processar)} datasets processados em {t_total/60:.1f} min")
    print(f"  Proximo passo: python 12_benchmark_completo.py")
