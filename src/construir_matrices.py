"""
11_construir_matrices.py
Aplica a matriz completa P×I (9×5=45 combinacoes) a cada um dos 5 datasets.

Estrutura de saida:
  data/experiments/
    normal/matrix/P1_Range_I1_ZoneMaps/  ...  P9_CompSort_I4_ColSketch/
    bt_g1/matrix/  (idem)
    bt_g2/matrix/  (idem)
    bt_g3/matrix/  (idem)
    bt_g4/matrix/  (idem)

Reutiliza todas as tecnicas de 07_tecnicas_gold.py.
Lê os dados raw de cada dataset (sem passar pela Silver — dados ja limpos).
"""
import os
import sys
import glob
import json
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
# AQWA e QUILTS usam a frequencia de colunas de filtro deste workload
# para decidir as colunas de particao — agora reflecte as 62 queries.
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
# TÉCNICAS DE PARTICIONAMENTO (mesmas do 07)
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

def compute_zorder(df, cols, n_bits=12):
    normed = []
    for col in cols:
        if col not in df.columns:
            normed.append(np.zeros(len(df), dtype=np.int64))
            continue
        if df[col].dtype == object:
            cats = {v: i for i, v in enumerate(df[col].dropna().unique())}
            vals = df[col].map(cats).fillna(0).to_numpy(dtype=np.float64)
        else:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
        mn, mx = vals.min(), vals.max()
        scaled = ((vals - mn) / (mx - mn) * (2**n_bits - 1)).astype(np.int64) if mx > mn else np.zeros(len(df), dtype=np.int64)
        normed.append(scaled)
    result = np.zeros(len(df), dtype=np.int64)
    for bit in range(n_bits):
        for i, v in enumerate(normed):
            result |= ((v >> bit) & 1) << (bit * len(normed) + i)
    return result

def p5_zorder(df):
    df = df.copy()
    candidatas = [c for c in COLS_BAIXA_CARD + COLS_TEMPORAIS if c in df.columns]
    ginis_c = {c: gini(df[c]) for c in candidatas}
    top3 = [c for c, _ in sorted(ginis_c.items(), key=lambda x: x[1])[:3]]
    log.info(f"    P5 Z-order: {top3}")
    df["_zorder"] = compute_zorder(df, top3)
    df = df.sort_values("_zorder")
    df["ano"] = pd.to_numeric(
        pd.to_datetime(df["timestamp"], errors="coerce").dt.year,
        errors="coerce").astype("Int64")
    n_buckets = 8
    df["_zbucket"] = (df["_zorder"] % (2**20) // (2**20 // n_buckets)).astype(int)
    df = df.drop(columns=["_zorder"])
    return df, ["ano", "_zbucket"], None

def xy_to_hilbert(x, y, p=8):
    n = 1 << p
    d = 0
    s = n >> 1
    while s > 0:
        rx = 1 if (x & s) > 0 else 0
        ry = 1 if (y & s) > 0 else 0
        d += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                x = n - 1 - x
                y = n - 1 - y
            x, y = y, x
        s >>= 1
    return d

def p6_hilbert(df):
    df = df.copy()
    candidatas = [c for c in COLS_BAIXA_CARD + COLS_TEMPORAIS if c in df.columns]
    ginis_c = {c: gini(df[c]) for c in candidatas}
    col1, col2 = [c for c, _ in sorted(ginis_c.items(), key=lambda x: x[1])[:2]]
    log.info(f"    P6 Hilbert: {col1}, {col2}")
    P, N_H = 8, 1 << 8
    def normalizar(series):
        v = pd.to_numeric(series, errors="coerce").fillna(0)
        if series.dtype == object:
            cats = {val: i for i, val in enumerate(series.dropna().unique())}
            v = series.map(cats).fillna(0)
        mn, mx = v.min(), v.max()
        return ((v - mn) / (mx - mn) * (N_H - 1)).astype(int) if mx > mn else pd.Series(0, index=series.index)
    x_vals = normalizar(df[col1]).values
    y_vals = normalizar(df[col2]).values
    h_idx = np.array([xy_to_hilbert(int(x), int(y), P) for x, y in zip(x_vals, y_vals)])
    df["_hilbert"] = h_idx
    df = df.sort_values("_hilbert")
    max_h = h_idx.max() if h_idx.max() > 0 else 1
    df["_hbucket"] = (df["_hilbert"] / max_h * 7).astype(int)
    df["ano"] = pd.to_numeric(
        pd.to_datetime(df["timestamp"], errors="coerce").dt.year,
        errors="coerce").astype("Int64")
    df = df.drop(columns=["_hilbert"])
    return df, ["ano", "_hbucket"], None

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

def p8_quilts(df):
    """
    QUILTS — query-aware + skew-tolerant: deriva as colunas do workload
    real (queries.py) e aplica quantis onde ha skew/alta cardinalidade.
    """
    freq_cols = workload_frequencias()
    elegiveis = set(COLS_BAIXA_CARD + COLS_TEMPORAIS)
    top_query_cols = [c for c, _ in freq_cols.most_common()
                      if c in df.columns and c in elegiveis][:2]
    df = df.copy()
    part_cols = []
    for col in top_query_cols:
        if df[col].nunique() > 20:
            q_col = f"_quilts_q_{col}"
            df[q_col] = pd.qcut(
                pd.to_numeric(df[col], errors="coerce").fillna(0),
                q=8, labels=False, duplicates="drop"
            ).fillna(0).astype(int)
            part_cols.append(q_col)
        else:
            part_cols.append(col)
    df["_quilts_z"] = compute_zorder(df, top_query_cols[:2] if len(top_query_cols) >= 2
                                     else top_query_cols + top_query_cols)
    df = df.sort_values("_quilts_z").drop(columns=["_quilts_z"])
    log.info(f"    P8 QUILTS: {part_cols}")
    return df, part_cols, None

def p9_compsort(df):
    df = df.copy()
    sort_order = [c for c, _ in sorted(
        {c: gini(df[c]) for c in COLS_BAIXA_CARD if c in df.columns}.items(),
        key=lambda x: x[1]
    )]
    if sort_order:
        df = df.sort_values(sort_order)
    log.info(f"    P9 CompSort: {sort_order}")
    return df, ["ano", "mes"], sort_order

PARTICOES = {
    "P1_Range":    (p1_range,    "Range manual (ano/mes)"),
    "P2_Quantis":  (p2_quantis,  "Quantis — Jigsaw"),
    "P3_Gini":     (p3_gini,     "Gini Impurity — data-driven"),
    "P4_SOP":      (p4_sop,      "SOP — workload-driven"),
    "P5_Zorder":   (p5_zorder,   "Z-order — multi-dimensional"),
    "P6_Hilbert":  (p6_hilbert,  "Hilbert curve — HCIndex"),
    "P7_AQWA":     (p7_aqwa,     "AQWA — adaptive workload-aware"),
    "P8_QUILTS":   (p8_quilts,   "QUILTS — query-aware + skew-tolerant"),
    "P9_CompSort": (p9_compsort, "Compression sort — Partition Don't Sort!"),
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
# CONSTRUÇÃO DA MATRIZ PARA UM DATASET
# ═══════════════════════════════════════════════════════════════

def construir_matriz_dataset(nome, df):
    """
    Aplica as combinacoes de tecnicas ao dataset.
    - Modo normal: matriz P×I (9 particoes × 4 indices = 36 combinacoes).
    - SEM_INDEXACAO=True: apenas as 9 tecnicas de particionamento,
      com escrita Parquet simples (sem sidecars de indice).
    """
    matrix_path = os.path.join(GOLD_PATH, nome, "matrix")
    os.makedirs(matrix_path, exist_ok=True)

    # Em modo sem indexacao: escrita simples, sem construir indices
    if SEM_INDEXACAO:
        indexacoes_usar = {"SemIndex": (_sem_indice, "Sem indexacao (escrita Parquet simples)")}
    else:
        indexacoes_usar = INDEXACOES

    # ── Limpar combinacoes OBSOLETAS ────────────────────────────
    # O benchmark percorre TODAS as pastas da matrix. Se ficarem pastas de
    # execucoes anteriores (ex.: tecnicas de indexacao entretanto removidas),
    # elas seriam testadas na mesma, poluindo os resultados com combinacoes
    # que ja nao existem. Aqui removem-se as que nao correspondem a nenhuma
    # combinacao atual.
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
        import shutil
        log.warning(f"  A remover {len(obsoletas)} combinacao(oes) obsoleta(s) "
                    f"de execucoes anteriores:")
        for p in obsoletas:
            log.warning(f"    - {os.path.basename(p)}")
            shutil.rmtree(p, ignore_errors=True)

    total = len(PARTICOES) * len(indexacoes_usar)
    done = 0
    resultados = []

    for p_id, (p_fn, p_desc) in PARTICOES.items():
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

    # Sumário por dataset
    df_res = pd.DataFrame(resultados)
    df_res.to_csv(
        os.path.join(matrix_path, "_sumario_build.csv"),
        index=False, encoding="utf-8"
    )
    log.info(f"  [{nome}] {done} combinacoes concluidas")
    return resultados

# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None,
                        help="Nome do dataset a processar (all | normal | bt_g1 | ...)")
    args = parser.parse_args()

    if args.dataset == "all":
        datasets_a_processar = list(DATASETS)
    elif args.dataset:
        datasets_a_processar = [args.dataset]
    else:
        datasets_a_processar = cfg_datasets()

    print("=" * 60)
    print(f"  Construir matrizes P×I — {len(datasets_a_processar)} dataset(s)")
    print(f"  {len(PARTICOES)} particoes × {len(INDEXACOES)} indexacoes = 45 combos cada")
    print("=" * 60)

    t_total = time.perf_counter()

    for nome in datasets_a_processar:
        log.info(f"\n{'='*50}")
        log.info(f"[{nome.upper()}]")
        log.info(f"{'='*50}")
        df = ler_dataset(nome)
        construir_matriz_dataset(nome, df)

    t_total = time.perf_counter() - t_total
    print(f"\n  [DONE] {len(datasets_a_processar)} datasets processados em {t_total/60:.1f} min")
    print(f"  Proximo passo: python 12_benchmark_completo.py")
