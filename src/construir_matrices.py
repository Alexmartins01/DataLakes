"""
11_construir_matrices.py
Aplica a matriz completa P×I (9×5=45 combinacoes) a cada um dos 5 datasets.

Estrutura de saida:
  data/experiments/
    normal/matrix/P1_Range_I1_ZoneMaps/  ...  P9_CompSort_I5_ExtSkip/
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
    return sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, files in os.walk(path)
        for f in files if f.endswith(".parquet")
    ) / 1e6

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

def p2_equidepth(df, n=12):
    """
    Equi-depth partitioning (particionamento por quantis) ao longo do eixo
    temporal.

    Fundamentacao:
      Piatetsky-Shapiro, G. & Connell, C. "Accurate Estimation of the
      Number of Tuples Satisfying a Condition", SIGMOD 1984, pp. 256-276
      — artigo seminal do histograma equi-depth.
      Muralikrishna, M. & DeWitt, D. "Equi-depth histograms for estimating
      selectivity factors for multi-dimensional queries", SIGMOD 1988 —
      extensao multidimensional.

    Ideia (fiel ao artigo): dividir o dominio de um atributo em subintervalos
    consecutivos tais que cada subintervalo contenha aproximadamente o mesmo
    NUMERO de tuplos (igual profundidade), em contraste com o equi-width
    (intervalos de igual largura). E uma base classica de particionamento
    paralelo de bases de dados.

    Implementacao: usa pd.qcut sobre o timestamp convertido a inteiro (ns
    desde a epoch). qcut calcula fronteiras de quantil reais e e robusto a
    empates via duplicates="drop". Tuplos sem timestamp valido vao para uma
    particao propria (n_eq, "sem data"), em vez de poluir um bucket valido.
    """
    df = df.copy()
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    df["ano"] = ts.dt.year.astype("Int64")

    valido = ts.notna()
    # valor numerico monotono no tempo (ns desde a epoch) para o qcut.
    # .astype("int64") sobre datetime64 da os nanossegundos; mascaramos
    # os NaT para NaN para o qcut os ignorar.
    ts_int = pd.Series(np.nan, index=df.index, dtype="float64")
    ts_int.loc[valido] = ts[valido].astype("int64").astype("float64")

    # Equi-depth: n bins de igual frequencia. duplicates="drop" lida com
    # timestamps repetidos (datas discretas) sem rebentar; pode devolver
    # menos de n bins se houver muitos empates — comportamento correto do
    # equi-depth quando o dominio tem massa concentrada.
    try:
        cats = pd.qcut(ts_int[valido], q=n, labels=False, duplicates="drop")
    except Exception:
        # fallback defensivo: se qcut falhar (ex. < n valores distintos),
        # cai para rank-based em n grupos.
        r = ts_int[valido].rank(method="first")
        cats = (r / (len(r) + 1) * n).astype(int).clip(0, n - 1)

    n_bins = int(pd.Series(cats).max()) + 1 if len(cats) else 0
    particao = pd.Series(n_bins, index=df.index, dtype=int)  # nulos -> bucket extra
    particao.loc[valido] = pd.Series(cats, index=df.index[valido]).astype(int)
    df["particao_equidepth"] = particao.values

    log.info(f"    P2 equi-depth: {n_bins} bins de igual frequencia "
             f"(+{int((~valido).sum())} sem data)" if (~valido).any()
             else f"    P2 equi-depth: {n_bins} bins de igual frequencia")
    return df, ["ano", "particao_equidepth"], None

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
    "P2_Quantis":  (p2_equidepth, "Equi-depth (quantis) — Piatetsky-Shapiro & Connell"),
    "P3_Gini":     (p3_gini,     "Gini Impurity — data-driven"),
    "P4_SOP":      (p4_sop,      "SOP — workload-driven"),
    "P5_Zorder":   (p5_zorder,   "Z-order — multi-dimensional"),
    "P6_Hilbert":  (p6_hilbert,  "Hilbert curve — HCIndex"),
    "P7_AQWA":     (p7_aqwa,     "AQWA — adaptive workload-aware"),
    "P8_QUILTS":   (p8_quilts,   "QUILTS — query-aware + skew-tolerant"),
    "P9_CompSort": (p9_compsort, "Compression sort — Partition Don't Sort!"),
}

# ═══════════════════════════════════════════════════════════════
# TÉCNICAS DE INDEXAÇÃO (mesmas do 07)
# ═══════════════════════════════════════════════════════════════

def i1_zonemaps(df, path, partition_cols, aux=None):
    escrever_parquet(df, path, partition_cols, row_group_size=50_000)

def i2_bloom_std(df, path, partition_cols, aux=None):
    bloom_cols = [c for c in COLS_ALTA_CARD if c in df.columns]
    escrever_parquet(df, path, partition_cols, bloom_cols=bloom_cols,
                     bloom_fpp=0.01, row_group_size=50_000)

def i3_bloom_adaptativo(df, path, partition_cols, aux=None):
    bloom_config = {}
    for col in df.columns:
        n_vals = df[col].nunique()
        if n_vals > 50_000:
            bloom_config[col] = 0.001
        elif n_vals > 1_000:
            bloom_config[col] = 0.01
    bloom_cols = list(bloom_config.keys())
    fpp = min(bloom_config.values()) if bloom_config else 0.01
    escrever_parquet(df, path, partition_cols, bloom_cols=bloom_cols,
                     bloom_fpp=fpp, row_group_size=30_000)

def i4_bitmap(df, path, partition_cols, aux=None):
    df = df.copy()
    sort_bitmap = [c for c in COLS_BAIXA_CARD if c in df.columns]
    sidecar = {col: sorted(df[col].dropna().unique().tolist()) for col in sort_bitmap}
    escrever_parquet(df, path, partition_cols,
                     sort_cols=sort_bitmap, row_group_size=10_000)
    with open(os.path.join(path, "_bitmap_sidecar.json"), "w") as fh:
        json.dump(sidecar, fh, indent=2, default=str)

def i5_ext_skipping(df, path, partition_cols, aux=None):
    escrever_parquet(df, path, partition_cols, row_group_size=25_000)
    sidecar = {"row_groups": []}
    rg_size = 25_000
    for i in range(0, len(df), rg_size):
        chunk = df.iloc[i:i + rg_size]
        rg_stats = {"rows": len(chunk), "columns": {}}
        for col in df.columns:
            if df[col].dtype == object:
                n_vals = chunk[col].nunique()
                stats = {"null_count": int(chunk[col].isna().sum()), "distinct_count": int(n_vals)}
                if n_vals <= 20:
                    stats["value_list"] = sorted(chunk[col].dropna().unique().tolist())
                else:
                    stats["min"] = str(chunk[col].dropna().min()) if not chunk[col].dropna().empty else None
                    stats["max"] = str(chunk[col].dropna().max()) if not chunk[col].dropna().empty else None
            else:
                num = pd.to_numeric(chunk[col], errors="coerce").dropna()
                stats = {"null_count": int(chunk[col].isna().sum()),
                         "min": float(num.min()) if not num.empty else None,
                         "max": float(num.max()) if not num.empty else None}
            rg_stats["columns"][col] = stats
        sidecar["row_groups"].append(rg_stats)
    with open(os.path.join(path, "_ext_skipping.json"), "w") as fh:
        json.dump(sidecar, fh, default=str)

INDEXACOES = {
    "I1_ZoneMaps":   (i1_zonemaps,        "Zone maps — baseline"),
    "I2_Bloom":      (i2_bloom_std,       "Bloom filters standard"),
    "I3_AdaptBloom": (i3_bloom_adaptativo,"Adaptive Learned Bloom"),
    "I4_Bitmap":     (i4_bitmap,          "Bitmap / Roaring Bitmap"),
    "I5_ExtSkip":    (i5_ext_skipping,    "Extensible Data Skipping"),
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
    - Modo normal: 45 combinacoes P×I.
    - SEM_INDEXACAO=True: apenas as 9 tecnicas de particionamento,
      com escrita Parquet simples (sem bloom/bitmap/sidecars de indice).
    """
    matrix_path = os.path.join(GOLD_PATH, nome, "matrix")
    os.makedirs(matrix_path, exist_ok=True)

    # Em modo sem indexacao, so a "indexacao" baseline (escrita simples)
    if SEM_INDEXACAO:
        indexacoes_usar = {"SemIndex": (i1_zonemaps, "Sem indexacao (escrita Parquet simples)")}
    else:
        indexacoes_usar = INDEXACOES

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
                if aux and isinstance(aux, dict) and p_id == "P4_SOP":
                    with open(os.path.join(path, "union_vectors.json"), "w") as fh:
                        json.dump(aux, fh, indent=2)

                n_f = n_ficheiros(path)
                mb  = tamanho_mb(path)
                skew = calcular_skew_ratio(path)
                t   = time.perf_counter() - t0

                meta = {
                    "dataset":        nome,
                    "combinacao":     nome_combo,
                    "particao_id":    p_id,
                    "particao_desc":  p_desc,
                    "indexacao_id":   i_id,
                    "indexacao_desc": i_desc,
                    "partition_cols": partition_cols,
                    "n_ficheiros":    n_f,
                    "tamanho_mb":     round(mb, 2),
                    "tempo_build_s":  round(t, 2),
                    "n_linhas":       len(df_p),
                    "skew_cv":        skew["cv"],
                    "skew_max_min":   skew["max_min_ratio"],
                }
                guardar_meta(path, meta)
                log.info(f"     {n_f} ficheiros · {mb:.1f} MB · {t:.1f}s")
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
