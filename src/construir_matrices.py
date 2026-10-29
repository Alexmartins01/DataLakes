"""
construir_matrices.py
Aplica as 8 tecnicas de PARTICIONAMENTO a cada dataset, escrevendo uma pasta
de ficheiros Parquet por tecnica.

Estrutura de saida (uma pasta por particao, SEM indices):
  data/gold/<dataset>/matrix/
    P1_Range/  P2_Quantis/  P3_Gini/  P4_SOP/
    P5_Zorder/ P6_Hilbert/  P7_AQWA/  P8_CompSort/

A dimensao de INDEXACAO ja NAO e materializada em disco: no novo estudo o
indice (ART / zone maps ordenadas) e construido em memoria pelo benchmark,
sobre uma tabela carregada a partir destes ficheiros (ver indexacao_art.py).
Por isso este script escreve apenas o layout de particionamento — uma pasta
por tecnica — sem sidecars, sem bloom/bitmap/colsketch e sem a matriz P×I.

Le os dados da Silver unificada de cada dataset.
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
COLS_ALTA_CARD  = ["cliente_id", "produto_id", "registo_id"]
COLS_TEMPORAIS  = ["ano", "mes", "dia"]

RG_SIZE = 50_000     # row group de referencia


def workload_frequencias():
    """Frequencia de cada coluna de filtro no catalogo de queries."""
    freq = Counter()
    for q in QUERIES_BASE:
        for col in q.get("filtro_cols", []):
            freq[col] += 1
    return freq


# ═══════════════════════════════════════════════════════════════
# LER DATASET
# ═══════════════════════════════════════════════════════════════

def ler_dataset(nome):
    """Le a Silver unificada de um dataset via DuckDB."""
    pasta = os.path.join(SILVER_PATH, nome, "transacoes")
    pasta_norm = pasta.replace("\\", "/")
    if not glob.glob(os.path.join(pasta, "*.parquet")):
        log.error(f"Sem dados em {pasta}. Corre primeiro o silver.py")
        sys.exit(1)
    con = duckdb.connect()
    df = con.execute(
        f"SELECT * FROM read_parquet('{pasta_norm}/*.parquet', union_by_name=true)"
    ).df()
    con.close()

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

def escrever_parquet(df, path, partition_cols=None, row_group_size=RG_SIZE,
                     sort_cols=None):
    """
    Escreve o df como Parquet particionado por `partition_cols` (pastas hive
    col=val/), com row groups de `row_group_size`. Escrita simples: so dados,
    sem sidecars nem bloom (o indice e construido pelo benchmark, em memoria).
    """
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

    def _write(tbl, fpath, rg):
        os.makedirs(os.path.dirname(fpath), exist_ok=True)
        pq.write_table(tbl, fpath, compression="snappy",
                       write_statistics=True, row_group_size=rg)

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

    _write(pa.Table.from_pandas(df_w, preserve_index=False),
           os.path.join(path, "data.parquet"), row_group_size)


def tamanho_parquet_mb(path):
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
# TÉCNICAS DE PARTICIONAMENTO (8)
# ═══════════════════════════════════════════════════════════════

def gini(series, max_null_pct=0.5):
    """Gini Impurity robusto a colunas esparsas (CART; Breiman et al., 1984)."""
    n_total = len(series)
    if n_total == 0:
        return 1.0
    if series.isna().mean() > max_null_pct:
        return 1.0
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
    features = [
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
        ("fonte_batch",      lambda d: d.get("_fonte", pd.Series()) == "batch"),
        ("fonte_streaming",  lambda d: d.get("_fonte", pd.Series()) == "streaming"),
        ("fonte_reviews",    lambda d: d.get("_fonte", pd.Series()) == "nao_estruturado"),
        ("rating_baixo",     lambda d: pd.to_numeric(d.get("rating", pd.Series()), errors="coerce") <= 2),
        ("canal_mobile",     lambda d: d.get("canal", pd.Series()).isin(["app_ios", "app_android"])),
        ("late_arrival",     lambda d: d.get("is_late_arrival", pd.Series()).astype(str) == "true"),
    ]
    for nome, fn in features:
        try:
            df[f"_f_{nome}"] = fn(df).fillna(False).astype(int)
        except Exception:
            df[f"_f_{nome}"] = 0

    freq_workload = Counter()
    for q in QUERIES_BASE:
        for feat in q.get("sop_features", []):
            freq_workload[feat] += 1
    nomes_features = [n for n, _ in features]
    top_blocking = [f for f, _ in freq_workload.most_common() if f in nomes_features][:8]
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
            normed.append(np.zeros(len(df), dtype=np.int64)); continue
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
    n = 1 << p; d = 0; s = n >> 1
    while s > 0:
        rx = 1 if (x & s) > 0 else 0
        ry = 1 if (y & s) > 0 else 0
        d += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                x = n - 1 - x; y = n - 1 - y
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
    """AQWA — workload-aware: colunas de particao derivadas da frequencia
    de colunas de filtro no catalogo de queries."""
    freq_cols = workload_frequencias()
    elegiveis = set(COLS_BAIXA_CARD + COLS_TEMPORAIS)
    top = [c for c, _ in freq_cols.most_common()
           if c in df.columns and c in elegiveis][:2]
    if len(top) < 2:
        top = [c for c in COLS_BAIXA_CARD if c in df.columns][:2]
    log.info(f"    P7 AQWA: {top}")
    df = df.copy()
    for col in list(top):
        if df[col].dtype in ["int64", "Int64", "float64"] and col not in COLS_BAIXA_CARD:
            df[f"_aqwa_{col}"] = pd.qcut(
                pd.to_numeric(df[col], errors="coerce"), q=6,
                labels=False, duplicates="drop").fillna(0).astype(int)
            top[top.index(col)] = f"_aqwa_{col}"
    return df, top, None


def p8_compsort(df):
    """CompSort — Partition Don't Sort! (Lemire & Kaser, 2011): ordena por
    colunas de baixa cardinalidade antes de particionar por ano/mes."""
    df = df.copy()
    sort_order = [c for c, _ in sorted(
        {c: gini(df[c]) for c in COLS_BAIXA_CARD if c in df.columns}.items(),
        key=lambda x: x[1])]
    if sort_order:
        df = df.sort_values(sort_order)
    log.info(f"    P8 CompSort: {sort_order}")
    return df, ["ano", "mes"], sort_order


PARTICOES = {
    "P1_Range":    (p1_range,    "Range manual (ano/mes)"),
    "P2_Quantis":  (p2_quantis,  "Quantis — Jigsaw"),
    "P3_Gini":     (p3_gini,     "Gini Impurity — data-driven (CART)"),
    "P4_SOP":      (p4_sop,      "SOP — workload-driven"),
    "P5_Zorder":   (p5_zorder,   "Z-order — multi-dimensional"),
    "P6_Hilbert":  (p6_hilbert,  "Hilbert curve — HCIndex"),
    "P7_AQWA":     (p7_aqwa,     "AQWA — adaptive workload-aware"),
    "P8_CompSort": (p8_compsort, "Compression sort — Partition Don't Sort!"),
}


def resolver_tecnicas(selecao):
    """
    Traduz uma selecao de tecnicas (lista de strings, 'P2' ou 'P2_Quantis')
    nos ids completos de PARTICOES. Devolve a lista de ids validos, na ordem
    canonica. Selecao vazia/None = todas.
    """
    if not selecao:
        return list(PARTICOES.keys())
    pedidos = {s.strip().upper() for s in selecao if s.strip()}
    out = []
    for pid in PARTICOES:
        prefixo = pid.split("_")[0].upper()   # P2_Quantis -> P2
        if pid.upper() in pedidos or prefixo in pedidos:
            out.append(pid)
    return out


# ═══════════════════════════════════════════════════════════════
# METRICA: DATA SKEW RATIO
# ═══════════════════════════════════════════════════════════════

def calcular_skew_ratio(path):
    """CV dos tamanhos de ficheiro (uniformidade das particoes)."""
    ficheiros = glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True)
    tamanhos = [os.path.getsize(f) for f in ficheiros if os.path.getsize(f) > 0]
    if not tamanhos:
        return {"cv": 0.0, "max_min_ratio": 1.0, "n_particoes": 0}
    arr = np.array(tamanhos, dtype=float)
    media = arr.mean()
    cv = float(arr.std() / media) if media > 0 else 0.0
    max_min = float(arr.max() / arr.min()) if arr.min() > 0 else float("inf")
    return {"cv": round(cv, 4), "max_min_ratio": round(max_min, 2),
            "n_particoes": len(tamanhos)}


# ═══════════════════════════════════════════════════════════════
# CONSTRUÇÃO DAS PARTIÇÕES PARA UM DATASET
# ═══════════════════════════════════════════════════════════════

def construir_particoes_dataset(nome, df, tecnicas=None):
    """
    Aplica as tecnicas de particionamento escolhidas ao dataset, escrevendo
    uma pasta por tecnica (nome = id da particao, ex.: P1_Range). Sem indices.
    `tecnicas` = None constroi todas; caso contrario, so as indicadas (os ids
    ja resolvidos por resolver_tecnicas).
    """
    matrix_path = os.path.join(GOLD_PATH, nome, "matrix")
    os.makedirs(matrix_path, exist_ok=True)

    alvo = tecnicas or list(PARTICOES.keys())

    # Limpar APENAS pastas obsoletas: as que nao correspondem a nenhuma tecnica
    # conhecida (ex.: as antigas P*_I*_* da matriz P×I). As pastas de tecnicas
    # validas que nao estao a ser reconstruidas agora MANTEM-SE — construir so
    # P2..P8 nao apaga uma P1 ja existente.
    import shutil
    conhecidas = set(PARTICOES.keys())
    obsoletas = [d.path for d in os.scandir(matrix_path)
                 if d.is_dir() and not d.name.startswith("_") and d.name not in conhecidas]
    if obsoletas:
        log.warning(f"  A remover {len(obsoletas)} pasta(s) obsoleta(s) "
                    f"(ex.: matriz P×I antiga):")
        for p in obsoletas:
            log.warning(f"    - {os.path.basename(p)}")
            shutil.rmtree(p, ignore_errors=True)

    resultados = []
    total = len(alvo)
    for done, p_id in enumerate(alvo, 1):
        p_fn, p_desc = PARTICOES[p_id]
        path = os.path.join(matrix_path, p_id)
        log.info(f"  ({done}/{total}) {p_id}")
        t0 = time.perf_counter()
        try:
            df_p, partition_cols, aux = p_fn(df)
            escrever_parquet(df_p, path, partition_cols, row_group_size=RG_SIZE,
                             sort_cols=aux if isinstance(aux, list) else None)

            # union_vectors do SOP (usado pelo estudo de ficheiros)
            if aux and isinstance(aux, dict) and p_id == "P4_SOP":
                with open(os.path.join(path, "union_vectors.json"), "w") as fh:
                    json.dump(aux, fh, indent=2)

            t = time.perf_counter() - t0
            n_f = n_ficheiros(path)
            mb = tamanho_parquet_mb(path)
            skew = calcular_skew_ratio(path)

            meta = {
                "dataset":        nome,
                "particao_id":    p_id,
                "particao_desc":  p_desc,
                "partition_cols": partition_cols,
                "n_ficheiros":    n_f,
                "tamanho_parquet_mb": round(mb, 2),
                "tempo_build_s":  round(t, 2),
                "n_linhas":       len(df_p),
                "skew_cv":        skew["cv"],
                "skew_max_min":   skew["max_min_ratio"],
            }
            guardar_meta(path, meta)
            log.info(f"     {n_f} ficheiros · {mb:.1f} MB · {t:.1f}s · skew_cv {skew['cv']:.2f}")
            resultados.append(meta)
        except Exception as e:
            log.error(f"     FALHOU: {e}")
            resultados.append({"dataset": nome, "particao_id": p_id, "erro": str(e)})

    pd.DataFrame(resultados).to_csv(
        os.path.join(matrix_path, "_sumario_build.csv"), index=False, encoding="utf-8")
    log.info(f"  [{nome}] {total} particoes concluidas")
    return resultados


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None,
                        help="all | normal_1x | normal_5x | normal_25x | ...")
    parser.add_argument("--tecnicas", default=None,
                        help="tecnicas a construir, separadas por virgula "
                             "(ex.: P2,P3,P4 ou P2_Quantis). Omitir = todas.")
    args = parser.parse_args()

    if args.dataset == "all":
        datasets = list(DATASETS)
    elif args.dataset:
        datasets = [args.dataset]
    else:
        datasets = cfg_datasets()

    selecao = args.tecnicas.split(",") if args.tecnicas else None
    tecnicas = resolver_tecnicas(selecao)
    if not tecnicas:
        print(f"Nenhuma tecnica valida em '{args.tecnicas}'. "
              f"Validas: {', '.join(PARTICOES)}")
        sys.exit(1)

    print("=" * 60)
    print(f"  Construir particoes — {len(datasets)} dataset(s)")
    print(f"  {len(tecnicas)} tecnica(s): {', '.join(tecnicas)}")
    print("=" * 60)

    t_total = time.perf_counter()
    for nome in datasets:
        log.info(f"\n{'='*50}")
        log.info(f"[{nome.upper()}]")
        log.info(f"{'='*50}")
        df = ler_dataset(nome)
        construir_particoes_dataset(nome, df, tecnicas)

    t_total = time.perf_counter() - t_total
    print(f"\n  [DONE] {len(datasets)} dataset(s) em {t_total/60:.1f} min")
    print(f"  Proximo passo: python benchmark_completo.py")
