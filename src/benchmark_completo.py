"""
12_benchmark_completo.py
Benchmark sobre os datasets configurados.
Para cada dataset corre o catalogo de queries × N_RUNS execucoes sobre
cada variante presente na pasta matrix (8 tecnicas de particionamento,
ou 8 × 4 = 32 combinacoes particao × indice).

Produz por dataset:
  - CSV bruto
  - Pivot latencia + pivot skipping
  - Heatmap latencia + heatmap skipping

Produz no final:
  - Tabela comparativa entre datasets (melhor combinacao por dataset)
  - Grafico comparativo de latencias por tecnica entre datasets

Tecnicas retiradas e renumeradas:
  A QUILTS foi retirada do estudo e NUNCA e medida: pastas 'P8_QUILTS*'
  que ainda existam na matrix sao ignoradas. Pastas com a numeracao antiga
  ('P9_CompSort*') sao medidas e gravadas com o nome atual ('P8_CompSort*').

Medir so algumas tecnicas:
    python benchmark_completo.py --dataset normal_25x --tecnicas P5,P6
  (ou a variavel de ambiente DL_TECNICAS=P5,P6, que o menu passa aos
  scripts). Mede apenas essas tecnicas e JUNTA o resultado ao CSV bruto
  mais recente do mesmo dataset e do mesmo modo (com/sem indexacao),
  substituindo as linhas dessas tecnicas. O CSV gravado fica completo, e a
  coluna 'medido_em' indica de que execucao vem cada linha.

  ATENCAO: latencias medidas em execucoes diferentes nao sao rigorosamente
  comparaveis (o estado da maquina varia entre execucoes). Para comparar
  latencias entre tecnicas, o mais seguro e reconstruir so as tecnicas
  alteradas (construir_matrices.py --tecnicas ...) e depois medir TODAS
  numa unica execucao (este script sem --tecnicas).
"""
import os
import re
import sys
import glob
import json
import time
import base64
import hashlib
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import (BASE_DIR, LOG_DIR, datasets_a_processar, motor_efetivo,
                    COMPARAR_CPU_GPU, N_RUNS as CFG_N_RUNS,
                    SO_PARTICIONAMENTO, INDEXACAO_BASELINE, SEM_INDEXACAO)
from queries import queries_para_dataset, QUERIES_BASE, QUERIES_EXTRAS
from motor import criar_motor
from tecnicas import (ORDEM_TECNICAS, normalizar_tecnicas, tecnica_retirada,
                      nome_atual, resolver_tecnicas)

# ── Caminhos ─────────────────────────────────────────────────
GOLD_PATH       = os.path.join(BASE_DIR, "data", "gold")
RESULTADOS_PATH = os.path.join(BASE_DIR, "resultados", "completo")
os.makedirs(RESULTADOS_PATH, exist_ok=True)

DATASETS = ["normal", "bt_g1", "bt_g2", "bt_g3", "bt_g4"]

DATASET_LABELS = {
    "normal": "Normal\n(uniforme)",
    "bt_g1":  "BT-G1\n(skew temporal)",
    "bt_g2":  "BT-G2\n(workload rep.)",
    "bt_g3":  "BT-G3\n(cardinalidade)",
    "bt_g4":  "BT-G4\n(multi-dim)",
}

# ── Logging ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            os.path.join(LOG_DIR, "benchmark_completo.log"), encoding="utf-8"
        ),
    ],
)
log = logging.getLogger("benchmark_completo")

N_RUNS = CFG_N_RUNS

# Colunas que aparecem directamente nas queries
COLUNAS_QUERY = {
    # Transacoes (workload original)
    "mes", "regiao", "estado", "categoria", "ano",
    "valor_total", "metodo_pagamento", "quantidade", "desconto",
    # IDs (lookups)
    "produto_id", "cliente_id", "registo_id",
    # Fonte e campos especificos (streaming/reviews)
    "_fonte", "canal", "is_late_arrival",
    "rating", "texto", "titulo", "tags",
}

# ═══════════════════════════════════════════════════════════════
# UTILITÁRIOS (idênticos ao 08)
# ═══════════════════════════════════════════════════════════════

def normalizar_path(path):
    return path.replace("\\", "/")

def contar_ficheiros(pasta):
    return len(glob.glob(os.path.join(pasta, "**", "*.parquet"), recursive=True))

def obter_partition_cols(pasta):
    cols = []
    try:
        for entry in os.scandir(pasta):
            if entry.is_dir() and "=" in entry.name:
                col = entry.name.split("=")[0]
                cols.append(col)
                for sub in os.scandir(entry.path):
                    if sub.is_dir() and "=" in sub.name:
                        sub_col = sub.name.split("=")[0]
                        if sub_col not in cols:
                            cols.append(sub_col)
                break
    except Exception:
        pass
    return cols

def carregar_meta(pasta):
    meta_path = os.path.join(pasta, "_meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as fh:
            return json.load(fh)
    return {}

def carregar_union_vectors(pasta):
    path = os.path.join(pasta, "union_vectors.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    matrix_dir = os.path.dirname(pasta)
    for f in glob.glob(os.path.join(matrix_dir, "P4_SOP_*", "union_vectors.json")):
        with open(f) as fh:
            return json.load(fh)
    for f in glob.glob(os.path.join(matrix_dir, "P4_SOP_*", "**", "union_vectors.json"), recursive=True):
        with open(f) as fh:
            return json.load(fh)
    return None

def calcular_skipping_sop(union_vectors, query):
    """
    Skipping do SOP via union vectors, ponderado por LINHAS de cada bloco
    (campo '_n_linhas' guardado pelo 11). Um bloco e saltado se nenhuma
    feature da query esta activa no seu union vector. Sem '_n_linhas',
    cai no fallback de proporcao de blocos.
    """
    if not union_vectors:
        return 0, 1, 0.0
    features_query = query.get("sop_features", [])
    if not features_query:
        return 0, len(union_vectors), 0.0

    n_blocos = len(union_vectors)
    saltados = 0
    linhas_total, linhas_saltadas = 0, 0
    tem_linhas = all("_n_linhas" in uv for uv in union_vectors.values())

    for uv in union_vectors.values():
        n_lin = uv.get("_n_linhas", 0)
        linhas_total += n_lin
        pode_saltar = all(uv.get(f, 0) == 0 for f in features_query)
        if pode_saltar:
            saltados += 1
            linhas_saltadas += n_lin

    if tem_linhas and linhas_total > 0:
        pct = round(linhas_saltadas / linhas_total * 100, 1)
    else:
        pct = round(saltados / n_blocos * 100, 1)
    return saltados, n_blocos, pct

def _extrair_valores_filtro(sql, col):
    """Extrai valores concretos do filtro para uma coluna no SQL."""
    import re
    m = re.search(rf"\b{col}\s+in\s*\(([^)]+)\)", sql, re.IGNORECASE)
    if m:
        raw = m.group(1)
        vals = [v.strip().strip("'\"") for v in raw.split(",")]
        return [v for v in vals if v]
    m = re.search(rf"\b{col}\s*=\s*'([^']+)'", sql, re.IGNORECASE)
    if m:
        return [m.group(1)]
    m = re.search(rf"\b{col}\s*=\s*(\d+)", sql, re.IGNORECASE)
    if m:
        return [m.group(1)]
    return None

def _bytes_parquet(pasta):
    """Total de bytes de ficheiros parquet sob a pasta (recursivo)."""
    total = 0
    for dp, _, files in os.walk(pasta):
        for f in files:
            if f.endswith(".parquet"):
                total += os.path.getsize(os.path.join(dp, f))
    return total

def estimar_skipping_partition(pasta, query, n_total, partition_cols):
    """
    Simula partition pruning hierarquico (estilo Hive) e mede o skipping
    em BYTES (volume real), nao em contagem de ficheiros.

    Percorre a arvore de pastas nivel a nivel. Em cada nivel col=val:
      - se a query filtra essa coluna por valores concretos, mantem apenas
        as pastas cujo valor satisfaz o filtro (qualquer nivel, nao so o 1o)
      - caso contrario, desce em todas
    Skipping% = 1 - bytes_lidos / bytes_totais.
    Devolve (n_ficheiros_lidos, pct_skipping_bytes).
    """
    sql = query["sql"]

    # Extrair filtros aplicaveis as colunas de particao
    filtros = {}
    for col in partition_cols:
        if col not in COLUNAS_QUERY:
            continue
        if col.lower() not in sql.lower():
            continue
        vals = _extrair_valores_filtro(sql, col)
        if vals:
            filtros[col] = set(str(v) for v in vals)

    bytes_total = _bytes_parquet(pasta)
    if bytes_total == 0:
        return n_total, 0.0

    if not filtros:
        return n_total, 0.0

    # BFS pela arvore de particoes
    pastas_activas = [pasta]
    while True:
        proximas = []
        expandiu = False
        for p in pastas_activas:
            subdirs = [e for e in os.scandir(p) if e.is_dir() and "=" in e.name]
            if not subdirs:
                proximas.append(p)  # folha — mantem
                continue
            expandiu = True
            col_nivel = subdirs[0].name.split("=")[0]
            vals_filtro = filtros.get(col_nivel)
            for sd in subdirs:
                val = sd.name.split("=", 1)[1]
                if vals_filtro is None or val in vals_filtro:
                    proximas.append(sd.path)
        pastas_activas = proximas
        if not expandiu:
            break

    bytes_lidos = sum(_bytes_parquet(p) for p in pastas_activas)
    n_lidos = sum(
        len(glob.glob(os.path.join(p, "**", "*.parquet"), recursive=True))
        for p in pastas_activas
    )
    pct_skip = round((1 - bytes_lidos / bytes_total) * 100, 1)
    return max(1, n_lidos), max(0.0, pct_skip)


# ═══════════════════════════════════════════════════════════════
# SKIPPING POR INDICE (I1..I4)
#
# O indice actua DENTRO dos ficheiros que a particao nao descartou,
# ao nivel de ROW GROUP. O skipping total de uma combinacao P×I e:
#
#   total = 1 - (fracao_lida_particao × fracao_lida_indice)
#
# ou seja, o indice so pode podar o que sobrou depois do particionamento.
# Cada funcao devolve a FRACAO DE ROW GROUPS que tem de ser lida (0..1);
# 1.0 = o indice nao descarta nada.
# ═══════════════════════════════════════════════════════════════

def _extrair_predicados(sql):
    """
    Extrai predicados por coluna do SQL, incluindo igualdades E intervalos.
    Devolve {col: {"eq": [valores], "min": x, "max": y}}.

    Estende o _extrair_valores_filtro (que so via igualdades), porque as
    zone maps e o column sketch dependem de predicados de intervalo.
    """
    import re
    preds = {}
    for col in COLUNAS_QUERY:
        if col.lower() not in sql.lower():
            continue
        p = {}
        # igualdade / IN
        vals = _extrair_valores_filtro(sql, col)
        if vals:
            p["eq"] = [str(v) for v in vals]
        # BETWEEN a AND b
        m = re.search(rf"\b{col}\s+between\s+([\d.]+)\s+and\s+([\d.]+)", sql, re.I)
        if m:
            p["min"], p["max"] = float(m.group(1)), float(m.group(2))
        else:
            # comparacoes simples: col > x, col >= x, col < y, col <= y
            for op, chave in ((">=", "min"), (">", "min"), ("<=", "max"), ("<", "max")):
                mm = re.search(rf"\b{col}\s*{re.escape(op)}\s*([\d.]+)", sql)
                if mm:
                    p[chave] = float(mm.group(1))
        if p:
            preds[col] = p
    return preds


def _carregar_sidecar(pasta):
    """Le o sidecar de indice de uma variante (o primeiro _idx_*.json que existir)."""
    for nome in ("_idx_zonemaps.json", "_idx_bitmap.json",
                 "_idx_bloom.json", "_idx_colsketch.json"):
        caminho = os.path.join(pasta, nome)
        if os.path.isfile(caminho):
            try:
                with open(caminho) as fh:
                    return json.load(fh)
            except Exception as e:
                log.warning(f"    sidecar ilegivel ({nome}): {e}")
                return None
    return None


def _skip_zonemaps(idx, preds):
    """
    Zone maps: um row group e descartado se o intervalo [min, max] de alguma
    coluna filtrada nao intersecta o predicado.

    ATENCAO AOS TIPOS: o sidecar guarda min/max como float para colunas
    numericas, mas os valores extraidos do SQL vem como string ("1", "2023").
    Comparar lexicograficamente ("1.0" <= "1") da False e descartaria um row
    group que CONTEM o valor — falso negativo, resultado errado. A comparacao
    e feita numericamente sempre que ambos os lados sao numeros.
    """
    zonas = idx.get("zonas", [])
    if not zonas or not preds:
        return 1.0
    lidos = 0
    for z in zonas:
        manter = True
        for col, p in preds.items():
            st = z["cols"].get(col)
            if not st or st["min"] is None:
                continue
            lo, hi = st["min"], st["max"]
            lo_n, hi_n = _num(lo), _num(hi)

            if "min" in p and hi_n is not None and hi_n < p["min"]:
                manter = False; break
            if "max" in p and lo_n is not None and lo_n > p["max"]:
                manter = False; break

            if "eq" in p:
                dentro = False
                for v in p["eq"]:
                    v_n = _num(v)
                    if v_n is not None and lo_n is not None and hi_n is not None:
                        if lo_n <= v_n <= hi_n:
                            dentro = True; break
                    else:
                        if str(lo) <= str(v) <= str(hi):
                            dentro = True; break
                if not dentro:
                    manter = False; break
        if manter:
            lidos += 1
    return lidos / len(zonas) if zonas else 1.0


def _skip_bitmap(idx, preds):
    """
    Bitmap: para um predicado de igualdade sobre uma coluna indexada, so se
    leem os row groups cujo bitmap tem o bit ligado para algum dos valores.
    """
    bitmaps = idx.get("bitmaps", {})
    n_rg = idx.get("n_row_groups", 0)
    if not n_rg or not bitmaps:
        return 1.0
    candidatos = None
    for col, p in preds.items():
        if col not in bitmaps or "eq" not in p:
            continue
        rgs = set()
        for v in p["eq"]:
            rgs.update(bitmaps[col].get(str(v), []))
        candidatos = rgs if candidatos is None else (candidatos & rgs)
    if candidatos is None:
        return 1.0     # nenhum predicado utilizavel por este indice
    return len(candidatos) / n_rg


def _skip_bloom(idx, preds):
    """
    Bloom: descarta os row groups cujo filtro responde negativamente ao
    valor procurado (sem falsos negativos — o descarte e seguro).
    """
    filtros = idx.get("filtros", {})
    n_rg = idx.get("n_row_groups", 0)
    if not n_rg or not filtros:
        return 1.0
    manter = None
    for col, p in preds.items():
        if col not in filtros or "eq" not in p:
            continue
        rgs = set()
        for f in filtros[col]:
            try:
                bits = bytearray(base64.b64decode(f["bits_b64"]))
            except Exception:
                continue
            m, k = f["m"], f["k"]
            if any(_bloom_contem(bits, m, k, v) for v in p["eq"]):
                rgs.add(f["rg"])
        manter = rgs if manter is None else (manter & rgs)
    if manter is None:
        return 1.0
    return len(manter) / n_rg


def _bloom_contem(bits, m, k, valor):
    """Teste de pertenca (espelha construir_matrices.bloom_contem)."""
    h = hashlib.md5(str(valor).encode()).digest()
    h1 = int.from_bytes(h[:8], "little")
    h2 = int.from_bytes(h[8:], "little") | 1
    for i in range(k):
        pos = (h1 + i * h2) % m
        if not (bits[pos >> 3] >> (pos & 7)) & 1:
            return False
    return True


def _skip_colsketch(idx, preds):
    """
    Column Sketch: o predicado e traduzido para o intervalo de codigos
    correspondente; descartam-se os row groups cujo conjunto de codigos nao
    intersecta esse intervalo. Como o mapa preserva a ordenacao, isto
    funciona tanto para igualdade como para intervalos, e de forma robusta
    a distribuicao (os codigos sao equi-ocupados).
    """
    mapas = idx.get("mapas", {})
    sketches = idx.get("sketches", [])
    if not sketches or not mapas:
        return 1.0

    def codigos_do_predicado(col, p):
        m = mapas.get(col)
        if not m:
            return None
        if m["tipo"] == "numerico":
            fr = m["fronteiras"]
            import bisect
            lo_c = bisect.bisect_right(fr, p["min"]) if "min" in p else 0
            hi_c = bisect.bisect_right(fr, p["max"]) if "max" in p else len(fr)
            if "eq" in p:
                cs = set()
                for v in p["eq"]:
                    vv = _num(v)
                    if vv is not None:
                        cs.add(bisect.bisect_right(fr, vv))
                return cs
            return set(range(lo_c, hi_c + 1))
        vmap = m["valores"]
        if "eq" in p:
            return {vmap[str(v)] for v in p["eq"] if str(v) in vmap}
        return None

    lidos = 0
    for s in sketches:
        manter = True
        for col, p in preds.items():
            alvo = codigos_do_predicado(col, p)
            if not alvo:
                continue
            presentes = s["cols"].get(col, {}).get("codigos")
            if presentes is None:
                continue
            if not (set(presentes) & alvo):
                manter = False
                break
        if manter:
            lidos += 1
    return lidos / len(sketches) if sketches else 1.0


def _num(v):
    """Converte para float se possivel, senao None."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


_SKIP_POR_TIPO = {
    "zonemaps":  _skip_zonemaps,
    "bitmap":    _skip_bitmap,
    "bloom":     _skip_bloom,
    "colsketch": _skip_colsketch,
}


def estimar_skipping_indice(pasta, query):
    """
    Fracao de row groups que o INDICE obriga a ler (0..1), dentro do que a
    particao ja nao descartou. 1.0 = o indice nao acrescenta skipping.
    Devolve tambem o tipo de indice, para diagnostico.
    """
    idx = _carregar_sidecar(pasta)
    if not idx:
        return 1.0, None
    fn = _SKIP_POR_TIPO.get(idx.get("tipo"))
    if not fn:
        return 1.0, idx.get("tipo")
    preds = _extrair_predicados(query["sql"])
    if not preds:
        return 1.0, idx.get("tipo")
    try:
        frac = fn(idx, preds)
    except Exception as e:
        log.warning(f"    skipping de indice falhou ({idx.get('tipo')}): {e}")
        return 1.0, idx.get("tipo")
    return max(0.0, min(1.0, frac)), idx.get("tipo")


def estimar_skipping_total(pasta, query, n_total, partition_cols):
    """
    Skipping combinado de PARTICAO + INDICE.

    A particao descarta ficheiros; o indice descarta row groups dentro dos
    ficheiros restantes. As fracoes lidas multiplicam-se:

        frac_lida_total = frac_lida_particao × frac_lida_indice
        skipping_total% = (1 - frac_lida_total) × 100

    Devolve (n_ficheiros_lidos, pct_skipping_total, pct_skipping_particao,
             pct_skipping_indice, tipo_indice).
    """
    n_lidos, pct_part = estimar_skipping_partition(pasta, query, n_total, partition_cols)
    frac_part = 1.0 - (pct_part / 100.0)

    frac_idx, tipo = estimar_skipping_indice(pasta, query)
    pct_idx = round((1.0 - frac_idx) * 100, 1)

    frac_total = frac_part * frac_idx
    pct_total = round((1.0 - frac_total) * 100, 1)
    return n_lidos, max(0.0, pct_total), pct_part, max(0.0, pct_idx), tipo

def _medir_motor(motor, sql_template, pasta, n_runs):
    """Aquece e cronometra n_runs execucoes num dado motor. Devolve lista de ms."""
    motor.aquecer(sql_template, pasta)
    lats = []
    for _ in range(n_runs):
        lats.append(motor.cronometrar(sql_template, pasta))
    return [l for l in lats if not (isinstance(l, float) and l != l)]

def executar_query(pasta, query, meta, n_runs=N_RUNS, motores=None):
    """
    Executa a query nos motores fornecidos (1 = so um motor; 2 = CPU+GPU).
    `motores` e um dict {nome: instancia}. A latencia reportada em
    lat_media e a do primeiro motor (motor principal); se houver dois,
    os tempos do segundo vao em colunas lat_<nome>.
    """
    sql_template   = query["sql"]   # contem {t}, preenchido pelo motor
    n_total        = contar_ficheiros(pasta)
    partition_cols = meta.get("partition_cols", obter_partition_cols(pasta))
    p_id           = meta.get("particao_id", "")

    if motores is None:
        motores = {"cpu": criar_motor("cpu")}

    nomes = list(motores.keys())
    lats_por_motor = {}
    for nome, motor in motores.items():
        lats_por_motor[nome] = _medir_motor(motor, sql_template, pasta, n_runs)

    # Motor principal = primeiro da lista
    lats_ok = lats_por_motor[nomes[0]]
    if not lats_ok:
        return None

    # Calcular skipping: particao (ficheiros) × indice (row groups)
    if "SOP" in p_id:
        uv = carregar_union_vectors(pasta)
        _, _, pct_part = calcular_skipping_sop(uv, query)
        n_lidos = max(1, int(n_total * (1 - pct_part / 100)))
        # o indice actua na mesma sobre o que a particao SOP nao descartou
        frac_idx, tipo_idx = estimar_skipping_indice(pasta, query)
        pct_idx = round((1.0 - frac_idx) * 100, 1)
        frac_total = (1.0 - pct_part / 100.0) * frac_idx
        pct_skip = round((1.0 - frac_total) * 100, 1)
    else:
        (n_lidos, pct_skip, pct_part,
         pct_idx, tipo_idx) = estimar_skipping_total(pasta, query, n_total, partition_cols)

    return {
        "lat_media":         round(np.mean(lats_ok), 2),
        "lat_std":           round(np.std(lats_ok), 2),
        "lat_min":           round(np.min(lats_ok), 2),
        "lat_max":           round(np.max(lats_ok), 2),
        "n_runs_ok":         len(lats_ok),
        "n_ficheiros_lidos": n_lidos,
        "n_ficheiros_total": n_total,
        "pct_skipping":      pct_skip,     # total (particao × indice)
        "pct_skip_particao": pct_part,     # contributo so da particao
        "pct_skip_indice":   pct_idx,      # contributo so do indice
        "tipo_indice":       tipo_idx,
        "motor_principal":   nomes[0],
        # tempos por motor (lat_cpu, lat_gpu quando aplicavel)
        **{f"lat_{nm}_ms": round(float(np.mean(lst)), 2)
           for nm, lst in lats_por_motor.items() if lst},
    }

# ═══════════════════════════════════════════════════════════════
# BENCHMARK POR DATASET
# ═══════════════════════════════════════════════════════════════

def listar_combinacoes(nome, tecnicas=None):
    """
    Variantes a medir na pasta matrix de um dataset, como tuplos
    (nome_da_combinacao, pasta, meta), ja com a numeracao atual.

    - Pastas de tecnicas RETIRADAS (QUILTS) sao sempre ignoradas.
    - Pastas com a numeracao antiga (P9_CompSort*) entram com o nome atual.
    - 'tecnicas' (lista de ids) restringe a medicao a essas tecnicas.
    """
    matrix_path = os.path.join(GOLD_PATH, nome, "matrix")
    combinacoes, ignoradas, antigas = [], [], []
    if not os.path.isdir(matrix_path):
        return combinacoes
    for d in os.scandir(matrix_path):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        if tecnica_retirada(d.name):
            ignoradas.append(d.name)
            continue
        meta = carregar_meta(d.path)
        if not meta:
            continue
        # Modo so-particionamento: manter apenas a indexacao baseline
        # (nao se aplica quando SEM_INDEXACAO, pois ja nao ha matriz P×I)
        if (SO_PARTICIONAMENTO and not SEM_INDEXACAO
                and meta.get("indexacao_id") != INDEXACAO_BASELINE):
            continue
        if tecnica_retirada(meta.get("particao_id", "")):
            ignoradas.append(d.name)
            continue
        combo_nome = nome_atual(d.name)
        if combo_nome != d.name:
            antigas.append(d.name)
        meta = {**meta,
                "particao_id": nome_atual(meta.get("particao_id", "")),
                "combinacao":  combo_nome}
        if tecnicas is not None and meta["particao_id"] not in tecnicas:
            continue
        combinacoes.append((combo_nome, d.path, meta))

    if ignoradas:
        log.warning(f"  [{nome}] {len(ignoradas)} pasta(s) de tecnicas retiradas ignorada(s): "
                    f"{', '.join(sorted(ignoradas))}")
    if antigas:
        log.warning(f"  [{nome}] {len(antigas)} pasta(s) com a numeracao antiga, medidas com o "
                    f"nome atual. Corre 'construir_matrices.py --tecnicas nenhuma' para as renomear.")
    return sorted(combinacoes)


def benchmark_dataset(nome, motores, tecnicas=None):
    queries     = queries_para_dataset(nome)
    combinacoes = listar_combinacoes(nome, tecnicas)

    if not combinacoes:
        if tecnicas is not None:
            log.error(f"  [{nome}] Sem variantes das tecnicas pedidas "
                      f"({', '.join(tecnicas)}). Corre primeiro construir_matrices.py")
        else:
            log.error(f"  [{nome}] Sem combinacoes. Corre primeiro construir_matrices.py")
        return pd.DataFrame()

    log.info(f"  [{nome}] {len(combinacoes)} combos × {len(queries)} queries × {N_RUNS} runs")

    resultados = []
    for combo_nome, pasta, meta in combinacoes:
        for q in queries:
            metricas = executar_query(pasta, q, meta, motores=motores)
            if not metricas:
                continue
            resultados.append({
                "dataset":         nome,
                "dataset_label":   DATASET_LABELS.get(nome, nome),
                "genero":          q.get("genero", ""),
                "tipo_acesso":     q.get("tipo_acesso", "skippable"),
                "perfil_latencia": q.get("perfil_latencia", "normal"),
                "combinacao":      combo_nome,
                "particao_id":     meta.get("particao_id", ""),
                "particao_desc":   meta.get("particao_desc", ""),
                "indexacao_id":    meta.get("indexacao_id", ""),
                "indexacao_desc":  meta.get("indexacao_desc", ""),
                "query_id":        q["id"],
                "query_nome":      q["nome"],
                "lat_media_ms":    metricas["lat_media"],
                "lat_std_ms":      metricas["lat_std"],
                "lat_min_ms":      metricas["lat_min"],
                "lat_max_ms":      metricas["lat_max"],
                "n_runs_ok":       metricas["n_runs_ok"],
                "ficheiros_lidos": metricas["n_ficheiros_lidos"],
                "ficheiros_total": metricas["n_ficheiros_total"],
                "pct_skipping":    metricas["pct_skipping"],
                "pct_skip_particao": metricas.get("pct_skip_particao", metricas["pct_skipping"]),
                "pct_skip_indice":   metricas.get("pct_skip_indice", 0.0),
                "tipo_indice":       metricas.get("tipo_indice", None),
                "tamanho_mb":      meta.get("tamanho_mb", 0),
                "tamanho_parquet_mb": meta.get("tamanho_parquet_mb",
                                               meta.get("tamanho_mb", 0)),
                "tamanho_indice_mb":  meta.get("tamanho_indice_mb", 0.0),
                "tempo_build_s":   meta.get("tempo_build_s", None),
                "skew_cv":         meta.get("skew_cv", None),
                "skew_max_min":    meta.get("skew_max_min", None),
                "n_particoes":     meta.get("n_ficheiros", None),
            })
            log.info(f"    {combo_nome} {q['id']}: {metricas['lat_media']:.1f}ms | "
                     f"{metricas['pct_skipping']:.0f}% skip "
                     f"(part {metricas.get('pct_skip_particao', 0):.0f}% × "
                     f"idx {metricas.get('pct_skip_indice', 0):.0f}%)")

    return pd.DataFrame(resultados)


# ═══════════════════════════════════════════════════════════════
# MEDICAO PARCIAL — juntar com os resultados anteriores
# ═══════════════════════════════════════════════════════════════

def _brutos_anteriores(nome):
    """CSV brutos ja gravados para ESTE dataset, do mais recente para o mais antigo."""
    padrao = re.compile(rf"^bruto_{re.escape(nome)}_(\d{{8}}_\d{{6}})\.csv$")
    achados = []
    for f in glob.glob(os.path.join(RESULTADOS_PATH, f"bruto_{nome}_*.csv")):
        m = padrao.match(os.path.basename(f))
        if m:
            achados.append((m.group(1), f))
    return sorted(achados, reverse=True)


def juntar_com_anteriores(df_novo, nome, tecnicas):
    """
    Junta uma medicao parcial (so as 'tecnicas') ao CSV bruto mais recente do
    mesmo dataset E do mesmo modo (o mesmo conjunto de indices: 'SemIndex' ou
    I1..I4), substituindo as linhas dessas tecnicas pelas novas.

    Devolve (df_completo, caminho_do_csv_usado) ou (None, None) se nao houver
    resultados anteriores compativeis.
    """
    modo_novo = set(df_novo["indexacao_id"].dropna().unique())
    for ts_ant, caminho in _brutos_anteriores(nome):
        try:
            ant = normalizar_tecnicas(pd.read_csv(caminho))
        except Exception as e:
            log.warning(f"    {os.path.basename(caminho)} ilegivel ({e}) — ignorado")
            continue
        if ("indexacao_id" not in ant.columns or "particao_id" not in ant.columns
                or set(ant["indexacao_id"].dropna().unique()) != modo_novo):
            continue
        if "medido_em" not in ant.columns:
            ant["medido_em"] = ts_ant
        else:
            ant["medido_em"] = ant["medido_em"].fillna(ts_ant)
        mantidas = ant[~ant["particao_id"].isin(tecnicas)]
        junto = pd.concat([mantidas, df_novo], ignore_index=True)
        junto = junto.sort_values("combinacao", kind="stable").reset_index(drop=True)

        q_ant, q_novo = set(mantidas["query_id"]), set(df_novo["query_id"])
        if mantidas.empty:
            log.warning("    o CSV anterior nao tinha outras tecnicas — fica so com as medidas agora")
        elif q_ant != q_novo:
            log.warning(f"    o catalogo de queries mudou desde a medicao anterior "
                        f"({len(q_ant)} vs {len(q_novo)} queries): as tecnicas nao foram "
                        f"todas medidas com as mesmas queries")
        return junto, caminho
    return None, None

# ═══════════════════════════════════════════════════════════════
# GRÁFICOS
# ═══════════════════════════════════════════════════════════════

def heatmap_dataset(df, nome, metrica, titulo, label_cb, cmap, ts):
    pivot = df.groupby(["particao_id", "indexacao_id"])[metrica].mean().unstack("indexacao_id").round(2)
    if pivot.empty:
        return

    fig, ax = plt.subplots(figsize=(11, 7))
    data = pivot.values.astype(float)
    vmin, vmax = np.nanmin(data), np.nanmax(data)
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = data[i, j]
            if not np.isnan(val):
                color = "white" if (val - vmin) / max(vmax - vmin, 1) > 0.6 else "black"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                        fontsize=8, color=color, fontweight="bold")

    plt.colorbar(im, ax=ax, label=label_cb)
    ax.set_title(f"{titulo}\n[{DATASET_LABELS.get(nome, nome).replace(chr(10), ' ')}]",
                 fontsize=12, fontweight="bold", pad=14)
    ax.set_xlabel("Técnica de indexação", fontsize=10)
    ax.set_ylabel("Técnica de particionamento", fontsize=10)

    # Melhor célula
    best_fn = np.nanargmin if "RdYlGn_r" in cmap else np.nanargmax
    best_i, best_j = np.unravel_index(best_fn(data), data.shape)
    ax.add_patch(plt.Rectangle((best_j - 0.5, best_i - 0.5), 1, 1,
                                fill=False, edgecolor="gold", linewidth=3))
    # Borda SOP
    sop_rows = [i for i, idx in enumerate(pivot.index) if "SOP" in idx]
    for r in sop_rows:
        ax.add_patch(plt.Rectangle((-0.5, r - 0.5), len(pivot.columns), 1,
                                   fill=False, edgecolor="white", linewidth=1.5, linestyle="--"))
    fig.tight_layout()
    sufixo = "latencia" if "RdYlGn_r" in cmap else "skipping"
    path = os.path.join(RESULTADOS_PATH, f"heatmap_{sufixo}_{nome}_{ts}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Heatmap: {path}")
    return pivot

def grafico_comparativo_datasets(todos_df, ts):
    """
    Gráfico comparativo: para cada técnica de particionamento,
    mostra a latência média nos 5 datasets lado a lado.
    """
    particoes = sorted(todos_df["particao_id"].unique())
    datasets  = DATASETS
    n_p       = len(particoes)
    n_d       = len(datasets)
    x         = np.arange(n_p)
    width     = 0.15
    cores     = ["#1E2761", "#D97706", "#DC2626", "#0F766E", "#7C3AED"]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    for ax, metrica, titulo, ylabel in [
        (axes[0], "lat_media_ms",  "Latência média por técnica e dataset", "Latência média (ms)"),
        (axes[1], "pct_skipping",  "Data skipping por técnica e dataset",  "Data skipping médio (%)"),
    ]:
        # Filtrar conforme a metrica: latencia→normais, skipping→skippable
        if metrica == "lat_media_ms":
            base_df = todos_df[todos_df["perfil_latencia"] == "normal"]
        else:
            base_df = todos_df[todos_df["tipo_acesso"] == "skippable"]
        for i, (nome, cor) in enumerate(zip(datasets, cores)):
            df_d = base_df[base_df["dataset"] == nome]
            if df_d.empty:
                continue
            vals = [
                df_d[df_d["particao_id"] == p][metrica].mean()
                if not df_d[df_d["particao_id"] == p].empty else 0
                for p in particoes
            ]
            offset = (i - n_d / 2 + 0.5) * width
            ax.bar(x + offset, vals, width,
                   label=DATASET_LABELS.get(nome, nome).replace("\n", " "),
                   color=cor, alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels(particoes, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(titulo, fontsize=12, fontweight="bold")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = os.path.join(RESULTADOS_PATH, f"comparativo_datasets_{ts}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Gráfico comparativo: {path}")

def tabela_comparativa(todos_df, ts):
    """
    Tabela final por dataset, separando:
      - skipping: media so sobre queries SKIPPABLE (exclui full-scan que
        diluem com 0% por natureza)
      - latencia: media sobre queries NORMAIS (exclui janela/ordenacao
        pesadas) + coluna separada para as pesadas
    """
    linhas = []
    for nome in list(dict.fromkeys(todos_df["dataset"])):
        df_d = todos_df[todos_df["dataset"] == nome]
        if df_d.empty:
            continue

        # Subconjuntos
        df_skip = df_d[df_d["tipo_acesso"] == "skippable"]
        df_norm = df_d[df_d["perfil_latencia"] == "normal"]
        df_pesada = df_d[df_d["perfil_latencia"] == "pesada"]

        # Melhor latencia (queries normais)
        rank_lat = df_norm.groupby(["particao_id", "indexacao_id"])["lat_media_ms"].mean()
        melhor_lat = rank_lat.idxmin()
        lat_val = rank_lat[melhor_lat]

        # Melhor skipping (queries skippable)
        if not df_skip.empty:
            rank_skip = df_skip.groupby(["particao_id", "indexacao_id"])["pct_skipping"].mean()
            melhor_skip = rank_skip.idxmax()
            skip_val = rank_skip[melhor_skip]
        else:
            melhor_skip, skip_val = ("-", "-"), 0.0

        linhas.append({
            "Dataset":                  DATASET_LABELS.get(nome, nome).replace("\n", " "),
            "Melhor latencia (normal)": f"{melhor_lat[0]}+{melhor_lat[1]}",
            "Lat. min (ms)":            round(lat_val, 2),
            "Maior skipping":           f"{melhor_skip[0]}+{melhor_skip[1]}",
            "Skip max (%)":             round(skip_val, 1) if skip_val != "-" else "-",
            "Lat. media normal (ms)":   round(df_norm["lat_media_ms"].mean(), 2),
            "Lat. media pesada (ms)":   round(df_pesada["lat_media_ms"].mean(), 2) if not df_pesada.empty else "-",
            "Skip medio skippable (%)": round(df_skip["pct_skipping"].mean(), 1) if not df_skip.empty else "-",
        })

    df_tab = pd.DataFrame(linhas)
    path_csv = os.path.join(RESULTADOS_PATH, f"tabela_comparativa_{ts}.csv")
    df_tab.to_csv(path_csv, index=False, encoding="utf-8")
    log.info(f"\n  Tabela comparativa: {path_csv}")

    log.info("\n" + "=" * 70)
    log.info("  TABELA COMPARATIVA FINAL")
    log.info("=" * 70)
    log.info(df_tab.to_string(index=False))
    return df_tab

# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None,
                        help="Sobrepoe a config: all | normal | bt_g1 | ...")
    parser.add_argument("--motor", default=None,
                        help="Sobrepoe a config: cpu | gpu | auto")
    parser.add_argument("--tecnicas", default=None,
                        help="Medir so estas tecnicas de particionamento, separadas por "
                             "virgula (ex.: P5_Zorder,P6_Hilbert ou P5,P6). O resultado e "
                             "junto ao CSV bruto mais recente do mesmo dataset e modo.")
    args = parser.parse_args()

    # --tecnicas tem prioridade; sem ele, usa a variavel de ambiente DL_TECNICAS
    tecnicas = resolver_tecnicas(args.tecnicas or os.environ.get("DL_TECNICAS") or None)

    # Datasets: argumento da linha de comando tem prioridade sobre a config
    if args.dataset == "all":
        lista_datasets = list(DATASETS)
    elif args.dataset:
        lista_datasets = [args.dataset]
    else:
        lista_datasets = datasets_a_processar()   # da config

    # Motor(es) de execucao
    if args.motor:
        motor_nome = args.motor if args.motor != "auto" else motor_efetivo()
    else:
        motor_nome = motor_efetivo()

    motores = {}
    if COMPARAR_CPU_GPU:
        # Corre CPU e GPU lado a lado (resultado adicional da tese)
        motores["cpu"] = criar_motor("cpu")
        try:
            motores["gpu"] = criar_motor("gpu")
        except RuntimeError as e:
            log.warning(f"GPU indisponivel para comparacao: {e}")
    else:
        motores[motor_nome] = criar_motor(motor_nome)

    motores_desc = ", ".join(f"{m.nome} ({m.descricao})" for m in motores.values())

    print("=" * 60)
    print(f"  Benchmark completo — {len(lista_datasets)} dataset(s)")
    print(f"  Motor(es): {motores_desc}")
    print(f"  {N_RUNS} runs por query por combinacao")
    if tecnicas is not None:
        print(f"  Medicao PARCIAL: {', '.join(tecnicas)}")
    print("=" * 60)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    todos_dfs = []

    for nome in lista_datasets:
        log.info(f"\n{'='*50}")
        log.info(f"  DATASET: {nome.upper()}")
        log.info(f"{'='*50}")

        df = benchmark_dataset(nome, motores, tecnicas)
        if df.empty:
            continue
        df["medido_em"] = ts

        # Medicao parcial: juntar aos resultados anteriores do mesmo modo,
        # para o CSV gravado ficar com todas as tecnicas.
        if tecnicas is not None:
            junto, origem = juntar_com_anteriores(df, nome, tecnicas)
            if junto is None:
                path_parcial = os.path.join(RESULTADOS_PATH, f"parcial_{nome}_{ts}.csv")
                df.to_csv(path_parcial, index=False, encoding="utf-8")
                log.warning(f"  [{nome}] Sem CSV anterior do mesmo modo para juntar. "
                            f"Resultado parcial gravado em {path_parcial}")
                log.warning("           (nao e usado pelo scoring nem pelas visualizacoes; "
                            "corre o benchmark sem --tecnicas para obter um CSV completo)")
                continue
            log.info(f"  [{nome}] {len(df)} linhas novas juntas a "
                     f"{os.path.basename(origem)} -> {len(junto)} linhas")
            df = junto

        em_falta = [t for t in ORDEM_TECNICAS if t not in set(df["particao_id"])]
        if em_falta:
            log.warning(f"  [{nome}] ATENCAO: o CSV fica sem {', '.join(em_falta)}")

        todos_dfs.append(df)

        # Guardar CSV por dataset
        path_csv = os.path.join(RESULTADOS_PATH, f"bruto_{nome}_{ts}.csv")
        df.to_csv(path_csv, index=False, encoding="utf-8")

        # Heatmaps por dataset
        # Latencia: so queries NORMAIS (exclui janela/ordenacao pesadas)
        df_norm = df[df["perfil_latencia"] == "normal"]
        heatmap_dataset(df_norm, nome, "lat_media_ms",
                        "Latência média P×I (ms) — queries normais",
                        "ms", "RdYlGn_r", ts)
        # Skipping: so queries SKIPPABLE (exclui full-scan que diluem com 0%)
        df_skip = df[df["tipo_acesso"] == "skippable"]
        heatmap_dataset(df_skip, nome, "pct_skipping",
                        "Data skipping P×I (%) — queries skippable",
                        "%", "RdYlGn", ts)

        # Pivot skipping por genero (particao × genero) — so skippable
        pv_gen = (df_skip.groupby(["particao_id", "genero"])["pct_skipping"]
                    .mean().unstack("genero").round(1))
        pv_gen.to_csv(os.path.join(
            RESULTADOS_PATH, f"pivot_skipping_genero_{nome}_{ts}.csv"))

        # Latencia das queries PESADAS reportada em separado
        df_pesada = df[df["perfil_latencia"] == "pesada"]
        if not df_pesada.empty:
            pv_pesada = (df_pesada.groupby(["particao_id", "indexacao_id"])["lat_media_ms"]
                         .mean().unstack("indexacao_id").round(1))
            pv_pesada.to_csv(os.path.join(
                RESULTADOS_PATH, f"latencia_pesada_{nome}_{ts}.csv"))

    if not todos_dfs:
        log.error("Sem resultados.")
        sys.exit(1)

    # Consolidar todos os datasets
    todos_df = pd.concat(todos_dfs, ignore_index=True)
    path_all = os.path.join(RESULTADOS_PATH, f"bruto_completo_{ts}.csv")
    todos_df.to_csv(path_all, index=False, encoding="utf-8")
    log.info(f"\n  CSV completo: {path_all}")

    # Gráficos e tabela comparativos
    if len(todos_dfs) > 1:
        grafico_comparativo_datasets(todos_df, ts)

    tabela_comparativa(todos_df, ts)

    print(f"\n  [DONE] Resultados em: {RESULTADOS_PATH}")
    print(f"  Ficheiros:")
    print(f"    bruto_{{dataset}}_{ts}.csv  (um por dataset)")
    print(f"    heatmap_latencia_{{dataset}}_{ts}.png")
    print(f"    heatmap_skipping_{{dataset}}_{ts}.png")
    if len(todos_dfs) > 1:
        print(f"    comparativo_datasets_{ts}.png")
    print(f"    tabela_comparativa_{ts}.csv")
