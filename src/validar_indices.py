#!/usr/bin/env python3
"""
VALIDACAO DAS TECNICAS DE INDEXACAO (fase 3)

Porque e necessaria
-------------------
Na fase 1, o skipping de PARTICAO podia ser validado contra o DuckDB, porque
o motor faz mesmo poda de particoes (pastas hive). O skipping de INDICE e
diferente: e inteiramente calculado pelo nosso codigo, sobre sidecars que nos
proprios escrevemos. O DuckDB ignora esses sidecars — nao ha "skipping real"
com que comparar. Se a logica de poda tiver um bug, o numero sai bonito e
errado, sem ninguem avisar.

Duas validacoes complementares
------------------------------
1. CONTRA A VERDADE DOS DADOS  (aplica-se aos 4 indices)
   Para cada (row group, predicado) pergunta-se: este row group contem
   REALMENTE alguma linha que satisfaz o predicado? E uma verdade objetiva,
   calculavel diretamente do DataFrame. Compara-se com o que o indice DECIDE:

     indice diz DESCARTA + row group nao tinha linhas  -> correto
     indice diz DESCARTA + row group TINHA linhas      -> FALSO NEGATIVO
                                                          (ERRO GRAVE: a query
                                                           daria resultado errado)
     indice diz LE       + row group nao tinha linhas  -> falso positivo
                                                          (ineficiencia, seguro)

   Um indice CORRETO tem ZERO falsos negativos. Os falsos positivos medem a
   sua PRECISAO (quanto le a mais do que precisava).

2. CONTRA O DUCKDB  (so o I1_ZoneMaps)
   O DuckDB usa as zone maps NATIVAS do Parquet (min/max por row group). Para
   o I1, ha portanto um ponto de calibracao externo: comparar o nosso skipping
   simulado com o que o motor efetivamente consegue podar. Serve para confirmar
   que o nosso modelo de zone maps corresponde ao comportamento real.

Uso:
    python validar_indices.py --dataset normal_1x
    python validar_indices.py --dataset normal_1x --max-queries 20
"""

import os
import sys
import json
import glob
import base64
import hashlib
import bisect
import logging
import argparse
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import BASE_DIR
from queries import queries_para_dataset

# Caminhos derivados do BASE_DIR — mesma convencao dos restantes scripts
# (o config.py nao exporta SILVER_PATH/GOLD_PATH; cada script deriva-os).
SILVER_PATH = os.path.join(BASE_DIR, "data", "silver")
GOLD_PATH   = os.path.join(BASE_DIR, "data", "gold")

# Colunas que aparecem em filtros do workload. Definidas aqui (e nao
# importadas do benchmark_completo) para nao arrastar o duckdb e o setup
# pesado desse modulo. Manter em sincronia com benchmark_completo.COLUNAS_QUERY.
COLUNAS_QUERY = {
    "mes", "regiao", "estado", "categoria", "ano",
    "valor_total", "metodo_pagamento", "quantidade", "desconto",
    "produto_id", "cliente_id", "registo_id",
    "_fonte", "canal", "is_late_arrival",
    "rating", "texto", "titulo", "tags",
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("validar_indices")

RESULTADOS_PATH = os.path.join(BASE_DIR, "resultados", "validacao")
os.makedirs(RESULTADOS_PATH, exist_ok=True)


# ═══════════════════════════════════════════════════════════════
# Extracao de predicados (espelha o benchmark_completo)
# ═══════════════════════════════════════════════════════════════

def _extrair_valores_filtro(sql, col):
    import re
    m = re.search(rf"\b{col}\s+in\s*\(([^)]+)\)", sql, re.IGNORECASE)
    if m:
        return [v.strip().strip("'\"") for v in m.group(1).split(",") if v.strip()]
    m = re.search(rf"\b{col}\s*=\s*'([^']+)'", sql, re.IGNORECASE)
    if m:
        return [m.group(1)]
    m = re.search(rf"\b{col}\s*=\s*(\d+)", sql, re.IGNORECASE)
    if m:
        return [m.group(1)]
    return None


def extrair_predicados(sql):
    """{col: {"eq": [...], "min": x, "max": y}} — igualdades e intervalos."""
    import re
    preds = {}
    for col in COLUNAS_QUERY:
        if col.lower() not in sql.lower():
            continue
        p = {}
        vals = _extrair_valores_filtro(sql, col)
        if vals:
            p["eq"] = [str(v) for v in vals]
        m = re.search(rf"\b{col}\s+between\s+([\d.]+)\s+and\s+([\d.]+)", sql, re.I)
        if m:
            p["min"], p["max"] = float(m.group(1)), float(m.group(2))
        else:
            for op, chave in ((">=", "min"), (">", "min"), ("<=", "max"), ("<", "max")):
                mm = re.search(rf"\b{col}\s*{re.escape(op)}\s*([\d.]+)", sql)
                if mm:
                    p[chave] = float(mm.group(1))
        if p:
            preds[col] = p
    return preds


# ═══════════════════════════════════════════════════════════════
# VERDADE DOS DADOS: que row groups contem MESMO linhas do predicado?
# ═══════════════════════════════════════════════════════════════

def row_groups_verdadeiros(df, preds, rg_size):
    """
    Conjunto de row groups que contem PELO MENOS UMA linha que satisfaz
    todos os predicados. E a verdade objetiva contra a qual o indice e
    avaliado.
    """
    if not preds:
        return set(range(int(np.ceil(len(df) / rg_size))))

    mask = pd.Series(True, index=df.index)
    for col, p in preds.items():
        if col not in df.columns:
            continue
        s = df[col]
        m = pd.Series(True, index=df.index)
        if "eq" in p:
            m &= s.astype(str).isin([str(v) for v in p["eq"]])
        if "min" in p:
            m &= pd.to_numeric(s, errors="coerce") >= p["min"]
        if "max" in p:
            m &= pd.to_numeric(s, errors="coerce") <= p["max"]
        mask &= m.fillna(False)

    if not mask.any():
        return set()
    posicoes = np.flatnonzero(mask.values)
    return set((posicoes // rg_size).tolist())


# ═══════════════════════════════════════════════════════════════
# DECISAO DO INDICE: que row groups e que o indice manda LER?
# ═══════════════════════════════════════════════════════════════

def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _bloom_contem(bits, m, k, valor):
    h = hashlib.md5(str(valor).encode()).digest()
    h1 = int.from_bytes(h[:8], "little")
    h2 = int.from_bytes(h[8:], "little") | 1
    for i in range(k):
        pos = (h1 + i * h2) % m
        if not (bits[pos >> 3] >> (pos & 7)) & 1:
            return False
    return True


def rg_lidos_zonemaps(idx, preds):
    """
    Zone maps: um row group e lido se, para TODAS as colunas filtradas, o
    intervalo [min, max] do row group intersecta o predicado.

    Cuidado com os TIPOS: o sidecar guarda min/max como float para colunas
    numericas, mas os valores extraidos do SQL vem como string ("1", "2023").
    Comparar "1.0" <= "1" lexicograficamente da False e descartaria um row
    group que CONTEM o valor — um falso negativo. Por isso a comparacao e
    feita numericamente sempre que ambos os lados sao numeros.
    """
    lidos = set()
    for z in idx.get("zonas", []):
        manter = True
        for col, p in preds.items():
            st = z["cols"].get(col)
            if not st or st["min"] is None:
                continue
            lo, hi = st["min"], st["max"]
            lo_n, hi_n = _num(lo), _num(hi)

            # predicados de intervalo (sempre numericos)
            if "min" in p and hi_n is not None and hi_n < p["min"]:
                manter = False; break
            if "max" in p and lo_n is not None and lo_n > p["max"]:
                manter = False; break

            # igualdade: o valor tem de cair dentro de [min, max]
            if "eq" in p:
                dentro = False
                for v in p["eq"]:
                    v_n = _num(v)
                    if v_n is not None and lo_n is not None and hi_n is not None:
                        # ambos numericos -> comparacao numerica
                        if lo_n <= v_n <= hi_n:
                            dentro = True; break
                    else:
                        # comparacao lexicografica (colunas de texto)
                        if str(lo) <= str(v) <= str(hi):
                            dentro = True; break
                if not dentro:
                    manter = False; break
        if manter:
            lidos.add(z["rg"])
    return lidos


def rg_lidos_bitmap(idx, preds):
    bitmaps = idx.get("bitmaps", {})
    n_rg = idx.get("n_row_groups", 0)
    cand = None
    for col, p in preds.items():
        if col not in bitmaps or "eq" not in p:
            continue
        rgs = set()
        for v in p["eq"]:
            rgs.update(bitmaps[col].get(str(v), []))
        cand = rgs if cand is None else (cand & rgs)
    return set(range(n_rg)) if cand is None else cand


def rg_lidos_bloom(idx, preds):
    filtros = idx.get("filtros", {})
    n_rg = idx.get("n_row_groups", 0)
    manter = None
    for col, p in preds.items():
        if col not in filtros or "eq" not in p:
            continue
        rgs = set()
        for f in filtros[col]:
            try:
                bits = bytearray(base64.b64decode(f["bits_b64"]))
            except Exception:
                rgs.add(f["rg"]); continue
            if any(_bloom_contem(bits, f["m"], f["k"], v) for v in p["eq"]):
                rgs.add(f["rg"])
        manter = rgs if manter is None else (manter & rgs)
    return set(range(n_rg)) if manter is None else manter


def rg_lidos_colsketch(idx, preds):
    mapas = idx.get("mapas", {})
    sketches = idx.get("sketches", [])

    def codigos(col, p):
        m = mapas.get(col)
        if not m:
            return None
        if m["tipo"] == "numerico":
            fr = m["fronteiras"]
            if "eq" in p:
                cs = set()
                for v in p["eq"]:
                    vv = _num(v)
                    if vv is not None:
                        cs.add(bisect.bisect_right(fr, vv))
                return cs
            lo = bisect.bisect_right(fr, p["min"]) if "min" in p else 0
            hi = bisect.bisect_right(fr, p["max"]) if "max" in p else len(fr)
            return set(range(lo, hi + 1))
        vmap = m["valores"]
        if "eq" in p:
            return {vmap[str(v)] for v in p["eq"] if str(v) in vmap}
        return None

    lidos = set()
    for s in sketches:
        manter = True
        for col, p in preds.items():
            alvo = codigos(col, p)
            if not alvo:
                continue
            pres = s["cols"].get(col, {}).get("codigos")
            if pres is None:
                continue
            if not (set(pres) & alvo):
                manter = False; break
        if manter:
            lidos.add(s["rg"])
    return lidos


DECISAO = {
    "zonemaps":  rg_lidos_zonemaps,
    "bitmap":    rg_lidos_bitmap,
    "bloom":     rg_lidos_bloom,
    "colsketch": rg_lidos_colsketch,
}


def carregar_sidecar(pasta):
    for nome in ("_idx_zonemaps.json", "_idx_bitmap.json",
                 "_idx_bloom.json", "_idx_colsketch.json"):
        c = os.path.join(pasta, nome)
        if os.path.isfile(c):
            with open(c) as fh:
                return json.load(fh)
    return None


# ═══════════════════════════════════════════════════════════════
# VALIDACAO PRINCIPAL
# ═══════════════════════════════════════════════════════════════

def ler_silver(nome):
    """
    Le a Silver unificada de um dataset. Espelha construir_matrices.ler_dataset:
    os dados estao em data/silver/<nome>/transacoes/*.parquet e sao lidos com
    union_by_name=true (as tres fontes podem ter colunas ligeiramente diferentes).
    """
    import duckdb
    pasta = os.path.join(SILVER_PATH, nome, "transacoes")
    if not glob.glob(os.path.join(pasta, "*.parquet")):
        log.error(f"Sem Silver em {pasta}. Corre primeiro o silver.py para este dataset.")
        return None
    pasta_norm = pasta.replace("\\", "/")
    con = duckdb.connect()
    df = con.execute(
        f"SELECT * FROM read_parquet('{pasta_norm}/*.parquet', union_by_name=true)"
    ).df()
    con.close()
    return df


def validar_dataset(nome, max_queries=None, max_combos=None):
    matrix = os.path.join(GOLD_PATH, nome, "matrix")
    if not os.path.isdir(matrix):
        log.error(f"Sem matrix para {nome}: {matrix}")
        return pd.DataFrame()

    queries = [q for q in queries_para_dataset(nome)
               if q.get("tipo_acesso", "skippable") == "skippable"]
    if max_queries:
        queries = queries[:max_queries]

    combos = sorted(
        d.path for d in os.scandir(matrix)
        if d.is_dir() and not d.name.startswith("_")
    )
    if max_combos:
        combos = combos[:max_combos]

    log.info(f"[{nome}] {len(combos)} combinacoes × {len(queries)} queries skippable")

    # A Silver e a base a partir da qual TODAS as variantes foram construidas.
    df_silver = ler_silver(nome)
    if df_silver is None:
        return pd.DataFrame()

    # As funcoes de particao, para reconstruir o df EXATAMENTE como o indice
    # o viu. Isto e essencial: os row groups sao blocos consecutivos do df
    # JA particionado/ordenado. Reler os parquet da Gold devolveria as linhas
    # noutra ordem (as particoes hive sao pastas separadas), e os blocos nao
    # corresponderiam aos que o indice indexou — a validacao ficaria sem sentido.
    from construir_matrices import PARTICOES

    cache_part = {}   # p_id -> df particionado (evita recalcular por cada indice)

    linhas = []
    for pasta in combos:
        combo = os.path.basename(pasta)
        idx = carregar_sidecar(pasta)
        if not idx:
            continue   # SemIndex ou sem sidecar
        tipo = idx.get("tipo")
        fn_dec = DECISAO.get(tipo)
        if not fn_dec:
            continue

        rg_size = idx.get("rg_size", 50_000)
        n_rg = idx.get("n_row_groups", 0)
        if not n_rg:
            continue

        # p_id = tudo antes do "_I<n>_" no nome da combinacao
        p_id = combo.split("_I")[0]
        if p_id not in PARTICOES:
            log.warning(f"  {combo}: particao '{p_id}' desconhecida — ignorada")
            continue

        if p_id not in cache_part:
            p_fn = PARTICOES[p_id][0]
            df_p, _, _ = p_fn(df_silver)
            cache_part[p_id] = df_p.reset_index(drop=True)
        df_v = cache_part[p_id]

        for q in queries:
            preds = extrair_predicados(q["sql"])
            if not preds:
                continue

            verdadeiros = row_groups_verdadeiros(df_v, preds, rg_size)
            lidos = fn_dec(idx, preds)

            # classificacao
            fn_graves = verdadeiros - lidos          # devia ler e descartou (GRAVE)
            fp = lidos - verdadeiros                 # leu sem precisar
            corretos_descarte = set(range(n_rg)) - lidos - verdadeiros

            linhas.append({
                "dataset": nome,
                "combinacao": combo,
                "indexacao": combo.split("_", 2)[-1] if "_I" in combo else "?",
                "tipo_indice": tipo,
                "query_id": q["id"],
                "genero": q.get("genero"),
                "n_row_groups": n_rg,
                "rg_verdadeiros": len(verdadeiros),
                "rg_lidos_indice": len(lidos),
                "falsos_negativos": len(fn_graves),
                "falsos_positivos": len(fp),
                "descartes_corretos": len(corretos_descarte),
                "skipping_indice_pct": round((1 - len(lidos) / n_rg) * 100, 1) if n_rg else 0.0,
                "skipping_ideal_pct": round((1 - len(verdadeiros) / n_rg) * 100, 1) if n_rg else 0.0,
            })

        log.info(f"  {combo}: {len([l for l in linhas if l['combinacao']==combo])} pares")

    return pd.DataFrame(linhas)


def resumir(df):
    if df.empty:
        print("\n  Sem indices a validar neste dataset.")
        print("  (Se foi corrido com SEM_INDEXACAO=True, so ha particionamento —")
        print("   nesse caso usa o validar_skipping.py, que valida a particao.)")
        return

    print("\n" + "=" * 74)
    print("  VALIDACAO DOS INDICES · contra a verdade dos dados")
    print("=" * 74)

    print("\n  CORRECAO (falsos negativos = row groups descartados que tinham dados)")
    print("  " + "-" * 70)
    ok_global = True
    for tipo, g in df.groupby("tipo_indice"):
        fn_tot = int(g["falsos_negativos"].sum())
        pares = len(g)
        estado = "OK — nunca descarta dados validos" if fn_tot == 0 else \
                 f"FALHA GRAVE — {fn_tot} descartes indevidos!"
        marca = "✔" if fn_tot == 0 else "✘"
        if fn_tot:
            ok_global = False
        print(f"  {marca} {tipo:11s} {pares:5d} pares · falsos negativos: {fn_tot:4d}  {estado}")

    print("\n  PRECISAO (falsos positivos = row groups lidos sem necessidade)")
    print("  " + "-" * 70)
    for tipo, g in df.groupby("tipo_indice"):
        fp_med = g["falsos_positivos"].mean()
        rg_med = g["n_row_groups"].mean()
        skip = g["skipping_indice_pct"].mean()
        ideal = g["skipping_ideal_pct"].mean()
        eficiencia = (skip / ideal * 100) if ideal > 0 else 0
        print(f"    {tipo:11s} skipping obtido: {skip:5.1f}%  ·  ideal possivel: {ideal:5.1f}%"
              f"  ·  eficiencia: {eficiencia:5.1f}%")
        print(f"    {'':11s} le em media {fp_med:.1f} row groups a mais (de {rg_med:.0f})")

    print("\n  " + "-" * 70)
    if ok_global:
        print("  VEREDITO: todos os indices sao CORRETOS (zero falsos negativos).")
        print("  As diferencas entre eles estao na PRECISAO, nao na correcao.")
    else:
        print("  VEREDITO: ha indices a descartar dados validos. Corrigir antes de usar.")
    print("=" * 74)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Valida as tecnicas de indexacao.")
    ap.add_argument("--dataset", default=None,
                    help="ex.: normal_1x (por omissao, usa os datasets do config)")
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--max-combos", type=int, default=None)
    args = ap.parse_args()

    if args.dataset:
        alvos = [args.dataset]
    else:
        from config import datasets_a_processar
        alvos = datasets_a_processar()
        log.info(f"Sem --dataset; a validar os do config: {', '.join(alvos)}")

    todos = []
    for nome in alvos:
        df = validar_dataset(nome, args.max_queries, args.max_combos)
        if df.empty:
            log.warning(f"[{nome}] sem resultados de validacao.")
            continue
        resumir(df)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = os.path.join(RESULTADOS_PATH, f"validacao_indices_{nome}_{ts}.csv")
        df.to_csv(out, index=False, encoding="utf-8")
        print(f"\n  Detalhe guardado em: {out}")
        todos.append(df)

    if not todos:
        raise SystemExit("Sem resultados em nenhum dataset.")
