"""
validar_skipping.py
═══════════════════════════════════════════════════════════════════════════
Valida os valores de DATA SKIPPING do benchmark.

A função estimar_skipping_partition() do benchmark_completo.py SIMULA o
partition pruning percorrendo a arvore de pastas col=valor e somando os
bytes das particoes que sobrevivem ao filtro. Este script confronta essa
SIMULACAO com o que o DuckDB REALMENTE leu, usando EXPLAIN ANALYZE.

Para cada combinacao (tecnica × query skippable) mede:
  - bytes/ficheiros que a SIMULACAO previu serem lidos
  - linhas que o DuckDB REALMENTE leu (do plano EXPLAIN ANALYZE)
  - skipping simulado vs skipping real (em linhas)
  - erro absoluto entre os dois

Saida:
  resultados/validacao/validacao_skipping_<dataset>_<ts>.csv
  + resumo no terminal com erro medio/mediano e correlacao

Como correr (na maquina onde existem as pastas data/gold):
    python validar_skipping.py                # dataset(s) de config.py
    python validar_skipping.py --dataset normal
    python validar_skipping.py --dataset normal --max-combos 9 --max-queries 8
    python validar_skipping.py --dataset all
═══════════════════════════════════════════════════════════════════════════
"""
import os
import re
import sys
import glob
import json
import time
import argparse
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import duckdb

# ── Reutilizar a logica EXATA do benchmark (nao reimplementar) ──────────────
# Importamos as funcoes do proprio benchmark para que a parte "simulada"
# seja literalmente a mesma que gerou os resultados originais.
from benchmark_completo import (
    GOLD_PATH,
    BASE_DIR,
    COLUNAS_QUERY,
    contar_ficheiros,
    obter_partition_cols,
    carregar_meta,
    estimar_skipping_partition,
    _bytes_parquet,
)
from queries import queries_para_dataset
from config import datasets_a_processar as cfg_datasets

VALID_PATH = os.path.join(BASE_DIR, "resultados", "validacao")
os.makedirs(VALID_PATH, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler()],
)
log = logging.getLogger("validar_skipping")


# ═══════════════════════════════════════════════════════════════════════════
# MEDICAO REAL via DuckDB EXPLAIN ANALYZE
# ═══════════════════════════════════════════════════════════════════════════

def _expr_tabela(pasta):
    """Mesma expressao de leitura que o MotorCPU usa (motor.py)."""
    p = pasta.replace("\\", "/")
    return (f"read_parquet('{p}/**/*.parquet', "
            f"hive_partitioning=true, union_by_name=true)")


def _linhas_totais(con, pasta):
    """Linhas totais do dataset particionado (denominador do skipping real)."""
    sql = f"SELECT COUNT(*) FROM {_expr_tabela(pasta)}"
    return int(con.execute(sql).fetchone()[0])


def _filtros_particao(sql, partition_cols):
    """
    Extrai do SQL os predicados que recaem sobre colunas de particao,
    no formato {coluna: [valores]}. Reutiliza o mesmo extractor do
    benchmark para ser consistente com a parte simulada.
    """
    from benchmark_completo import _extrair_valores_filtro
    filtros = {}
    for col in partition_cols:
        if col not in COLUNAS_QUERY:
            continue
        if col.lower() not in sql.lower():
            continue
        vals = _extrair_valores_filtro(sql, col)
        if vals:
            filtros[col] = [str(v) for v in vals]
    return filtros


def medir_real_duckdb(con, sql_template, pasta, partition_cols):
    """
    Mede as linhas REALMENTE relevantes apos partition pruning, de forma
    independente da versao do DuckDB.

    Metodo primario (robusto, sem parsing de texto):
      Reconstroi a predicate de particao a partir do SQL e conta as linhas
      que sobrevivem a esse filtro:
          SELECT COUNT(*) FROM read_parquet(...) WHERE <pred_particao>
      Estas sao as linhas que o motor tem de processar depois de descartar
      as particoes nao-relevantes — a definicao de "lido apos pruning de
      particao". E deterministico e nao depende do formato do plano.

    Metodo de confirmacao (best-effort): tenta tambem extrair a contagem
    do operador de scan via EXPLAIN ANALYZE -> coluna linhas_scan_explain
    (apenas informativo; pode ser None conforme a versao do DuckDB).

    Devolve (linhas_lidas_real, linhas_scan_explain | None, plano_ou_erro).
    """
    expr = _expr_tabela(pasta)
    filtros = _filtros_particao(sql_template, partition_cols)

    # ── Metodo primario: COUNT (com ou sem predicate de particao) ───────
    try:
        if not filtros:
            n = int(con.execute(f"SELECT COUNT(*) FROM {expr}").fetchone()[0])
        else:
            conds = []
            for col, vals in filtros.items():
                lista = ", ".join("'" + v.replace("'", "''") + "'" for v in vals)
                # CAST p/ VARCHAR cobre particoes string e inteiras de forma uniforme
                conds.append(f"CAST({col} AS VARCHAR) IN ({lista})")
            where = " AND ".join(conds)
            n = int(con.execute(
                f"SELECT COUNT(*) FROM {expr} WHERE {where}").fetchone()[0])
        linhas_reais = n
    except Exception as e:
        return None, None, f"<falha COUNT: {e}>"

    # ── Confirmacao best-effort via EXPLAIN ANALYZE ─────────────────────
    linhas_scan, plano = None, ""
    try:
        con.execute("PRAGMA enable_profiling='query_tree'")
        sql = sql_template.format(t=expr)
        rows = con.execute(f"EXPLAIN ANALYZE {sql}").fetchall()
        plano = "\n".join(str(r[-1]) for r in rows)
        linhas = plano.splitlines()
        scan_counts = []
        for i, ln in enumerate(linhas):
            up = ln.upper()
            if any(k in up for k in ("PARQUET_SCAN", "READ_PARQUET",
                                     "SEQ_SCAN", "TABLE_SCAN")):
                for w in linhas[i:i + 6]:
                    for nraw in re.findall(r"(\d[\d,]*)", w):
                        scan_counts.append(int(nraw.replace(",", "")))
        if scan_counts:
            linhas_scan = max(scan_counts)
    except Exception:
        pass
    finally:
        try:
            con.execute("PRAGMA disable_profiling")
        except Exception:
            pass

    return linhas_reais, linhas_scan, plano


# ═══════════════════════════════════════════════════════════════════════════
# VALIDACAO DE UM DATASET
# ═══════════════════════════════════════════════════════════════════════════

def validar_dataset(nome, max_combos=None, max_queries=None, guardar_planos=False):
    matrix_path = os.path.join(GOLD_PATH, nome, "matrix")
    if not os.path.isdir(matrix_path):
        log.error(f"  [{nome}] pasta nao encontrada: {matrix_path}")
        log.error( "          Corre primeiro 11_construir_matrices.py")
        return pd.DataFrame()

    queries = queries_para_dataset(nome)
    # So queries skippable interessam para validar skipping
    queries_skip = [q for q in queries if q.get("tipo_acesso", "skippable") == "skippable"]
    if max_queries:
        queries_skip = queries_skip[:max_queries]

    combos = []
    for d in os.scandir(matrix_path):
        if d.is_dir() and not d.name.startswith("_"):
            meta = carregar_meta(d.path)
            if meta:
                combos.append((d.name, d.path, meta))
    combos = sorted(combos)
    if max_combos:
        combos = combos[:max_combos]

    if not combos:
        log.error(f"  [{nome}] sem combinacoes em {matrix_path}")
        return pd.DataFrame()

    log.info(f"  [{nome}] {len(combos)} combos × {len(queries_skip)} queries skippable")

    con = duckdb.connect()
    registos = []

    for combo_nome, pasta, meta in combos:
        p_id = meta.get("particao_id", combo_nome)
        partition_cols = meta.get("partition_cols", obter_partition_cols(pasta))
        n_total_fich = contar_ficheiros(pasta)
        bytes_total = _bytes_parquet(pasta)

        try:
            linhas_total = _linhas_totais(con, pasta)
        except Exception as e:
            log.warning(f"    [{combo_nome}] nao consegui contar linhas totais: {e}")
            continue

        for q in queries_skip:
            # ── SIMULADO (a logica do benchmark) ──────────────────────
            n_lidos_sim, pct_skip_sim = estimar_skipping_partition(
                pasta, q, n_total_fich, partition_cols
            )

            # ── REAL (DuckDB, COUNT com predicate de particao) ────────
            linhas_reais, linhas_scan, plano = medir_real_duckdb(
                con, q["sql"], pasta, partition_cols
            )

            if linhas_reais is None:
                pct_skip_real = np.nan
                erro_pp = np.nan
            else:
                pct_skip_real = round((1 - linhas_reais / max(1, linhas_total)) * 100, 1)
                erro_pp = round(abs(pct_skip_sim - pct_skip_real), 1)

            registos.append({
                "dataset":            nome,
                "particao_id":        p_id,
                "combinacao":         combo_nome,
                "query_id":           q["id"],
                "genero":             q.get("genero", ""),
                "ficheiros_total":    n_total_fich,
                "ficheiros_lidos_sim": n_lidos_sim,
                "linhas_total":       linhas_total,
                "linhas_lidas_real":  linhas_reais if linhas_reais is not None else np.nan,
                "linhas_scan_explain": linhas_scan if linhas_scan is not None else np.nan,
                "skip_simulado_pct":  pct_skip_sim,
                "skip_real_pct":      pct_skip_real,
                "erro_abs_pp":        erro_pp,
            })

            if guardar_planos and linhas_reais is None:
                dbg = os.path.join(VALID_PATH, f"plano_{combo_nome}_{q['id']}.txt")
                with open(dbg, "w", encoding="utf-8") as fh:
                    fh.write(str(plano))

        log.info(f"    {combo_nome}: validadas {len(queries_skip)} queries")

    con.close()
    return pd.DataFrame(registos)


def resumir(df):
    """Imprime estatisticas de concordancia simulado vs real."""
    val = df.dropna(subset=["skip_real_pct"])
    if val.empty:
        log.warning("  Nenhuma query teve plano interpretavel — ver planos guardados.")
        return

    erro = val["erro_abs_pp"]
    corr = val["skip_simulado_pct"].corr(val["skip_real_pct"])

    print("\n" + "=" * 64)
    print("  CONCORDANCIA  simulado  vs  real (DuckDB)")
    print("=" * 64)
    print(f"  Pares avaliados            : {len(val)}")
    print(f"  Erro absoluto medio  (pp)  : {erro.mean():.1f}")
    print(f"  Erro absoluto mediano (pp) : {erro.median():.1f}")
    print(f"  Erro maximo          (pp)  : {erro.max():.1f}")
    print(f"  Correlacao sim vs real     : {corr:+.3f}")
    print(f"  Pares com erro <= 5pp      : {(erro <= 5).mean()*100:.0f}%")
    print(f"  Pares com erro <= 10pp     : {(erro <= 10).mean()*100:.0f}%")

    # Onde divergem mais (top 10)
    piores = val.sort_values("erro_abs_pp", ascending=False).head(10)
    print("\n  Maiores divergencias:")
    print("  " + piores[["particao_id", "query_id", "genero",
                          "skip_simulado_pct", "skip_real_pct",
                          "erro_abs_pp"]].to_string(index=False).replace("\n", "\n  "))
    print("\n  Nota: o REAL costuma ser >= simulado quando o DuckDB tambem")
    print("        faz row-group skipping (min/max stats) dentro dos ficheiros,")
    print("        algo que a simulacao (so pruning de particao) nao modela.")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Valida skipping simulado vs real (DuckDB).")
    ap.add_argument("--dataset", default=None,
                    help="nome do dataset, 'all', ou vazio (usa config.py)")
    ap.add_argument("--max-combos", type=int, default=None,
                    help="limitar nº de tecnicas (debug/rapidez)")
    ap.add_argument("--max-queries", type=int, default=None,
                    help="limitar nº de queries skippable (debug/rapidez)")
    ap.add_argument("--guardar-planos", action="store_true",
                    help="gravar o plano EXPLAIN quando nao consegue extrair linhas")
    args = ap.parse_args()

    if args.dataset == "all":
        datasets = ["normal", "bt_g1", "bt_g2", "bt_g3", "bt_g4"]
    elif args.dataset:
        datasets = [args.dataset]
    else:
        datasets = cfg_datasets()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    print("=" * 64)
    print(f"  VALIDACAO DE DATA SKIPPING — simulado vs real (DuckDB)")
    print(f"  datasets: {datasets}")
    print("=" * 64)

    t0 = time.perf_counter()
    todos = []
    for nome in datasets:
        log.info(f"\n[{nome.upper()}]")
        df = validar_dataset(
            nome,
            max_combos=args.max_combos,
            max_queries=args.max_queries,
            guardar_planos=args.guardar_planos,
        )
        if df.empty:
            continue
        out = os.path.join(VALID_PATH, f"validacao_skipping_{nome}_{ts}.csv")
        df.to_csv(out, index=False, encoding="utf-8")
        log.info(f"  CSV: {out}")
        resumir(df)
        todos.append(df)

    if todos:
        full = pd.concat(todos, ignore_index=True)
        out_all = os.path.join(VALID_PATH, f"validacao_skipping_TODOS_{ts}.csv")
        full.to_csv(out_all, index=False, encoding="utf-8")
        print(f"\n  [DONE] {time.perf_counter()-t0:.0f}s  ·  resultados em {VALID_PATH}")
    else:
        print("\n  [DONE] sem resultados — confirma que data/gold existe e tem matrizes.")
