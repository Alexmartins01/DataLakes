"""
testar_art.py — teste rapido do fluxo ART+pruning antes do benchmark todo.

Corre o ciclo novo sobre UMA particao, para algumas queries representativas,
e mostra:
  - o WHERE de particao que cada query gera (pruning na carga);
  - a % de ficheiros podados (efeito do PARTICIONAMENTO);
  - a latencia da query por indice (efeito da INDEXACAO);
  - a latencia total (carga + query).

Serve para confirmar, em segundos, que:
  1. queries com filtro em coluna de particao podam ficheiros (pct_pruning>0);
  2. queries sem esse filtro carregam tudo (pct_pruning=0) — esperado;
  3. o ART (I2/I3) acelera os lookups face ao baseline I1.

Correr (ao lado de indexacao_art.py):
    python testar_art.py --dataset normal_25x --particao P1_Range
"""
import os
import glob
import argparse
import statistics as st
import duckdb

import indexacao_art as iart
from config import BASE_DIR
from queries import QUERIES_LOOKUP, QUERIES_MULTIDIM, QUERIES_TEMPORAL

GOLD = os.path.join(BASE_DIR, "data", "gold")


def achar(dataset, particao):
    matrix = os.path.join(GOLD, dataset, "matrix")
    cand = os.path.join(matrix, f"{particao}_I1_ZoneMaps")
    if os.path.isdir(cand):
        return cand
    for d in sorted(glob.glob(os.path.join(matrix, f"{particao}_*"))):
        if os.path.isdir(d):
            return d
    cand = os.path.join(matrix, particao)
    return cand if os.path.isdir(cand) else None


def meta_partition_cols(pasta):
    import json
    mp = os.path.join(pasta, "_meta.json")
    if os.path.isfile(mp):
        with open(mp, encoding="utf-8") as fh:
            return json.load(fh).get("partition_cols", [])
    return []


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="normal_25x")
    ap.add_argument("--particao", default="P1_Range")
    args = ap.parse_args()

    pasta = achar(args.dataset, args.particao)
    if not pasta:
        raise SystemExit(f"Nao encontrei {args.particao} em {args.dataset}.")
    pcols = meta_partition_cols(pasta)

    print("=" * 78)
    print(f"  TESTE ART+pruning — {args.dataset} / {args.particao}")
    print(f"  DuckDB {duckdb.__version__} · partition_cols = {pcols}")
    print("=" * 78)

    con = duckdb.connect()

    # queries representativas: 2 que filtram por coluna de particao (pruning),
    # 2 lookups por ID (sem pruning, mas onde o ART atua)
    amostra = [QUERIES_MULTIDIM[0], QUERIES_TEMPORAL[0],
               QUERIES_LOOKUP[0], QUERIES_LOOKUP[6]]  # LKP-07 = composto

    for q in amostra:
        where = iart.construir_where_particao(q, pcols)
        ctx = iart.carregar_tabela_filtrada(con, pasta, where)
        print(f"\n[{q['id']}] {q['nome']}")
        print(f"  WHERE carga : {where or '(nenhum — carrega tudo)'}")
        print(f"  pruning     : {ctx['pct_pruning']:.0f}% "
              f"({ctx['n_ficheiros_lidos']}/{ctx['n_ficheiros_total']} ficheiros) "
              f"· {ctx['n_linhas']:,} linhas · carga {ctx['tempo_carga_ms']:.0f} ms")
        print(f"  {'indice':<18}{'query(ms)':>11}{'total(ms)':>11}")
        for tec in iart.TECNICAS_ART:
            prep = iart.preparar_indice(con, ctx, tec)
            lats = iart.medir_query(con, prep, q, 8)
            iart.libertar_indice(con, prep)
            if lats:
                lq = st.median(lats)
                print(f"  {tec['id']:<18}{lq:>11.3f}{ctx['tempo_carga_ms']+lq:>11.1f}")
        iart.libertar_particao(con, ctx)

    print("\n" + "=" * 78)
    print("LEITURA:")
    print("  - MDIM-01 / TMP-01 devem ter pruning>0 se a particao for por ano/mes.")
    print("  - LKP-01 / LKP-07 devem ter pruning=0 (filtram por ID, nao por")
    print("    coluna de particao) — e correto: a particao nao ajuda estas.")
    print("  - Nos lookups, I2/I3 (ART) devem baixar query(ms) face a I1.")
    con.close()
