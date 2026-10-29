"""
indexacao_art.py
Camada de indexacao do benchmark, sobre TABELAS geridas pelo DuckDB.

Motivacao
---------
O DuckDB le ficheiros Parquet aplicando nativamente as zone maps (min/max por
row group), mas NAO aplica indices escritos em sidecars externos nem os bloom
filters do Parquet. Para que a dimensao de indexacao da dissertacao produza
ganhos REAIS e mensuraveis, a indexacao e avaliada sobre uma TABELA carregada
a partir dos ficheiros da camada Gold — um cenario de "tabela gerida sobre um
data lake" (como Delta Lake / Iceberg materializam tabelas sobre ficheiros).
Nesse cenario o DuckDB suporta o indice ART (Adaptive Radix Tree; Leis et al.,
ICDE 2013) via CREATE INDEX, que acelera lookups de alta cardinalidade.

As 4 tecnicas
-------------
  I1_ZoneMaps        — tabela sem indice secundario; o DuckDB usa apenas as
                       zone maps internas (min/max por bloco). E o baseline.
  I2_ART_Simples     — ART index numa unica coluna de alta cardinalidade
                       (cliente_id). Acelera lookups de igualdade por cliente.
  I3_ART_Composto    — ART index composto (cliente_id, produto_id). Acelera
                       lookups que filtram por ambos, e por cliente (prefixo).
  I4_ZoneMaps_Ord    — tabela ORDENADA por cliente_id antes de medir, sem indice
                       secundario. A ordenacao aperta os intervalos min/max de
                       cada bloco (zone maps mais seletivas) — o efeito de
                       "clustering" descrito na literatura de layout fisico.

Separacao de efeitos (particionamento vs indexacao)
---------------------------------------------------
Para que AMBOS os efeitos sejam mensuraveis, a carga da tabela aplica o FILTRO
da query sobre as colunas de particao. Assim:
  - o efeito do PARTICIONAMENTO mede-se no CUSTO DE CARGA: com o WHERE da query,
    o DuckDB faz pruning e le apenas os ficheiros das pastas col=val/ que
    passam. Uma particao bem alinhada com o filtro poda mais ficheiros e
    carrega mais depressa; uma ma poda poucos. `tempo_carga_ms`,
    `n_ficheiros_lidos` e `pct_pruning` capturam isto, e variam entre as 8
    tecnicas de particao para a mesma query.
  - o efeito da INDEXACAO mede-se na LATENCIA DA QUERY sobre a tabela (ja
    podada) com o indice aplicado, em `medir_query`.
  - a LATENCIA TOTAL (carga + query) e o tempo real end-to-end.

Nota: quando a particao poda muito (filtro muito seletivo em colunas de
particao), a tabela fica pequena e o ART rende menos — e um resultado valido
e esperado: a indexacao acrescenta pouco sobre o que a particao ja resolveu.
Quando a query filtra por colunas que NAO sao de particao (ex.: cliente_id),
nao ha pruning (carrega tudo) e o particionamento nao distingue — tambem
esperado. Estes dois regimes sao parte da conclusao.

Uso tipico (um ciclo por particao × query, agrupando queries pelo mesmo WHERE):
    for tec in TECNICAS_ART:
        for q in queries:
            where = construir_where_particao(q, partition_cols)
            ctx  = carregar_tabela_filtrada(con, pasta, where)  # mede particao
            prep = preparar_indice(con, ctx, tec)               # mede build
            lat  = medir_query(con, prep, q, n_runs)            # mede indice
            libertar_indice(con, prep); libertar_particao(con, ctx)
"""
import os
import glob
import time
import logging

log = logging.getLogger("indexacao_art")


# ═══════════════════════════════════════════════════════════════
# DEFINICAO DAS 4 TECNICAS
# ═══════════════════════════════════════════════════════════════
# Cada tecnica define:
#   id          — identificador (entra no CSV, substitui indexacao_id)
#   desc        — descricao para relatorio/heatmap
#   tipo        — "nenhum" | "art" | "ordenado"
#   cols        — colunas do indice ART (so para tipo="art")
#   sort_cols   — colunas de ordenacao (so para tipo="ordenado")
# A ordem desta lista e a ordem das colunas nos heatmaps.

TECNICAS_ART = [
    {
        "id": "I1_ZoneMaps",
        "desc": "Zone maps nativas (baseline, sem indice secundario)",
        "tipo": "nenhum",
        "cols": [],
        "sort_cols": [],
    },
    {
        "id": "I2_ART_Simples",
        "desc": "ART index simples em cliente_id (Leis et al., 2013)",
        "tipo": "art",
        "cols": ["cliente_id"],
        "sort_cols": [],
    },
    {
        "id": "I3_ART_Composto",
        "desc": "ART index composto (cliente_id, produto_id)",
        "tipo": "art",
        "cols": ["cliente_id", "produto_id"],
        "sort_cols": [],
    },
    {
        "id": "I4_ZoneMaps_Ord",
        "desc": "Zone maps sobre tabela ordenada por cliente_id (min/max apertados)",
        "tipo": "ordenado",
        "cols": [],
        "sort_cols": ["cliente_id"],
    },
]

# Nome da tabela base (uma por particao, criada e largada a cada ciclo)
_TBL_BASE = "t_part"


# ═══════════════════════════════════════════════════════════════
# UTILITARIOS
# ═══════════════════════════════════════════════════════════════

def _norm(p):
    return p.replace("\\", "/")


def _glob_parquet(pasta):
    return f"read_parquet('{_norm(pasta)}/**/*.parquet', hive_partitioning=true, union_by_name=true)"


def _bytes_parquet(pasta):
    """Total de bytes dos ficheiros parquet sob a pasta (volume lido na carga)."""
    total = 0
    for dp, _, files in os.walk(pasta):
        for f in files:
            if f.endswith(".parquet"):
                try:
                    total += os.path.getsize(os.path.join(dp, f))
                except OSError:
                    pass
    return total


def _colunas_tabela(con, tabela):
    """Nomes das colunas de uma tabela ja criada."""
    rows = con.execute(f"PRAGMA table_info('{tabela}')").fetchall()
    return [r[1] for r in rows]


# ═══════════════════════════════════════════════════════════════
# TRADUTOR DE FILTROS — WHERE de particao para o pruning na carga
# ═══════════════════════════════════════════════════════════════
# O efeito do PARTICIONAMENTO so e mensuravel se a carga da tabela aplicar o
# filtro da query: ai o DuckDB le apenas os ficheiros das pastas col=val/ que
# satisfazem o predicado (partition pruning). Uma particao bem alinhada com o
# filtro poda muitos ficheiros; uma ma poda poucos. Para isso, extraimos da
# query os predicados sobre as COLUNAS DE PARTICAO desta variante e montamos
# um WHERE a aplicar no CREATE TABLE AS SELECT.

import re as _re

# Colunas que podem aparecer como particao (hive). Predicados sobre outras
# colunas (ex.: cliente_id) nao podam ficheiros e nao entram no WHERE de carga.
def _extrair_predicados_sql(sql, cols):
    """
    Extrai predicados simples (=, IN, BETWEEN, <, >, <=, >=) do SQL para as
    colunas dadas. Devolve uma lista de clausulas SQL prontas a juntar com AND.
    So traduz o que poda ficheiros com seguranca; o resto e ignorado.
    """
    clausulas = []
    for col in cols:
        if col.lower() not in sql.lower():
            continue
        # IN (...)
        m = _re.search(rf"\b{col}\s+in\s*\(([^)]+)\)", sql, _re.I)
        if m:
            clausulas.append(f"{col} IN ({m.group(1).strip()})")
            continue
        # BETWEEN a AND b
        m = _re.search(rf"\b{col}\s+between\s+([^\s]+)\s+and\s+([^\s]+)", sql, _re.I)
        if m:
            clausulas.append(f"{col} BETWEEN {m.group(1)} AND {m.group(2)}")
            continue
        # igualdade: col='x' ou col=123
        m = _re.search(rf"\b{col}\s*=\s*('[^']*'|\d+)", sql, _re.I)
        if m:
            clausulas.append(f"{col} = {m.group(1)}")
            continue
        # comparacoes simples
        for op in (">=", "<=", ">", "<"):
            m = _re.search(rf"\b{col}\s*{_re.escape(op)}\s*(\d+(?:\.\d+)?)", sql)
            if m:
                clausulas.append(f"{col} {op} {m.group(1)}")
                break
    return clausulas


def construir_where_particao(query, partition_cols):
    """
    Constroi a clausula WHERE (sem a palavra WHERE) a aplicar na carga, a
    partir dos filtros da query que incidem sobre as COLUNAS DE PARTICAO desta
    variante. Devolve "" se a query nao filtra por nenhuma coluna de particao
    — nesse caso carrega-se a particao inteira (o particionamento nao ajuda
    esta query, o que e um resultado valido e esperado).
    """
    if not partition_cols:
        return ""
    # ignorar colunas sinteticas de particao (buckets, blocos) que nao tem
    # correspondencia direta no SQL das queries
    cols_reais = [c for c in partition_cols if not c.startswith("_")]
    clausulas = _extrair_predicados_sql(query.get("sql", ""), cols_reais)
    return " AND ".join(clausulas)


# ═══════════════════════════════════════════════════════════════
# CARGA DA TABELA COM PRUNING (efeito do PARTICIONAMENTO)
# ═══════════════════════════════════════════════════════════════

def carregar_tabela_filtrada(con, pasta, where_sql, tabela=_TBL_BASE):
    """
    Carrega numa tabela DuckDB apenas o subconjunto da particao que satisfaz
    `where_sql`, medindo o custo. Com um WHERE sobre colunas de particao, o
    DuckDB faz pruning e le so os ficheiros das pastas que passam — e aqui que
    o PARTICIONAMENTO se mede: tempo de carga e n.o de ficheiros efetivamente
    lidos variam entre tecnicas de particao para a mesma query.

    Devolve um contexto (ctx) para esta (particao, filtro).
    """
    con.execute(f"DROP TABLE IF EXISTS {tabela}")
    expr = _glob_parquet(pasta)
    sql = f"CREATE TABLE {tabela} AS SELECT * FROM {expr}"
    if where_sql:
        sql += f" WHERE {where_sql}"

    t0 = time.perf_counter()
    con.execute(sql)
    tempo_carga = (time.perf_counter() - t0) * 1000  # ms

    n_linhas = con.execute(f"SELECT COUNT(*) FROM {tabela}").fetchone()[0]
    cols = _colunas_tabela(con, tabela)

    # Ficheiros efetivamente lidos (apos pruning). Estima-se contando, via
    # parquet_file_metadata, quantos ficheiros o DuckDB tocou para este WHERE.
    n_lidos, bytes_lidos = _ficheiros_lidos(con, pasta, where_sql)
    n_total = len(glob.glob(os.path.join(pasta, "**", "*.parquet"), recursive=True))

    return {
        "pasta":          pasta,
        "tabela_base":    tabela,
        "where":          where_sql,
        "n_linhas":       int(n_linhas),
        "colunas":        cols,
        "tempo_carga_ms": round(tempo_carga, 2),
        "n_ficheiros_lidos": n_lidos,
        "n_ficheiros_total": n_total,
        "bytes_carga":    bytes_lidos,
        "pct_pruning":    round((1 - n_lidos / n_total) * 100, 1) if n_total else 0.0,
    }


def _ficheiros_lidos(con, pasta, where_sql):
    """
    Conta quantos ficheiros (e quantos bytes) o DuckDB le para este WHERE,
    usando o proprio planeador: lista os ficheiros via glob e, para cada um,
    verifica se o WHERE sobre as colunas de particao (lidas do caminho hive)
    o mantem. E a mesma logica de pruning que o motor aplica, replicada aqui
    para medir o volume — porque o DuckDB nao expoe diretamente "bytes lidos
    apos pruning" de forma portavel.
    """
    ficheiros = glob.glob(os.path.join(pasta, "**", "*.parquet"), recursive=True)
    if not where_sql:
        total_b = sum(os.path.getsize(f) for f in ficheiros)
        return len(ficheiros), total_b

    # Extrair pares col=val do caminho hive de cada ficheiro. O WHERE e
    # testado UMA vez por combinacao distinta de valores de particao (nao por
    # ficheiro): varios ficheiros partilham a mesma pasta col=val, por isso o
    # resultado do pruning e o mesmo. Isto evita milhares de micro-queries.
    cache = {}   # tuple(sorted(partes.items())) -> bool (mantido?)
    n_lidos, bytes_lidos = 0, 0
    for f in ficheiros:
        partes = dict(_re.findall(r"([^/\\=]+)=([^/\\]+)", _norm(f)))
        if not partes:
            n_lidos += 1
            bytes_lidos += os.path.getsize(f)
            continue
        chave = tuple(sorted(partes.items()))
        ok = cache.get(chave)
        if ok is None:
            cols_sql = ", ".join(
                f"'{v}' AS {k}" if not v.lstrip('-').isdigit() else f"{v} AS {k}"
                for k, v in partes.items()
            )
            try:
                ok = con.execute(
                    f"SELECT 1 FROM (SELECT {cols_sql}) WHERE {where_sql}"
                ).fetchone() is not None
            except Exception:
                ok = True  # na duvida, conta (nao subestima o volume lido)
            cache[chave] = ok
        if ok:
            n_lidos += 1
            bytes_lidos += os.path.getsize(f)
    return max(n_lidos, 0), bytes_lidos


def libertar_particao(con, ctx):
    """Larga a tabela base da particao e quaisquer tabelas derivadas."""
    con.execute(f"DROP TABLE IF EXISTS {ctx['tabela_base']}")
    con.execute(f"DROP TABLE IF EXISTS {ctx['tabela_base']}_ord")


# ═══════════════════════════════════════════════════════════════
# PREPARACAO DO INDICE (efeito da INDEXACAO)
# ═══════════════════════════════════════════════════════════════

def preparar_indice(con, ctx, tecnica):
    """
    Prepara a tabela para uma tecnica de indexacao, SEM recarregar os dados.
    Mede o tempo de construcao do indice (custo da indexacao) e devolve um
    objeto `prep` que diz ao `medir_query` sobre que tabela correr.

    - tipo "nenhum"   : usa a tabela base tal como esta (baseline zone maps).
    - tipo "art"      : cria um ART index nas colunas indicadas, na tabela base.
    - tipo "ordenado" : cria uma tabela ordenada (zone maps apertadas), sem indice.
    """
    tipo = tecnica["tipo"]
    tabela = ctx["tabela_base"]
    cols_existentes = set(ctx["colunas"])
    indices_criados = []
    tabela_extra = None

    t0 = time.perf_counter()

    if tipo == "art":
        cols = [c for c in tecnica["cols"] if c in cols_existentes]
        if not cols:
            log.warning(f"    [{tecnica['id']}] nenhuma das colunas {tecnica['cols']} "
                        f"existe na tabela; cai para baseline.")
        else:
            idx_nome = "idx_" + "_".join(cols)
            cols_sql = ", ".join(cols)
            con.execute(f"DROP INDEX IF EXISTS {idx_nome}")
            con.execute(f"CREATE INDEX {idx_nome} ON {tabela}({cols_sql})")
            indices_criados.append(idx_nome)

    elif tipo == "ordenado":
        sort_cols = [c for c in tecnica["sort_cols"] if c in cols_existentes]
        tabela_extra = f"{tabela}_ord"
        con.execute(f"DROP TABLE IF EXISTS {tabela_extra}")
        if sort_cols:
            ordem = ", ".join(sort_cols)
            con.execute(
                f"CREATE TABLE {tabela_extra} AS "
                f"SELECT * FROM {tabela} ORDER BY {ordem}"
            )
        else:
            con.execute(f"CREATE TABLE {tabela_extra} AS SELECT * FROM {tabela}")
        tabela = tabela_extra

    # tipo "nenhum": nada a fazer, usa a tabela base
    tempo_build = (time.perf_counter() - t0) * 1000  # ms

    return {
        "tecnica":        tecnica,
        "tabela_query":   tabela,          # tabela sobre a qual correr as queries
        "indices":        indices_criados,
        "tabela_extra":   tabela_extra,
        "tempo_build_ms": round(tempo_build, 2),
    }


def libertar_indice(con, prep):
    """Remove o indice / tabela ordenada criados por `preparar_indice`."""
    for idx in prep.get("indices", []):
        try:
            con.execute(f"DROP INDEX IF EXISTS {idx}")
        except Exception as e:
            log.warning(f"    falha a largar indice {idx}: {e}")
    if prep.get("tabela_extra"):
        con.execute(f"DROP TABLE IF EXISTS {prep['tabela_extra']}")


# ═══════════════════════════════════════════════════════════════
# MEDICAO DA QUERY (latencia real sobre a tabela indexada)
# ═══════════════════════════════════════════════════════════════

def medir_query(con, prep, query, n_runs=10):
    """
    Corre a query sobre a tabela preparada e devolve a lista de latencias (ms).
    A query usa {t} como placeholder, preenchido aqui com o NOME DA TABELA
    (nao com um read_parquet) — e esta a diferenca essencial face ao motor de
    ficheiros: aqui o DuckDB executa sobre uma tabela gerida, onde o ART index
    e as zone maps internas se aplicam.

    O warm-up (1 execucao descartada) elimina o efeito de cache fria; as n_runs
    seguintes sao cronometradas e o benchmark usa a media/mediana.
    """
    sql = query["sql"].format(t=prep["tabela_query"])

    # warm-up
    try:
        con.execute(sql).fetchall()
    except Exception as e:
        log.warning(f"    query {query.get('id','?')} falhou no warm-up: {e}")
        return []

    lats = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        try:
            con.execute(sql).fetchall()
            lats.append((time.perf_counter() - t0) * 1000)
        except Exception as e:
            log.warning(f"    query {query.get('id','?')} falhou: {e}")
    return lats


# ═══════════════════════════════════════════════════════════════
# DIAGNOSTICO (opcional) — confirmar que o ART e usado
# ═══════════════════════════════════════════════════════════════

def plano_query(con, prep, query):
    """Devolve o EXPLAIN textual da query (para confirmar uso do indice)."""
    sql = query["sql"].format(t=prep["tabela_query"])
    try:
        return con.execute("EXPLAIN " + sql).fetchall()[0][1]
    except Exception as e:
        return f"(EXPLAIN falhou: {e})"
