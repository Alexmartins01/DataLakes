"""
07_tecnicas_avancadas.py
Implementa 4 tecnicas de particionamento na camada Gold:

  P1 — Range manual (baseline)        domain-driven
  P2 — Range por quantis (Jigsaw)     skew-aware
  P3 — Gini Impurity                  data-driven
  P4 — SOP (Skipping-Oriented)        workload-driven

Cada tecnica produz uma versao independente da tabela de transacoes
em data/gold/particoes/<tecnica>/ para comparacao directa no benchmark.
"""
import os
import sys
import glob
import json
import math
import time
import logging
from collections import Counter
from datetime import datetime

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import duckdb

from config import BASE_DIR

# ── Caminhos ────────────────────────────────────────────────
SILVER_PATH  = os.path.join(BASE_DIR, "data", "silver")
PARTICOES_PATH = os.path.join(BASE_DIR, "data", "gold", "particoes")

os.makedirs(PARTICOES_PATH, exist_ok=True)

# ── Logging ─────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            os.path.join(BASE_DIR, "tecnicas_avancadas.log"), encoding="utf-8"
        ),
    ],
)
log = logging.getLogger("tecnicas")

# ── Queries de benchmark (usadas pelo SOP para extrair features) ─

QUERIES_BENCHMARK = [
    # Q1: filtro temporal — mes de pico
    "SELECT COUNT(*), SUM(valor_total) FROM transacoes WHERE ano = 2024 AND mes = 12",
    # Q2: filtro geografico — regiao dominante
    "SELECT COUNT(*), AVG(valor_total) FROM transacoes WHERE regiao = 'Lisboa'",
    # Q3: filtro de estado — so concluidas
    "SELECT produto_id, SUM(valor_total) FROM transacoes WHERE estado = 'Concluida' GROUP BY produto_id",
    # Q4: filtro de categoria
    "SELECT mes, COUNT(*) FROM transacoes WHERE categoria = 'Electronica' GROUP BY mes",
    # Q5: filtro combinado temporal + geografico
    "SELECT COUNT(*) FROM transacoes WHERE ano = 2023 AND regiao = 'Porto'",
    # Q6: filtro de valor
    "SELECT COUNT(*) FROM transacoes WHERE valor_total > 500",
    # Q7: filtro de metodo de pagamento
    "SELECT COUNT(*), SUM(valor_total) FROM transacoes WHERE metodo_pagamento = 'MBWay'",
    # Q8: filtro combinado categoria + estado
    "SELECT COUNT(*) FROM transacoes WHERE categoria = 'Moda' AND estado = 'Concluida'",
]

# ── Utilitarios ──────────────────────────────────────────────

def ler_silver_transacoes():
    """Le todas as transacoes da Silver com hive_partitioning para recuperar ano/mes."""
    pasta = os.path.join(SILVER_PATH, "transacoes")
    ficheiros = glob.glob(os.path.join(pasta, "**", "*.parquet"), recursive=True)
    if not ficheiros:
        log.error("Sem dados Silver/transacoes. Corre primeiro 05_silver.py.")
        sys.exit(1)

    # hive_partitioning=true recupera colunas ano/mes do caminho das pastas
    pasta_norm = pasta.replace("\\", "/").replace("\\", "/")
    try:
        con = duckdb.connect()
        df = con.execute(f"""
            SELECT * FROM read_parquet('{pasta_norm}/**/*.parquet',
                                        hive_partitioning=true)
        """).df()
        con.close()
    except Exception as e:
        log.warning(f"  Hive partitioning falhou ({e}), a usar leitura directa...")
        df = pd.concat([pd.read_parquet(f) for f in ficheiros], ignore_index=True)

    # Garantir que ano e mes existem (podem vir como string do hive partitioning)
    if "ano" in df.columns:
        df["ano"] = pd.to_numeric(df["ano"], errors="coerce").astype("Int64")
    if "mes" in df.columns:
        df["mes"] = pd.to_numeric(df["mes"], errors="coerce").astype("Int64")

    log.info(f"  Lidas {len(df):,} transacoes da Silver")
    log.info(f"  Colunas: {list(df.columns)}")
    return df

def escrever_particao(df, tecnica, partition_cols, row_group_size=50_000):
    """Escreve DataFrame particionado na pasta da tecnica."""
    out = os.path.join(PARTICOES_PATH, tecnica)
    os.makedirs(out, exist_ok=True)

    # Limpar particao anterior se existir
    for f in glob.glob(os.path.join(out, "**", "*.parquet"), recursive=True):
        os.remove(f)

    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_to_dataset(
        table,
        root_path=out,
        partition_cols=partition_cols,
        compression="snappy",
        write_statistics=True,
        row_group_size=row_group_size,
    )
    ficheiros = glob.glob(os.path.join(out, "**", "*.parquet"), recursive=True)
    mb = sum(os.path.getsize(f) for f in ficheiros) / 1e6
    log.info(f"  [{tecnica}] {len(ficheiros)} ficheiros · {mb:.1f} MB")
    return out

def contar_ficheiros_e_tamanho(path):
    ficheiros = glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True)
    n = len(ficheiros)
    mb = sum(os.path.getsize(f) for f in ficheiros) / 1e6
    return n, mb

# ── P1: Range Manual — Baseline ──────────────────────────────

def p1_range_manual(df):
    """
    Particionamento por intervalo fixo: ano / mes.
    Escolha baseada em conhecimento do dominio.
    Referencia: pratica standard em data lakes.
    """
    log.info("\n[P1] Range manual (baseline) — ano/mes")
    t0 = time.time()

    out = escrever_particao(df, "p1_range_manual", ["ano", "mes"])

    n, mb = contar_ficheiros_e_tamanho(out)
    log.info(f"  Tempo: {time.time()-t0:.1f}s | {n} particoes | {mb:.1f} MB")

    # Guardar metadata da tecnica
    meta = {
        "tecnica": "P1 — Range manual",
        "paradigma": "domain-driven",
        "colunas_particao": ["ano", "mes"],
        "n_particoes": n,
        "tamanho_mb": round(mb, 2),
        "tempo_s": round(time.time()-t0, 2),
        "descricao": "Particionamento por intervalo fixo em ano e mes. "
                     "Escolha baseada em conhecimento do dominio.",
    }
    guardar_metadata(meta, "p1_range_manual")
    return out

# ── P2: Range por Quantis — Jigsaw ───────────────────────────

def p2_range_quantis(df):
    """
    Particionamento por quantis para equilibrar o tamanho das particoes.
    Inspirado no Jigsaw (Kang et al., SIGMOD 2021) que trata particionamento
    irregular para datasets com skew.

    Em vez de partir por mes (onde Nov/Dez tem 2x mais dados),
    calcula quantis sobre o timestamp para que cada particao
    tenha aproximadamente o mesmo numero de registos.
    """
    log.info("\n[P2] Range por quantis (Jigsaw) — skew-aware")
    t0 = time.time()

    # Numero de particoes alvo (equivalente a 12 meses mas equilibradas)
    N_PARTICOES = 12

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df_sorted = df.dropna(subset=["timestamp"]).sort_values("timestamp")

    # Calcular limites dos quantis
    n = len(df_sorted)
    tamanho_particao = n // N_PARTICOES
    limites = []
    for i in range(1, N_PARTICOES):
        idx = i * tamanho_particao
        if idx < n:
            limites.append(df_sorted.iloc[idx]["timestamp"])

    # Atribuir etiqueta de particao a cada registo
    def atribuir_quantil(ts):
        if pd.isna(ts):
            return N_PARTICOES
        for i, limite in enumerate(limites):
            if ts <= limite:
                return i
        return N_PARTICOES - 1

    df_sorted["particao_quantil"] = df_sorted["timestamp"].apply(atribuir_quantil)

    # Adicionar coluna ano para manter compatibilidade com queries
    df_sorted["ano"] = df_sorted["timestamp"].dt.year

    out = escrever_particao(df_sorted, "p2_range_quantis", ["ano", "particao_quantil"])

    # Estatisticas de balanceamento
    dist = df_sorted["particao_quantil"].value_counts().sort_index()
    variancia = dist.std() / dist.mean() * 100
    log.info(f"  Desequilibrio (CV): {variancia:.1f}% (baseline P1 para comparacao)")

    n, mb = contar_ficheiros_e_tamanho(out)
    meta = {
        "tecnica": "P2 — Range por quantis",
        "paradigma": "skew-aware",
        "colunas_particao": ["ano", "particao_quantil"],
        "n_particoes_alvo": N_PARTICOES,
        "n_particoes": n,
        "tamanho_mb": round(mb, 2),
        "tempo_s": round(time.time()-t0, 2),
        "coeficiente_variacao_pct": round(variancia, 2),
        "descricao": "Particionamento por quantis do timestamp. Cada particao "
                     "tem aproximadamente o mesmo numero de registos, "
                     "compensando o skew temporal (Nov/Dez com 2x mais dados).",
        "referencia": "Jigsaw: Kang et al., SIGMOD 2021",
    }
    guardar_metadata(meta, "p2_range_quantis")
    log.info(f"  Tempo: {time.time()-t0:.1f}s | {n} particoes | {mb:.1f} MB")
    return out

# ── P3: Gini Impurity — Data-Driven ──────────────────────────

def calcular_gini(series):
    """
    Calcula a Gini Impurity de uma coluna.
    Gini(C) = 1 - SUM(P(v)^2)
    Valores proximos de 0 = coluna mais homogenea = melhor para particionar.
    Referencia: Hansert & Michel, VLDB 2024 (artigo base desta dissertacao).
    """
    contagens = Counter(series.dropna().astype(str))
    total = sum(contagens.values())
    if total == 0:
        return 1.0
    return 1.0 - sum((c / total) ** 2 for c in contagens.values())

def p3_gini_impurity(df):
    """
    Escolhe automaticamente as melhores colunas para particionar
    com base na Gini Impurity. A coluna com menor Gini e escolhida
    primeiro (mais homogenea = melhor agrupamento = mais data skipping).
    """
    log.info("\n[P3] Gini Impurity (data-driven)")
    t0 = time.time()

    # Colunas candidatas a particao (categoricas ou de baixa cardinalidade)
    candidatas = ["estado", "categoria", "regiao", "metodo_pagamento",
                  "mes", "ano", "canal"]
    candidatas = [c for c in candidatas if c in df.columns]

    # Calcular Gini para cada coluna candidata
    ginis = {}
    for col in candidatas:
        g = calcular_gini(df[col])
        ginis[col] = g
        log.info(f"  Gini({col}) = {g:.4f}")

    # Ordenar por Gini crescente (menor = melhor candidata)
    ordenadas = sorted(ginis.items(), key=lambda x: x[1])
    log.info(f"  Ordem de particao (Gini crescente): {[c for c, _ in ordenadas]}")

    # Escolher as 2 melhores colunas para particionar
    # (mais de 2 cria demasiadas particoes pequenas)
    col1 = ordenadas[0][0]
    col2 = ordenadas[1][0]
    log.info(f"  Colunas escolhidas: {col1} (Gini={ginis[col1]:.4f}), "
             f"{col2} (Gini={ginis[col2]:.4f})")

    df = df.copy()
    out = escrever_particao(df, "p3_gini_impurity", [col1, col2])

    n, mb = contar_ficheiros_e_tamanho(out)
    meta = {
        "tecnica": "P3 — Gini Impurity",
        "paradigma": "data-driven",
        "colunas_candidatas": candidatas,
        "gini_por_coluna": {k: round(v, 4) for k, v in ginis.items()},
        "colunas_escolhidas": [col1, col2],
        "n_particoes": n,
        "tamanho_mb": round(mb, 2),
        "tempo_s": round(time.time()-t0, 2),
        "descricao": f"Particionamento por {col1} e {col2}, escolhidos "
                     "automaticamente pela menor Gini Impurity. "
                     "Colunas com Gini baixo agrupam melhor os dados "
                     "e maximizam o data skipping.",
        "referencia": "Hansert & Michel, VLDB 2024",
    }
    guardar_metadata(meta, "p3_gini_impurity")
    log.info(f"  Tempo: {time.time()-t0:.1f}s | {n} particoes | {mb:.1f} MB")
    return out

# ── P4: SOP — Workload-Driven ────────────────────────────────

def extrair_features_queries(queries):
    """
    Extrai predicados simples das queries de benchmark como features SOP.
    Cada feature e um predicado que aparece nas queries (ex: estado='Concluida').
    Retorna lista de (nome_feature, funcao_avaliacao).
    """
    features = [
        ("ano_2024",        lambda df: df["ano"] == 2024),
        ("ano_2023",        lambda df: df["ano"] == 2023),
        ("mes_12",          lambda df: df["mes"] == 12),
        ("regiao_Lisboa",   lambda df: df["regiao"] == "Lisboa"),
        ("regiao_Porto",    lambda df: df["regiao"] == "Porto"),
        ("estado_Concluida",lambda df: df["estado"] == "Concluida"),
        ("cat_Electronica", lambda df: df["categoria"] == "Electronica"),
        ("cat_Moda",        lambda df: df["categoria"] == "Moda"),
        ("valor_gt500",     lambda df: df["valor_total"] > 500),
        ("pagamento_MBWay", lambda df: df["metodo_pagamento"] == "MBWay"),
    ]
    return features

def p4_sop(df):
    """
    SOP — Skipping-Oriented Partitioning.
    Referencia: Sun et al., VLDB 2016 — Skipping-oriented Partitioning
                for Columnar Layouts.

    Passos:
      1. Extrair features dos predicados das queries de benchmark
      2. Para cada registo, calcular o vector de bits das features
      3. Agrupar registos com vectors similares na mesma particao
      4. Cada particao recebe um union vector (OR de todos os vectors)
         que permite decidir quais particoes saltar em cada query
    """
    log.info("\n[P4] SOP — Skipping-Oriented Partitioning (workload-driven)")
    t0 = time.time()

    df = df.copy()
    features = extrair_features_queries(QUERIES_BENCHMARK)
    nomes_features = [nome for nome, _ in features]

    log.info(f"  Features extraidas das queries: {nomes_features}")

    # Passo 1: calcular vector de bits por registo
    log.info("  A calcular feature vectors...")
    for nome, fn in features:
        try:
            df[f"_f_{nome}"] = fn(df).fillna(False).astype(int)
        except Exception as e:
            log.warning(f"  Feature {nome} falhou: {e}")
            df[f"_f_{nome}"] = 0

    # Passo 2: converter vector de bits em string (chave de agrupamento)
    colunas_feat = [f"_f_{nome}" for nome, _ in features]
    df["_vector"] = df[colunas_feat].astype(str).agg("".join, axis=1)

    # Passo 3: contar vectores distintos e frequencias
    freq_vectores = df["_vector"].value_counts()
    log.info(f"  Vectores distintos: {len(freq_vectores)}")
    log.info(f"  Top 5 vectores mais frequentes:\n"
             + "\n".join(f"    {v}: {c:,}" for v, c in freq_vectores.head().items()))

    # Passo 4: agrupar vectores em N_BLOCOS blocos por similaridade
    # Usa o vector como chave de particao directa (cada vector unico = um bloco)
    # Para evitar demasiados blocos pequenos, agrupamos vectores raros juntos
    N_BLOCOS = 20
    total = len(df)
    min_tamanho = total // (N_BLOCOS * 2)  # parametro MIN do artigo

    # Mapear cada vector para um bloco
    mapa_blocos = {}
    bloco_actual = 0
    bloco_acumulado = 0

    for vector, contagem in freq_vectores.items():
        if contagem < min_tamanho:
            # Vectores raros vao para bloco de overflow (n-way split)
            mapa_blocos[vector] = N_BLOCOS
        else:
            mapa_blocos[vector] = bloco_actual
            bloco_acumulado += contagem
            if bloco_acumulado >= total // N_BLOCOS:
                bloco_actual = min(bloco_actual + 1, N_BLOCOS - 1)
                bloco_acumulado = 0

    df["_bloco_sop"] = df["_vector"].map(mapa_blocos).fillna(N_BLOCOS).astype(int)

    # Calcular union vectors por bloco (para data skipping)
    union_vectors = {}
    for bloco, grupo in df.groupby("_bloco_sop"):
        union_v = {}
        for nome, _ in features:
            col = f"_f_{nome}"
            if col in grupo.columns:
                union_v[nome] = int(grupo[col].max())
        union_vectors[int(bloco)] = union_v

    log.info(f"  Blocos SOP criados: {df['_bloco_sop'].nunique()}")

    # Passo 5: escrever particionado por bloco SOP + ano
    df["ano"] = pd.to_datetime(df["timestamp"], errors="coerce").dt.year
    colunas_remover = [c for c in df.columns if c.startswith("_f_") or c == "_vector"]
    df_out = df.drop(columns=colunas_remover)

    out = escrever_particao(df_out, "p4_sop", ["_bloco_sop", "ano"])

    # Guardar union vectors (usados pelo benchmark para data skipping)
    path_uv = os.path.join(PARTICOES_PATH, "p4_sop", "union_vectors.json")
    with open(path_uv, "w", encoding="utf-8") as fh:
        json.dump(union_vectors, fh, indent=2)
    log.info(f"  Union vectors guardados em {path_uv}")

    n, mb = contar_ficheiros_e_tamanho(out)
    meta = {
        "tecnica": "P4 — SOP",
        "paradigma": "workload-driven",
        "n_features": len(features),
        "features": nomes_features,
        "n_blocos_alvo": N_BLOCOS,
        "n_particoes": n,
        "tamanho_mb": round(mb, 2),
        "tempo_s": round(time.time()-t0, 2),
        "union_vectors_path": path_uv,
        "descricao": "Skipping-Oriented Partitioning. Cada registo e avaliado "
                     "contra os predicados das queries de benchmark, gerando um "
                     "vector de bits. Registos com vectors similares ficam no "
                     "mesmo bloco. O union vector de cada bloco permite decidir "
                     "quais blocos saltar para cada query.",
        "referencia": "Sun et al., VLDB 2016",
    }
    guardar_metadata(meta, "p4_sop")
    log.info(f"  Tempo: {time.time()-t0:.1f}s | {n} particoes | {mb:.1f} MB")
    return out

# ── Metadata ─────────────────────────────────────────────────

def guardar_metadata(meta, nome):
    path = os.path.join(PARTICOES_PATH, nome, "metadata.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)

# ── Relatorio Comparativo ─────────────────────────────────────

def relatorio_comparativo():
    log.info("\n--- RESUMO COMPARATIVO DE PARTICOES ---")
    log.info(f"  {'Tecnica':<30} {'Particoes':>10} {'Tamanho MB':>12} {'Tempo s':>10}")
    log.info("  " + "-" * 64)

    tecnicas = [
        "p1_range_manual",
        "p2_range_quantis",
        "p3_gini_impurity",
        "p4_sop",
    ]
    for t in tecnicas:
        meta_path = os.path.join(PARTICOES_PATH, t, "metadata.json")
        if not os.path.exists(meta_path):
            continue
        with open(meta_path, encoding="utf-8") as fh:
            m = json.load(fh)
        log.info(
            f"  {m['tecnica']:<30} "
            f"{m['n_particoes']:>10} "
            f"{m['tamanho_mb']:>12.1f} "
            f"{m['tempo_s']:>10.1f}"
        )

    log.info("\n  Proximos passos:")
    log.info("  python 08_benchmark_queries.py  — medir latencia e data skipping")

# ── MAIN ─────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  Tecnicas Avancadas de Particionamento")
    print("  P1 Range manual | P2 Quantis | P3 Gini | P4 SOP")
    print("=" * 55)

    df = ler_silver_transacoes()

    p1_range_manual(df)
    p2_range_quantis(df)
    p3_gini_impurity(df)
    p4_sop(df)

    relatorio_comparativo()

    print("\n  [DONE] 4 tecnicas de particionamento aplicadas.")
    print(f"  Resultados em: {PARTICOES_PATH}")
    print("  Proximo passo: python 08_benchmark_queries.py")