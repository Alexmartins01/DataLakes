"""
queries.py
Catalogo de queries de benchmark para o lago de dados de e-commerce.

40 queries base organizadas por genero + queries especificas por bottleneck.
Cada query tem:
  id            — identificador tematico (AGG-01, LKP-02, ...)
  genero        — agregacao | lookup | range | multidim | temporal | texto
  nome          — descricao legivel
  sql           — SQL com {t} como placeholder da tabela
  filtro_cols   — colunas usadas em filtros (para analise de pruning)
  sop_features  — features SOP que a query activa (para skipping do SOP)
  fonte_alvo    — transacoes | streaming | reviews (qual fonte explora)

Generos:
  AGG  agregacao        — GROUP BY, SUM, AVG, COUNT por dimensao
  LKP  lookup           — filtros de alta selectividade (ID especifico)
  RNG  range            — filtros por intervalos numericos
  MDIM multidimensional — 2+ filtros simultaneos
  TMP  temporal         — filtros e agregacoes temporais
  TXT  texto/fonte      — queries especificas de streaming/reviews
"""

# ═══════════════════════════════════════════════════════════════
# GENERO 1: AGREGACAO (AGG) — GROUP BY por dimensao
# ═══════════════════════════════════════════════════════════════
QUERIES_AGREGACAO = [
    {"id": "AGG-01", "genero": "agregacao", "fonte_alvo": "transacoes",
     "nome": "Receita total por regiao",
     "sql": "SELECT regiao, SUM(valor_total) AS receita FROM {t} GROUP BY regiao ORDER BY receita DESC",
     "filtro_cols": [], "sop_features": []},
    {"id": "AGG-02", "genero": "agregacao", "fonte_alvo": "transacoes",
     "nome": "Ticket medio por categoria",
     "sql": "SELECT categoria, AVG(valor_total) AS ticket_medio, COUNT(*) AS n FROM {t} GROUP BY categoria ORDER BY ticket_medio DESC",
     "filtro_cols": [], "sop_features": []},
    {"id": "AGG-03", "genero": "agregacao", "fonte_alvo": "transacoes",
     "nome": "Volume de vendas por mes",
     "sql": "SELECT ano, mes, COUNT(*) AS n_vendas, SUM(valor_total) AS volume FROM {t} GROUP BY ano, mes ORDER BY ano, mes",
     "filtro_cols": [], "sop_features": []},
    {"id": "AGG-04", "genero": "agregacao", "fonte_alvo": "transacoes",
     "nome": "Distribuicao por estado de transacao",
     "sql": "SELECT estado, COUNT(*) AS n, SUM(valor_total) AS total FROM {t} GROUP BY estado",
     "filtro_cols": [], "sop_features": []},
    {"id": "AGG-05", "genero": "agregacao", "fonte_alvo": "transacoes",
     "nome": "Metodos de pagamento mais usados",
     "sql": "SELECT metodo_pagamento, COUNT(*) AS n FROM {t} GROUP BY metodo_pagamento ORDER BY n DESC",
     "filtro_cols": [], "sop_features": []},
    {"id": "AGG-06", "genero": "agregacao", "fonte_alvo": "transacoes",
     "nome": "Receita por regiao e categoria (cubo 2D)",
     "sql": "SELECT regiao, categoria, SUM(valor_total) AS receita FROM {t} GROUP BY regiao, categoria",
     "filtro_cols": [], "sop_features": []},
    {"id": "AGG-07", "genero": "agregacao", "fonte_alvo": "transacoes",
     "nome": "Top 10 produtos por receita",
     "sql": "SELECT produto_id, SUM(valor_total) AS receita FROM {t} GROUP BY produto_id ORDER BY receita DESC LIMIT 10",
     "filtro_cols": [], "sop_features": []},
    {"id": "AGG-08", "genero": "agregacao", "fonte_alvo": "transacoes",
     "nome": "Numero de transacoes por cliente (top 20)",
     "sql": "SELECT cliente_id, COUNT(*) AS n_transacoes FROM {t} GROUP BY cliente_id ORDER BY n_transacoes DESC LIMIT 20",
     "filtro_cols": [], "sop_features": []},
]

# ═══════════════════════════════════════════════════════════════
# GENERO 2: LOOKUP (LKP) — alta selectividade
# ═══════════════════════════════════════════════════════════════
QUERIES_LOOKUP = [
    {"id": "LKP-01", "genero": "lookup", "fonte_alvo": "transacoes",
     "nome": "Lookup de cliente especifico",
     "sql": "SELECT * FROM {t} WHERE cliente_id='CLI00012345'",
     "filtro_cols": ["cliente_id"], "sop_features": []},
    {"id": "LKP-02", "genero": "lookup", "fonte_alvo": "transacoes",
     "nome": "Lookup de produto especifico",
     "sql": "SELECT * FROM {t} WHERE produto_id='PRD0001234'",
     "filtro_cols": ["produto_id"], "sop_features": []},
    {"id": "LKP-03", "genero": "lookup", "fonte_alvo": "transacoes",
     "nome": "Transacoes de cliente canceladas",
     "sql": "SELECT * FROM {t} WHERE cliente_id='CLI00054321' AND estado='Cancelada'",
     "filtro_cols": ["cliente_id", "estado"], "sop_features": ["estado_Concluida"]},
    {"id": "LKP-04", "genero": "lookup", "fonte_alvo": "transacoes",
     "nome": "Lookup de transacao por ID",
     "sql": "SELECT * FROM {t} WHERE registo_id='TRX0000012345'",
     "filtro_cols": ["registo_id"], "sop_features": []},
    {"id": "LKP-05", "genero": "lookup", "fonte_alvo": "transacoes",
     "nome": "Multiplos produtos (lista de IDs)",
     "sql": "SELECT produto_id, COUNT(*) FROM {t} WHERE produto_id IN ('PRD0000001','PRD0000002','PRD0000003') GROUP BY produto_id",
     "filtro_cols": ["produto_id"], "sop_features": []},
    {"id": "LKP-06", "genero": "lookup", "fonte_alvo": "transacoes",
     "nome": "Cliente numa regiao especifica",
     "sql": "SELECT * FROM {t} WHERE cliente_id='CLI00099999' AND regiao='Porto'",
     "filtro_cols": ["cliente_id", "regiao"], "sop_features": ["regiao_Porto"]},
    {"id": "LKP-07", "genero": "lookup", "fonte_alvo": "transacoes",
     "nome": "Cliente E produto especificos (caso do indice composto)",
     # Filtra pelos DOIS IDs de alta cardinalidade em conjunto. E a query
     # que exercita o ART index composto (cliente_id, produto_id): o DuckDB
     # pode usar o indice para resolver o par exacto em vez de varrer a
     # tabela. Sem uma query como esta, o indice composto nao tem caso de uso
     # e so acrescenta custo de construcao — por isso ela existe.
     "sql": "SELECT * FROM {t} WHERE cliente_id='CLI00012345' AND produto_id='PRD0001234'",
     "filtro_cols": ["cliente_id", "produto_id"], "sop_features": []},
]

# ═══════════════════════════════════════════════════════════════
# GENERO 3: RANGE (RNG) — intervalos numericos
# ═══════════════════════════════════════════════════════════════
QUERIES_RANGE = [
    {"id": "RNG-01", "genero": "range", "fonte_alvo": "transacoes",
     "nome": "Transacoes de valor alto (>500)",
     "sql": "SELECT COUNT(*), AVG(valor_total) FROM {t} WHERE valor_total > 500",
     "filtro_cols": ["valor_total"], "sop_features": ["valor_gt500"]},
    {"id": "RNG-02", "genero": "range", "fonte_alvo": "transacoes",
     "nome": "Transacoes de valor medio (100-500)",
     "sql": "SELECT COUNT(*), SUM(valor_total) FROM {t} WHERE valor_total BETWEEN 100 AND 500",
     "filtro_cols": ["valor_total"], "sop_features": []},
    {"id": "RNG-03", "genero": "range", "fonte_alvo": "transacoes",
     "nome": "Transacoes de valor muito alto (>1000)",
     "sql": "SELECT COUNT(*), AVG(valor_total) FROM {t} WHERE valor_total > 1000",
     "filtro_cols": ["valor_total"], "sop_features": ["valor_gt500"]},
    {"id": "RNG-04", "genero": "range", "fonte_alvo": "transacoes",
     "nome": "Quantidade elevada (>3 unidades)",
     "sql": "SELECT categoria, COUNT(*) FROM {t} WHERE quantidade > 3 GROUP BY categoria",
     "filtro_cols": ["quantidade"], "sop_features": []},
    {"id": "RNG-05", "genero": "range", "fonte_alvo": "transacoes",
     "nome": "Transacoes com desconto significativo (>=15%)",
     "sql": "SELECT COUNT(*), AVG(valor_total) FROM {t} WHERE desconto >= 0.15",
     "filtro_cols": ["desconto"], "sop_features": []},
    {"id": "RNG-06", "genero": "range", "fonte_alvo": "transacoes",
     "nome": "Valor alto numa categoria especifica",
     "sql": "SELECT COUNT(*) FROM {t} WHERE valor_total > 800 AND categoria='Electronica'",
     "filtro_cols": ["valor_total", "categoria"], "sop_features": ["valor_gt500", "cat_Electronica"]},
]

# ═══════════════════════════════════════════════════════════════
# GENERO 4: MULTIDIMENSIONAL (MDIM) — 2+ filtros simultaneos
# ═══════════════════════════════════════════════════════════════
QUERIES_MULTIDIM = [
    {"id": "MDIM-01", "genero": "multidim", "fonte_alvo": "transacoes",
     "nome": "Ano + regiao",
     "sql": "SELECT COUNT(*), SUM(valor_total) FROM {t} WHERE ano=2023 AND regiao='Porto'",
     "filtro_cols": ["ano", "regiao"], "sop_features": ["ano_2023", "regiao_Porto"]},
    {"id": "MDIM-02", "genero": "multidim", "fonte_alvo": "transacoes",
     "nome": "Mes + categoria",
     "sql": "SELECT COUNT(*) FROM {t} WHERE mes IN (11,12) AND categoria='Electronica'",
     "filtro_cols": ["mes", "categoria"], "sop_features": ["mes_nov_dez", "cat_Electronica"]},
    {"id": "MDIM-03", "genero": "multidim", "fonte_alvo": "transacoes",
     "nome": "Regiao + estado + categoria (3D)",
     "sql": "SELECT COUNT(*) FROM {t} WHERE regiao='Lisboa' AND estado='Concluida' AND categoria='Electronica'",
     "filtro_cols": ["regiao", "estado", "categoria"],
     "sop_features": ["regiao_Lisboa", "estado_Concluida", "cat_Electronica"]},
    {"id": "MDIM-04", "genero": "multidim", "fonte_alvo": "transacoes",
     "nome": "Estado + metodo pagamento",
     "sql": "SELECT COUNT(*) FROM {t} WHERE estado='Concluida' AND metodo_pagamento='MBWay'",
     "filtro_cols": ["estado", "metodo_pagamento"], "sop_features": ["estado_Concluida", "pag_MBWay"]},
    {"id": "MDIM-05", "genero": "multidim", "fonte_alvo": "transacoes",
     "nome": "Categoria + estado",
     "sql": "SELECT COUNT(*) FROM {t} WHERE categoria='Moda' AND estado='Concluida'",
     "filtro_cols": ["categoria", "estado"], "sop_features": ["cat_Moda", "estado_Concluida"]},
    {"id": "MDIM-06", "genero": "multidim", "fonte_alvo": "transacoes",
     "nome": "Ano + categoria + valor",
     "sql": "SELECT COUNT(*) FROM {t} WHERE ano=2024 AND categoria='Electronica' AND valor_total > 300",
     "filtro_cols": ["ano", "categoria", "valor_total"],
     "sop_features": ["ano_2024", "cat_Electronica", "valor_gt500"]},
    {"id": "MDIM-07", "genero": "multidim", "fonte_alvo": "transacoes",
     "nome": "Regiao + metodo pagamento (cruzamento comportamento)",
     "sql": "SELECT regiao, metodo_pagamento, COUNT(*) FROM {t} WHERE regiao IN ('Lisboa','Porto') GROUP BY regiao, metodo_pagamento",
     "filtro_cols": ["regiao"], "sop_features": ["regiao_Lisboa", "regiao_Porto"]},
    {"id": "MDIM-08", "genero": "multidim", "fonte_alvo": "transacoes",
     "nome": "Trimestre + regiao + estado",
     "sql": "SELECT regiao, COUNT(*) FROM {t} WHERE mes BETWEEN 10 AND 12 AND regiao='Lisboa' AND estado='Concluida' GROUP BY regiao",
     "filtro_cols": ["mes", "regiao", "estado"],
     "sop_features": ["mes_nov_dez", "regiao_Lisboa", "estado_Concluida"]},
]

# ═══════════════════════════════════════════════════════════════
# GENERO 5: TEMPORAL (TMP) — filtros e agregacoes temporais
# ═══════════════════════════════════════════════════════════════
QUERIES_TEMPORAL = [
    {"id": "TMP-01", "genero": "temporal", "fonte_alvo": "transacoes",
     "nome": "Pico de vendas (Nov/Dez)",
     "sql": "SELECT COUNT(*), SUM(valor_total) FROM {t} WHERE mes IN (11, 12)",
     "filtro_cols": ["mes"], "sop_features": ["mes_nov_dez"]},
    {"id": "TMP-02", "genero": "temporal", "fonte_alvo": "transacoes",
     "nome": "Mes especifico (Janeiro)",
     "sql": "SELECT COUNT(*) FROM {t} WHERE mes=1",
     "filtro_cols": ["mes"], "sop_features": []},
    {"id": "TMP-03", "genero": "temporal", "fonte_alvo": "transacoes",
     "nome": "Ano completo (2023)",
     "sql": "SELECT mes, COUNT(*) FROM {t} WHERE ano=2023 GROUP BY mes ORDER BY mes",
     "filtro_cols": ["ano"], "sop_features": ["ano_2023"]},
    {"id": "TMP-04", "genero": "temporal", "fonte_alvo": "transacoes",
     "nome": "Comparacao Q4 multi-ano",
     "sql": "SELECT ano, mes, SUM(valor_total) FROM {t} WHERE mes BETWEEN 10 AND 12 AND ano IN (2022,2023,2024) GROUP BY ano, mes ORDER BY ano, mes",
     "filtro_cols": ["mes", "ano"], "sop_features": ["mes_nov_dez"]},
    {"id": "TMP-05", "genero": "temporal", "fonte_alvo": "transacoes",
     "nome": "Primeiro semestre 2024",
     "sql": "SELECT COUNT(*), SUM(valor_total) FROM {t} WHERE ano=2024 AND mes <= 6",
     "filtro_cols": ["ano", "mes"], "sop_features": ["ano_2024"]},
    {"id": "TMP-06", "genero": "temporal", "fonte_alvo": "transacoes",
     "nome": "Evolucao anual de receita",
     "sql": "SELECT ano, SUM(valor_total) AS receita, COUNT(*) AS n FROM {t} GROUP BY ano ORDER BY ano",
     "filtro_cols": [], "sop_features": []},
]

# ═══════════════════════════════════════════════════════════════
# GENERO 6: TEXTO / FONTE-ESPECIFICA (TXT)
# Queries que exploram campos especificos das fontes streaming/reviews
# ═══════════════════════════════════════════════════════════════
QUERIES_FONTE = [
    {"id": "TXT-01", "genero": "texto", "fonte_alvo": "streaming",
     "nome": "Eventos por fonte de origem",
     "sql": "SELECT _fonte, COUNT(*) AS n FROM {t} GROUP BY _fonte",
     "filtro_cols": ["_fonte"], "sop_features": []},
    {"id": "TXT-02", "genero": "texto", "fonte_alvo": "streaming",
     "nome": "Apenas eventos de streaming",
     "sql": "SELECT regiao, COUNT(*) FROM {t} WHERE _fonte='streaming' GROUP BY regiao",
     "filtro_cols": ["_fonte"], "sop_features": ["fonte_streaming"]},
    {"id": "TXT-03", "genero": "texto", "fonte_alvo": "reviews",
     "nome": "Apenas reviews (nao estruturado)",
     "sql": "SELECT categoria, COUNT(*) FROM {t} WHERE _fonte='nao_estruturado' GROUP BY categoria",
     "filtro_cols": ["_fonte"], "sop_features": ["fonte_reviews"]},
    {"id": "TXT-04", "genero": "texto", "fonte_alvo": "transacoes",
     "nome": "Comparacao volume por fonte",
     "sql": "SELECT _fonte, COUNT(*) AS n, AVG(valor_total) AS valor_medio FROM {t} GROUP BY _fonte",
     "filtro_cols": ["_fonte"], "sop_features": []},
    {"id": "TXT-05", "genero": "texto", "fonte_alvo": "transacoes",
     "nome": "Batch vs streaming numa regiao",
     "sql": "SELECT _fonte, COUNT(*) FROM {t} WHERE regiao='Lisboa' AND _fonte IN ('batch','streaming') GROUP BY _fonte",
     "filtro_cols": ["_fonte", "regiao"], "sop_features": ["regiao_Lisboa", "fonte_batch", "fonte_streaming"]},
    {"id": "TXT-06", "genero": "texto", "fonte_alvo": "transacoes",
     "nome": "Registos sem cliente (reviews anonimos)",
     "sql": "SELECT COUNT(*) FROM {t} WHERE cliente_id IS NULL",
     "filtro_cols": ["cliente_id"], "sop_features": []},
]

# ═══════════════════════════════════════════════════════════════
# GENERO 7: HAVING (HAV) — agregacao com filtro pos-agregacao
# ═══════════════════════════════════════════════════════════════
QUERIES_HAVING = [
    {"id": "HAV-01", "genero": "having", "fonte_alvo": "transacoes",
     "nome": "Regioes com receita acima de limiar",
     "sql": "SELECT regiao, SUM(valor_total) AS receita FROM {t} GROUP BY regiao HAVING SUM(valor_total) > 1000000 ORDER BY receita DESC",
     "filtro_cols": [], "sop_features": []},
    {"id": "HAV-02", "genero": "having", "fonte_alvo": "transacoes",
     "nome": "Produtos com mais de 100 vendas",
     "sql": "SELECT produto_id, COUNT(*) AS n FROM {t} GROUP BY produto_id HAVING COUNT(*) > 100 ORDER BY n DESC",
     "filtro_cols": [], "sop_features": []},
    {"id": "HAV-03", "genero": "having", "fonte_alvo": "transacoes",
     "nome": "Clientes com ticket medio elevado",
     "sql": "SELECT cliente_id, AVG(valor_total) AS ticket FROM {t} GROUP BY cliente_id HAVING AVG(valor_total) > 800 ORDER BY ticket DESC LIMIT 50",
     "filtro_cols": [], "sop_features": []},
    {"id": "HAV-04", "genero": "having", "fonte_alvo": "transacoes",
     "nome": "Categorias populares por mes",
     "sql": "SELECT mes, categoria, COUNT(*) AS n FROM {t} GROUP BY mes, categoria HAVING COUNT(*) > 5000 ORDER BY n DESC",
     "filtro_cols": [], "sop_features": []},
]

# ═══════════════════════════════════════════════════════════════
# GENERO 8: ORDENACAO PESADA (ORD) — top-N sobre toda a tabela
# Testa se os dados estao bem ordenados fisicamente (Z-order, CompSort)
# ═══════════════════════════════════════════════════════════════
QUERIES_ORDENACAO = [
    {"id": "ORD-01", "genero": "ordenacao", "fonte_alvo": "transacoes",
     "nome": "Top 100 transacoes por valor (scan completo)",
     "sql": "SELECT registo_id, valor_total, regiao FROM {t} ORDER BY valor_total DESC LIMIT 100",
     "filtro_cols": [], "sop_features": []},
    {"id": "ORD-02", "genero": "ordenacao", "fonte_alvo": "transacoes",
     "nome": "Transacoes ordenadas por data e valor",
     "sql": "SELECT registo_id, timestamp, valor_total FROM {t} ORDER BY ano DESC, mes DESC, valor_total DESC LIMIT 200",
     "filtro_cols": [], "sop_features": []},
    {"id": "ORD-03", "genero": "ordenacao", "fonte_alvo": "transacoes",
     "nome": "Menores valores numa categoria",
     "sql": "SELECT registo_id, valor_total FROM {t} WHERE categoria='Electronica' ORDER BY valor_total ASC LIMIT 50",
     "filtro_cols": ["categoria"], "sop_features": ["cat_Electronica"]},
]

# ═══════════════════════════════════════════════════════════════
# GENERO 9: FUNCOES DE JANELA (WIN) — rankings e running totals
# ═══════════════════════════════════════════════════════════════
QUERIES_JANELA = [
    {"id": "WIN-01", "genero": "janela", "fonte_alvo": "transacoes",
     "nome": "Ranking de produtos por receita dentro de cada regiao",
     "sql": "SELECT regiao, produto_id, receita, RANK() OVER (PARTITION BY regiao ORDER BY receita DESC) AS rank FROM (SELECT regiao, produto_id, SUM(valor_total) AS receita FROM {t} GROUP BY regiao, produto_id) sub QUALIFY rank <= 5",
     "filtro_cols": [], "sop_features": []},
    {"id": "WIN-02", "genero": "janela", "fonte_alvo": "transacoes",
     "nome": "Receita acumulada por mes (running total)",
     "sql": "SELECT ano, mes, receita, SUM(receita) OVER (PARTITION BY ano ORDER BY mes) AS acumulado FROM (SELECT ano, mes, SUM(valor_total) AS receita FROM {t} GROUP BY ano, mes) sub ORDER BY ano, mes",
     "filtro_cols": [], "sop_features": []},
    {"id": "WIN-03", "genero": "janela", "fonte_alvo": "transacoes",
     "nome": "Percentil de valor por categoria",
     "sql": "SELECT categoria, valor_total, NTILE(4) OVER (PARTITION BY categoria ORDER BY valor_total) AS quartil FROM {t} WHERE categoria='Moda' LIMIT 1000",
     "filtro_cols": ["categoria"], "sop_features": ["cat_Moda"]},
]

# ═══════════════════════════════════════════════════════════════
# GENERO 10: TEXTO/REVIEWS (REV) — pesquisa em campos nao estruturados
# ═══════════════════════════════════════════════════════════════
QUERIES_REVIEWS = [
    {"id": "REV-01", "genero": "reviews", "fonte_alvo": "reviews",
     "nome": "Pesquisa keyword 'defeito' no texto",
     "sql": "SELECT COUNT(*) FROM {t} WHERE _fonte='nao_estruturado' AND texto ILIKE '%defeito%'",
     "filtro_cols": ["_fonte", "texto"], "sop_features": ["fonte_reviews"]},
    {"id": "REV-02", "genero": "reviews", "fonte_alvo": "reviews",
     "nome": "Pesquisa keyword 'rapida' (entrega)",
     "sql": "SELECT COUNT(*) FROM {t} WHERE _fonte='nao_estruturado' AND texto ILIKE '%rapida%'",
     "filtro_cols": ["_fonte", "texto"], "sop_features": ["fonte_reviews"]},
    {"id": "REV-03", "genero": "reviews", "fonte_alvo": "reviews",
     "nome": "Pesquisa keyword 'satisfeito' (positivo)",
     "sql": "SELECT COUNT(*) FROM {t} WHERE _fonte='nao_estruturado' AND texto ILIKE '%satisfeito%'",
     "filtro_cols": ["_fonte", "texto"], "sop_features": ["fonte_reviews"]},
    {"id": "REV-04", "genero": "reviews", "fonte_alvo": "reviews",
     "nome": "Pesquisa keyword 'recomendo' por produto",
     "sql": "SELECT produto_id, COUNT(*) AS n FROM {t} WHERE _fonte='nao_estruturado' AND texto ILIKE '%recomendo%' GROUP BY produto_id ORDER BY n DESC LIMIT 20",
     "filtro_cols": ["_fonte", "texto"], "sop_features": ["fonte_reviews"]},
    {"id": "REV-05", "genero": "reviews", "fonte_alvo": "reviews",
     "nome": "Pesquisa multi-keyword (preco ou caro)",
     "sql": "SELECT COUNT(*) FROM {t} WHERE _fonte='nao_estruturado' AND (texto ILIKE '%preco%' OR texto ILIKE '%caro%')",
     "filtro_cols": ["_fonte", "texto"], "sop_features": ["fonte_reviews"]},
    {"id": "REV-06", "genero": "reviews", "fonte_alvo": "reviews",
     "nome": "Reviews que NAO mencionam keyword",
     "sql": "SELECT COUNT(*) FROM {t} WHERE _fonte='nao_estruturado' AND texto NOT ILIKE '%entrega%'",
     "filtro_cols": ["_fonte", "texto"], "sop_features": ["fonte_reviews"]},
    {"id": "REV-07", "genero": "reviews", "fonte_alvo": "reviews",
     "nome": "Reviews com titulo preenchido (campo esparso)",
     "sql": "SELECT COUNT(*) FROM {t} WHERE _fonte='nao_estruturado' AND titulo IS NOT NULL",
     "filtro_cols": ["_fonte", "titulo"], "sop_features": ["fonte_reviews"]},
    {"id": "REV-08", "genero": "reviews", "fonte_alvo": "reviews",
     "nome": "Keyword com filtro temporal",
     "sql": "SELECT mes, COUNT(*) AS n FROM {t} WHERE _fonte='nao_estruturado' AND texto ILIKE '%qualidade%' GROUP BY mes ORDER BY mes",
     "filtro_cols": ["_fonte", "texto", "mes"], "sop_features": ["fonte_reviews"]},
]

# ═══════════════════════════════════════════════════════════════
# GENERO 11: STREAMING (STR) — campos especificos do stream
# ═══════════════════════════════════════════════════════════════
QUERIES_STREAMING = [
    {"id": "STR-01", "genero": "streaming", "fonte_alvo": "streaming",
     "nome": "Eventos por canal",
     "sql": "SELECT canal, COUNT(*) AS n FROM {t} WHERE _fonte='streaming' GROUP BY canal ORDER BY n DESC",
     "filtro_cols": ["_fonte", "canal"], "sop_features": ["fonte_streaming"]},
    {"id": "STR-02", "genero": "streaming", "fonte_alvo": "streaming",
     "nome": "Late arrivals (eventos atrasados)",
     "sql": "SELECT COUNT(*) FROM {t} WHERE _fonte='streaming' AND is_late_arrival='true'",
     "filtro_cols": ["_fonte", "is_late_arrival"], "sop_features": ["fonte_streaming", "late_arrival"]},
    {"id": "STR-03", "genero": "streaming", "fonte_alvo": "streaming",
     "nome": "Valor medio por canal mobile",
     "sql": "SELECT canal, AVG(valor_total) AS valor_medio FROM {t} WHERE _fonte='streaming' AND canal IN ('app_ios','app_android') GROUP BY canal",
     "filtro_cols": ["_fonte", "canal"], "sop_features": ["fonte_streaming", "canal_mobile"]},
    {"id": "STR-04", "genero": "streaming", "fonte_alvo": "streaming",
     "nome": "Late arrivals por regiao",
     "sql": "SELECT regiao, COUNT(*) AS atrasados FROM {t} WHERE _fonte='streaming' AND is_late_arrival='true' GROUP BY regiao ORDER BY atrasados DESC",
     "filtro_cols": ["_fonte", "is_late_arrival", "regiao"], "sop_features": ["fonte_streaming", "late_arrival"]},
]

# ═══════════════════════════════════════════════════════════════
# CATALOGO COMPLETO
# ═══════════════════════════════════════════════════════════════
QUERIES_BASE = (
    QUERIES_AGREGACAO +   # 8
    QUERIES_LOOKUP +      # 7
    QUERIES_RANGE +       # 6
    QUERIES_MULTIDIM +    # 8
    QUERIES_TEMPORAL +    # 6
    QUERIES_FONTE +       # 6
    QUERIES_HAVING +      # 4
    QUERIES_ORDENACAO +   # 3
    QUERIES_JANELA +      # 3
    QUERIES_REVIEWS +     # 8
    QUERIES_STREAMING     # 4
)  # Total: 63

# ═══════════════════════════════════════════════════════════════
# QUERIES ESPECIFICAS POR BOTTLENECK
# (repetidas/intensificadas para expor cada problema)
# ═══════════════════════════════════════════════════════════════
QUERIES_EXTRAS = {
    "bt_g1": [
        # Skew temporal — queries que sofrem com partições desiguais
        {"id": "BT1-01", "genero": "temporal", "fonte_alvo": "transacoes",
         "nome": "Scan cross-mes (afectado por skew)",
         "sql": "SELECT mes, COUNT(*) FROM {t} GROUP BY mes ORDER BY mes",
         "filtro_cols": [], "sop_features": []},
        {"id": "BT1-02", "genero": "temporal", "fonte_alvo": "transacoes",
         "nome": "Mes de pico vs mes fraco",
         "sql": "SELECT COUNT(*) FROM {t} WHERE mes=12",
         "filtro_cols": ["mes"], "sop_features": ["mes_nov_dez"]},
    ],
    "bt_g2": [
        # Workload repetitivo — o mesmo filtro varias vezes
        {"id": "BT2-01", "genero": "multidim", "fonte_alvo": "transacoes",
         "nome": "Workload dominante repetido",
         "sql": "SELECT COUNT(*), SUM(valor_total) FROM {t} WHERE regiao='Lisboa' AND estado='Concluida' AND categoria='Electronica'",
         "filtro_cols": ["regiao", "estado", "categoria"],
         "sop_features": ["regiao_Lisboa", "estado_Concluida", "cat_Electronica"]},
    ],
    "bt_g3": [
        # Cardinalidade — lookups por ID de alta cardinalidade
        {"id": "BT3-01", "genero": "lookup", "fonte_alvo": "transacoes",
         "nome": "Lookup produto (alta cardinalidade)",
         "sql": "SELECT COUNT(*), SUM(valor_total) FROM {t} WHERE produto_id='PRD0001234'",
         "filtro_cols": ["produto_id"], "sop_features": []},
    ],
    "bt_g4": [
        # Multi-dimensional — filtros 2D simultaneos
        {"id": "BT4-01", "genero": "multidim", "fonte_alvo": "transacoes",
         "nome": "Filtro 2D ano+regiao",
         "sql": "SELECT COUNT(*) FROM {t} WHERE ano=2023 AND regiao='Porto'",
         "filtro_cols": ["ano", "regiao"], "sop_features": ["ano_2023", "regiao_Porto"]},
        {"id": "BT4-02", "genero": "multidim", "fonte_alvo": "transacoes",
         "nome": "Filtro 2D mes+categoria",
         "sql": "SELECT COUNT(*) FROM {t} WHERE mes IN (11,12) AND categoria='Electronica'",
         "filtro_cols": ["mes", "categoria"], "sop_features": ["mes_nov_dez", "cat_Electronica"]},
    ],
}

# ═══════════════════════════════════════════════════════════════
# CLASSIFICACAO DE QUERIES
# ═══════════════════════════════════════════════════════════════
# tipo_acesso:
#   skippable  — tem filtro que permite partition pruning / data skipping
#   full_scan  — varre a tabela toda (agregacao global, ordenacao, janela)
# perfil_latencia:
#   normal     — latencia tipica
#   pesada     — funcoes de janela e ordenacao pesada (dominam o tempo)

# Generos cujas queries sao full-scan por natureza (sem filtro de pruning)
GENEROS_FULL_SCAN = {"agregacao", "having", "ordenacao", "janela"}
# Generos com latencia pesada (reportados em separado)
GENEROS_PESADOS   = {"janela", "ordenacao"}

def _tem_filtro_where(sql):
    """Heuristica: a query tem clausula WHERE com predicado de coluna?"""
    return " WHERE " in sql.upper()

def classificar_query(q):
    """
    Devolve (tipo_acesso, perfil_latencia) para uma query.
    Uma query e skippable se:
      - nao pertence a um genero full-scan por natureza, E
      - tem filtro WHERE sobre alguma coluna
    Caso contrario e full_scan.
    """
    genero = q.get("genero", "")
    tem_where = _tem_filtro_where(q["sql"])
    tem_filtros = bool(q.get("filtro_cols"))

    if genero in GENEROS_FULL_SCAN and not tem_filtros:
        tipo = "full_scan"
    elif tem_where and tem_filtros:
        tipo = "skippable"
    else:
        tipo = "full_scan"

    perfil = "pesada" if genero in GENEROS_PESADOS else "normal"
    return tipo, perfil

def enriquecer(q):
    """Adiciona tipo_acesso e perfil_latencia a uma query (idempotente)."""
    if "tipo_acesso" not in q or "perfil_latencia" not in q:
        tipo, perfil = classificar_query(q)
        q = {**q, "tipo_acesso": tipo, "perfil_latencia": perfil}
    return q

# ═══════════════════════════════════════════════════════════════
# API
# ═══════════════════════════════════════════════════════════════

def queries_para_dataset(nome):
    """Devolve as queries base + extras, cada uma enriquecida com
    tipo_acesso (skippable/full_scan) e perfil_latencia (normal/pesada)."""
    todas = QUERIES_BASE + QUERIES_EXTRAS.get(nome, [])
    return [enriquecer(q) for q in todas]

def queries_por_genero(genero):
    """Filtra queries por genero."""
    return [q for q in QUERIES_BASE if q["genero"] == genero]

def resumo_catalogo():
    """Devolve um resumo do catalogo por genero."""
    from collections import Counter
    generos = Counter(q["genero"] for q in QUERIES_BASE)
    return dict(generos)

if __name__ == "__main__":
    print("Catalogo de queries")
    print("=" * 40)
    print(f"Total base: {len(QUERIES_BASE)} queries")
    for genero, n in resumo_catalogo().items():
        print(f"  {genero:15s}: {n}")
    print(f"\nExtras por bottleneck:")
    for bt, qs in QUERIES_EXTRAS.items():
        print(f"  {bt}: {len(qs)} queries")
