# DataLakes

Boa escolha. O ponto de partida é preparar o ambiente — uma vez que isso esteja a funcionar, todo o resto (geração de dados, particionamento, indexação) é construído em cima.Vou criar um guia de setup completo e os scripts de arranque para teres tudo a funcionar rapidamente.O ambiente aqui não tem acesso à internet, mas vou criar-te todos os ficheiros prontos a usar no teu computador. Aqui está o plano em 4 passos:Tens aqui o projecto completo. A ordem de execução é simples:

```bash
# 1. Instalar dependências (uma vez só)
pip install pyspark==3.5.1 delta-spark==3.2.0 faker duckdb pandas pyarrow

# 2. Executar pela ordem dos números
python 01_setup_spark.py          # confirma que tudo arranca
python 02_gerador_batch.py        # ~1M transacções + clientes + produtos
python 03_gerador_streaming.py    # 100k eventos em micro-batches
python 04_gerador_nao_estruturado.py  # 200k reviews + logs JSON
python 05_criar_zonas_delta.py    # cria as 3 zonas e aplica OPTIMIZE/ZORDER
```

Algumas notas importantes sobre o que foi construído com a dissertação em mente:

O `config.py` tem o skew intencional configurado — Lisboa e Porto dominam com 55% do tráfego, e Electrónica com 35% das vendas. Isso é crucial para a tese porque demonstra que as técnicas de particionamento se comportam de forma diferente com dados uniformes vs dados com skew.

O script `05_criar_zonas_delta.py` já aplica `OPTIMIZE ZORDER BY (regiao, categoria)` e usa `DESCRIBE DETAIL` para extrair métricas de número de ficheiros e tamanho — são exactamente os números que vais citar nos gráficos da tese.

O passo seguinte natural será criar o `06_benchmark_queries.py` onde defines as queries de teste e medes latência antes/depois de cada técnica. Queres que avancemos para isso?

Para consultar os dados — o DuckDB é a forma mais simples. Podes fazer queries SQL directamente sobre os ficheiros Parquet sem nenhuma configuração:

import duckdb
con = duckdb.connect()

```bash
# Consultar zona raw
df = con.execute("""
    SELECT regiao, COUNT(*) as n, SUM(valor_total) as total
    FROM read_parquet('data/raw/transacoes/*.parquet')
    GROUP BY regiao
    ORDER BY total DESC
""").df()
print(df)

# Consultar zona curated (com partition pruning automático)
df = con.execute("""
    SELECT mes, SUM(valor_total) as volume
    FROM read_parquet('data/curated/transacoes/**/*.parquet', hive_partitioning=true)
    WHERE ano = 2024
    GROUP BY mes ORDER BY mes
""").df()
print(df)
```

O DuckDB usa automaticamente o partition pruning — quando filtras WHERE ano = 2024 ele só lê as pastas ano=2024/ e ignora as restantes. Isso é exactamente o que vais medir na dissertação.
Para as técnicas de particionamento e indexação — cria um novo script dedicado, por exemplo 06_tecnicas_avancadas.py. O script 05 deve ficar como o pipeline de ingestão base. Separar é melhor por três razões: podes correr cada técnica de forma independente, comparam-se os resultados entre runs, e a estrutura fica mais clara para a dissertação.
