# Lago de Dados — Setup Delta Lake + Spark

## Pré-requisitos
- Python 3.9+
- Java 11 ou 17 (obrigatório para o Spark)
- 8 GB RAM recomendados

## Instalação (uma vez só)

```bash
pip install pyspark==3.5.1 delta-spark==3.2.0 faker duckdb pandas pyarrow
```

Verificar Java:
```bash
java -version   # deve mostrar 11 ou 17
```

Se não tiveres Java:
- macOS:  brew install openjdk@17
- Ubuntu: sudo apt install openjdk-17-jdk
- Windows: https://adoptium.net

## Estrutura do projecto

```
datalake_dissertacao/
├── README.md
├── config.py                  # configurações centrais
├── 01_setup_spark.py          # testar se tudo funciona
├── 02_gerador_batch.py        # fonte batch (histórico clientes/produtos)
├── 03_gerador_streaming.py    # fonte streaming (transações em tempo real)
├── 04_gerador_nao_estruturado.py  # fonte não estruturada (reviews + logs)
├── 05_criar_zonas_delta.py    # raw → curated → analytics
└── data/
    ├── raw/
    ├── curated/
    └── analytics/
```

## Ordem de execução

```bash
python 01_setup_spark.py            # confirmar que Spark + Delta arrancam
python 02_gerador_batch.py          # gera dados batch na raw zone
python 03_gerador_streaming.py      # simula stream (sem Kafka, usa microbatch)
python 04_gerador_nao_estruturado.py
python 05_criar_zonas_delta.py      # processa raw → curated → analytics
```
