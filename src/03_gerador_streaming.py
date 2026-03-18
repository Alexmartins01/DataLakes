"""
03_gerador_streaming.py
Simula uma fonte de streaming de transacoes em tempo real.
Sem necessidade de Kafka — usa Spark Structured Streaming
com ficheiros JSON como fonte (auto-loader pattern).
Produz micro-batches de eventos na raw zone/stream/.
"""
import os
import json
import time
import random
import sys
from datetime import datetime

import windows_fix  # noqa — corrige HADOOP_HOME no Windows
from faker import Faker

from config import (RAW_PATH, REGIOES, REGIAO_WEIGHTS,
                    CATEGORIAS, CATEGORIA_WEIGHTS,
                    STREAM_EVENTS_PER_BATCH, N_STREAM_BATCHES)

fake = Faker("pt_PT")
Faker.seed(99)
random.seed(99)

STREAM_INPUT_PATH     = os.path.join(RAW_PATH, "stream_input")
STREAM_CHECKPOINT_PATH= os.path.join(RAW_PATH, "stream_checkpoint")

def gerar_evento() -> dict:
    """Gera um evento de transacao em tempo real."""
    regiao   = random.choices(REGIOES, weights=REGIAO_WEIGHTS)[0]
    categoria= random.choices(CATEGORIAS, weights=CATEGORIA_WEIGHTS)[0]
    preco    = round(random.uniform(5, 500), 2)
    qtd      = random.randint(1, 3)

    # Simular pico de trafego: 20% chance de evento duplicado (late arrival)
    is_late  = random.random() < 0.05

    return {
        "evento_id":    fake.uuid4(),
        "cliente_id":   f"CLI{random.randint(0, 99999):08d}",
        "produto_id":   f"PRD{random.randint(0, 9999):07d}",
        "regiao":       regiao,
        "categoria":    categoria,
        "valor":        round(preco * qtd, 2),
        "quantidade":   qtd,
        "timestamp":    datetime.utcnow().isoformat(),
        "canal":        random.choice(["web", "mobile", "app"]),
        "is_late_arrival": is_late,
    }

def emitir_batch(batch_id: int, n_eventos: int):
    """Escreve um ficheiro JSON com n_eventos (simula um micro-batch)."""
    os.makedirs(STREAM_INPUT_PATH, exist_ok=True)
    eventos = [gerar_evento() for _ in range(n_eventos)]
    path = os.path.join(STREAM_INPUT_PATH, f"batch_{batch_id:05d}.json")
    with open(path, "w", encoding="utf-8") as f:
        for ev in eventos:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    return path

def processar_stream_com_spark():
    """
    Lê o stream de ficheiros JSON com Spark Structured Streaming
    e escreve numa tabela Delta em modo append.
    """
    import os as _os, sys as _sys
    if _sys.platform == 'win32':
        _HADOOP = r'C:\hadoop'
        _os.environ['HADOOP_HOME'] = _HADOOP
        _os.environ['PATH'] = _os.path.join(_HADOOP, 'bin') + ';' + _os.environ.get('PATH', '')

    from pyspark.sql import SparkSession
    from pyspark.sql.functions import col, to_timestamp
    from delta import configure_spark_with_delta_pip
    from config import DELTA_VERSION

    builder = (
        SparkSession.builder
        .appName("dissertacao-streaming")
        .master("local[*]")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog",
                "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "4g")
    )
    spark = configure_spark_with_delta_pip(
        builder,
        extra_packages=[f"io.delta:delta-spark_2.12:{DELTA_VERSION}"]
    ).getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    from pyspark.sql.types import (StructType, StructField,
                                   StringType, DoubleType, IntegerType, BooleanType)
    schema = StructType([
        StructField("evento_id",      StringType(),  True),
        StructField("cliente_id",     StringType(),  True),
        StructField("produto_id",     StringType(),  True),
        StructField("regiao",         StringType(),  True),
        StructField("categoria",      StringType(),  True),
        StructField("valor",          DoubleType(),  True),
        StructField("quantidade",     IntegerType(), True),
        StructField("timestamp",      StringType(),  True),
        StructField("canal",          StringType(),  True),
        StructField("is_late_arrival",BooleanType(), True),
    ])

    stream_delta_path = os.path.join(RAW_PATH, "stream_delta")

    df_stream = (
        spark.readStream
        .schema(schema)
        .option("maxFilesPerTrigger", 1)
        .json(STREAM_INPUT_PATH)
    )

    query = (
        df_stream
        .withColumn("ts", to_timestamp(col("timestamp")))
        .writeStream
        .format("delta")
        .outputMode("append")
        .option("checkpointLocation", STREAM_CHECKPOINT_PATH)
        .partitionBy("regiao", "canal")        # particionamento da camada stream
        .start(stream_delta_path)
    )

    print(f"  Stream a processar ficheiros de: {STREAM_INPUT_PATH}")
    print(f"  Tabela Delta em: {stream_delta_path}")
    print(f"  A aguardar {N_STREAM_BATCHES} batches...")

    # Aguarda processamento
    time.sleep(N_STREAM_BATCHES * 2 + 10)
    query.stop()
    spark.stop()
    print("  [OK] Stream processado e guardado em Delta Lake.")

if __name__ == "__main__":
    print("=" * 55)
    print("  Fonte STREAMING — Simulador de Eventos")
    print("=" * 55)

    print(f"\n  Fase 1: Emitir {N_STREAM_BATCHES} batches de {STREAM_EVENTS_PER_BATCH:,} eventos")
    for i in range(N_STREAM_BATCHES):
        path = emitir_batch(i, STREAM_EVENTS_PER_BATCH)
        total = (i + 1) * STREAM_EVENTS_PER_BATCH
        print(f"  Batch {i+1:02d}/{N_STREAM_BATCHES} — {total:,} eventos emitidos → {os.path.basename(path)}")
        time.sleep(0.5)   # simular intervalo entre batches

    print(f"\n  Fase 2: Processar stream com Spark Structured Streaming")
    processar_stream_com_spark()

    total_eventos = N_STREAM_BATCHES * STREAM_EVENTS_PER_BATCH
    print(f"\n  Streaming completo! {total_eventos:,} eventos no lago.")