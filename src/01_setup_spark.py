"""
01_setup_spark.py
Verifica se o Spark e o Delta Lake estão correctamente instalados.
Cria uma tabela Delta simples e lê-a de volta.
"""
import os
import sys

# Fix para Windows: Spark precisa do winutils.exe (Hadoop emulado)
# Descarregar de: https://github.com/cdarlint/winutils  (pasta hadoop-3.3.5/bin)
# Colocar em C:\hadoop\bin\winutils.exe  e  C:\hadoop\bin\hadoop.dll
if sys.platform == "win32":
    HADOOP_HOME = r"C:\hadoop"
    if not os.path.exists(os.path.join(HADOOP_HOME, "bin", "winutils.exe")):
        print("=" * 60)
        print("  AVISO: winutils.exe nao encontrado em C:\\hadoop\\bin")
        print("  Descarrega de: https://github.com/cdarlint/winutils")
        print("  Pasta: hadoop-3.3.5/bin  →  coloca em C:\\hadoop\\bin")
        print("=" * 60)
    os.environ["HADOOP_HOME"] = HADOOP_HOME
    os.environ["PATH"] = HADOOP_HOME + r"\bin;" + os.environ.get("PATH", "")

from pyspark.sql import SparkSession
from delta import configure_spark_with_delta_pip
import os

from config import BASE_DIR, DELTA_VERSION, SPARK_VERSION

def criar_spark_session():
    builder = (
        SparkSession.builder
        .appName("dissertacao-data-lake")
        .master("local[*]")   # usa todos os cores da máquina
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.shuffle.partitions", "8")   # reduzir para máquina local
        .config("spark.driver.memory", "4g")
        .config("spark.sql.adaptive.enabled", "true")
    )
    spark = configure_spark_with_delta_pip(
        builder,
        extra_packages=[f"io.delta:delta-spark_2.12:{DELTA_VERSION}"]
    ).getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark

if __name__ == "__main__":
    print("=" * 55)
    print("  Dissertação — Lago de Dados")
    print("  A inicializar Spark + Delta Lake...")
    print("=" * 55)

    spark = criar_spark_session()

    # Teste básico: criar tabela Delta e ler
    test_path = os.path.join(BASE_DIR, "data/_test_delta")
    os.makedirs(test_path, exist_ok=True)

    df = spark.createDataFrame(
        [(1, "Lisboa", 99.9), (2, "Porto", 45.0), (3, "Braga", 120.5)],
        ["id", "regiao", "valor"]
    )
    df.write.format("delta").mode("overwrite").save(test_path)

    df_lido = spark.read.format("delta").load(test_path)
    print("\nTabela Delta criada e lida com sucesso:")
    df_lido.show()

    # Mostrar versão do Delta Log
    from delta.tables import DeltaTable
    dt = DeltaTable.forPath(spark, test_path)
    print("Histórico da tabela Delta:")
    dt.history().select("version", "operation", "timestamp").show()

    print("\n[OK] Spark e Delta Lake estão funcionais!")
    print(f"     Spark: {spark.version}")
    print(f"     Delta: {DELTA_VERSION}")
    print(f"     Dados em: {test_path}")
    spark.stop()
