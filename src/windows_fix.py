"""
windows_fix.py
Importa este módulo no topo de qualquer script que use PySpark no Windows.
    import windows_fix  # noqa
"""
import os
import sys
import logging

# Fix HADOOP_HOME para Windows
if sys.platform == "win32":
    HADOOP_HOME = r"C:\hadoop"
    os.environ["HADOOP_HOME"] = HADOOP_HOME
    os.environ["PATH"] = os.path.join(HADOOP_HOME, "bin") + ";" + os.environ.get("PATH", "")

# Caminho para o ficheiro log4j2.properties (na mesma pasta que este script)
_HERE = os.path.dirname(os.path.abspath(__file__))
_LOG4J = os.path.join(_HERE, "log4j2.properties")

# Suprimir warnings do Java/Spark via opções da JVM
_java_opts = (
    f"-Dlog4j.configurationFile=file:///{_LOG4J.replace(os.sep, '/')}"
    " -Dlog4j2.configurationFile=file:///{}"
    " -Dorg.apache.commons.logging.Log=org.apache.commons.logging.impl.NoOpLog"
).format(_LOG4J.replace(os.sep, "/"))

os.environ["PYSPARK_SUBMIT_ARGS"] = (
    f"--driver-java-options \"{_java_opts}\" pyspark-shell"
)

# Suprimir warnings do Python
logging.getLogger("py4j").setLevel(logging.ERROR)
logging.getLogger("pyspark").setLevel(logging.ERROR)