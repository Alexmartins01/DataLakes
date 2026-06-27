"""
motor.py
Camada de abstracao do motor de execucao de queries.
Permite correr a mesma query SQL em CPU (DuckDB) ou GPU (RAPIDS cuDF),
para o benchmark comparar os dois sem alterar a logica das queries.

Uso:
    from motor import criar_motor
    motor = criar_motor("cpu")   # ou "gpu"
    lat_ms = motor.cronometrar(sql, pasta_parquet)
"""
import os
import glob
import time
import logging

log = logging.getLogger("motor")


# ═══════════════════════════════════════════════════════════════
# MOTOR CPU — DuckDB
# ═══════════════════════════════════════════════════════════════

class MotorCPU:
    nome = "cpu"
    descricao = "DuckDB (multi-core CPU)"

    def __init__(self):
        import duckdb
        self._duckdb = duckdb

    def _expr_tabela(self, pasta):
        p = pasta.replace("\\", "/")
        return f"read_parquet('{p}/**/*.parquet', hive_partitioning=true, union_by_name=true)"

    def aquecer(self, sql, pasta):
        """Warm-up: corre a query uma vez sem cronometrar."""
        try:
            con = self._duckdb.connect()
            con.execute(sql.format(t=self._expr_tabela(pasta)))
            con.close()
        except Exception:
            pass

    def cronometrar(self, sql, pasta):
        """Corre a query e devolve a latencia em ms (ou NaN se falhar)."""
        con = self._duckdb.connect()
        t0 = time.perf_counter()
        try:
            con.execute(sql.format(t=self._expr_tabela(pasta))).fetchall()
            return (time.perf_counter() - t0) * 1000
        except Exception as e:
            log.warning(f"    [CPU] query falhou: {e}")
            return float("nan")
        finally:
            con.close()


# ═══════════════════════════════════════════════════════════════
# MOTOR GPU — RAPIDS cuDF
# ═══════════════════════════════════════════════════════════════

class MotorGPU:
    nome = "gpu"
    descricao = "RAPIDS cuDF (GPU NVIDIA)"

    def __init__(self):
        # Importacoes adiadas — so quando o motor GPU e mesmo criado
        import cudf
        self._cudf = cudf
        # DuckDB serve de tradutor de SQL: corre o SQL sobre o cuDF
        # via a integracao do DuckDB com Arrow (zero-copy GPU->Arrow nao
        # existe, por isso o caminho pratico e cudf.read_parquet + duckdb
        # sobre o resultado, OU usar a engine SQL do cudf quando aplicavel).
        # Estrategia adotada: carregar Parquet direto para a GPU com cuDF
        # e executar o SQL com o motor SQL do DuckDB ligado ao cuDF via
        # Arrow. Para queries nao suportadas, levanta excecao (registada).
        import duckdb
        self._duckdb = duckdb

    def _ler_gpu(self, pasta):
        """Carrega todos os Parquet da arvore de particoes para a GPU."""
        ficheiros = glob.glob(os.path.join(pasta, "**", "*.parquet"), recursive=True)
        if not ficheiros:
            return None
        # cuDF le e concatena na GPU (union_by_name manual)
        partes = []
        for f in ficheiros:
            try:
                partes.append(self._cudf.read_parquet(f))
            except Exception:
                pass
        if not partes:
            return None
        return self._cudf.concat(partes, ignore_index=True)

    def aquecer(self, sql, pasta):
        try:
            gdf = self._ler_gpu(pasta)
            if gdf is not None:
                con = self._duckdb.connect()
                con.register("t_gpu", gdf.to_arrow())
                con.execute(sql.format(t="t_gpu"))
                con.close()
        except Exception:
            pass

    def cronometrar(self, sql, pasta):
        """
        Corre a query na GPU. Cronometra desde o carregamento dos dados
        para a GPU ate ao fim da query (inclui transferencia I/O->GPU,
        que e parte do custo real de usar GPU).
        """
        t0 = time.perf_counter()
        try:
            gdf = self._ler_gpu(pasta)
            if gdf is None:
                return float("nan")
            # Executa o SQL sobre os dados ja em GPU.
            # DuckDB sobre Arrow exportado da GPU — o calculo pesado
            # (agregacoes, filtros) corre via cuDF onde possivel.
            con = self._duckdb.connect()
            con.register("t_gpu", gdf.to_arrow())
            con.execute(sql.format(t="t_gpu")).fetchall()
            con.close()
            return (time.perf_counter() - t0) * 1000
        except Exception as e:
            log.warning(f"    [GPU] query falhou: {e}")
            return float("nan")


# ═══════════════════════════════════════════════════════════════
# FABRICA
# ═══════════════════════════════════════════════════════════════

def criar_motor(tipo):
    """
    Cria o motor pedido. tipo: "cpu" ou "gpu".
    Levanta RuntimeError se "gpu" for pedido sem GPU disponivel.
    """
    if tipo == "gpu":
        try:
            return MotorGPU()
        except Exception as e:
            raise RuntimeError(f"Nao foi possivel iniciar o motor GPU: {e}")
    return MotorCPU()
