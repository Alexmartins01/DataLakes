import duckdb
con = duckdb.connect()
sql = "SELECT COUNT(*) FROM read_parquet('data/gold/normal_25x/matrix/P1_Range_I1_ZoneMaps/**/*.parquet', hive_partitioning=true) WHERE cliente_id='CLI00012345' AND produto_id='PRD0001234'"
print(con.execute(sql).df())

