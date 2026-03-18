"""
02_gerador_batch.py
Gera dados sintéticos estruturados (fonte batch).
"""
import os
import sys
import random
from datetime import datetime, timedelta

import windows_fix  # noqa
import pandas as pd
from faker import Faker

from config import (RAW_PATH, N_CLIENTES, N_PRODUTOS, N_TRANSACOES,
                    REGIOES, REGIAO_WEIGHTS, CATEGORIAS, CATEGORIA_WEIGHTS)

fake = Faker("pt_PT")
Faker.seed(42)
random.seed(42)

def gerar_clientes(n):
    print(f"  A gerar {n:,} clientes...")
    registos = []
    for i in range(n):
        regiao = random.choices(REGIOES, weights=REGIAO_WEIGHTS)[0]
        registos.append({
            "cliente_id":   f"CLI{i:08d}",
            "nome":         fake.name(),
            "email":        fake.email(),
            "regiao":       regiao,
            "cidade":       fake.city(),
            "data_registo": fake.date_between(start_date="-5y", end_date="today"),
            "segmento":     random.choice(["Bronze", "Prata", "Ouro", "Platina"]),
            "idade":        random.randint(18, 75),
        })
    return pd.DataFrame(registos)

def gerar_produtos(n):
    print(f"  A gerar {n:,} produtos...")
    registos = []
    for i in range(n):
        categoria = random.choices(CATEGORIAS, weights=CATEGORIA_WEIGHTS)[0]
        registos.append({
            "produto_id":  f"PRD{i:07d}",
            "nome":        fake.catch_phrase(),
            "categoria":   categoria,
            "preco":       round(random.uniform(5, 2000), 2),
            "stock":       random.randint(0, 500),
            "fornecedor":  fake.company(),
            "data_adicao": fake.date_between(start_date="-3y", end_date="today"),
        })
    return pd.DataFrame(registos)

def gerar_transacoes(n, clientes, produtos):
    cliente_ids     = clientes["cliente_id"].tolist()
    cliente_regioes = dict(zip(clientes["cliente_id"], clientes["regiao"]))
    produto_ids     = produtos["produto_id"].tolist()
    produto_precos  = dict(zip(produtos["produto_id"], produtos["preco"]))
    produto_cats    = dict(zip(produtos["produto_id"], produtos["categoria"]))

    registos = []
    data_inicio = datetime(2022, 1, 1)
    delta_dias  = (datetime(2024, 12, 31) - data_inicio).days

    for i in range(n):
        dt = data_inicio + timedelta(days=random.randint(0, delta_dias))
        if dt.month in [11, 12] and random.random() < 0.6:
            dt = dt.replace(month=random.choice([11, 12]), day=random.randint(1, 28))

        cliente_id = random.choices(cliente_ids, k=1)[0]
        produto_id = random.choices(produto_ids, k=1)[0]
        qtd        = random.randint(1, 5)
        preco_unit = produto_precos[produto_id]
        desconto   = random.choice([0, 0, 0, 0.05, 0.10, 0.15, 0.20])

        registos.append({
            "transacao_id":     f"TRX{i:010d}",
            "cliente_id":       cliente_id,
            "produto_id":       produto_id,
            "regiao":           cliente_regioes[cliente_id],
            "categoria":        produto_cats[produto_id],
            "quantidade":       qtd,
            "preco_unitario":   round(preco_unit, 2),
            "desconto":         desconto,
            "valor_total":      round(preco_unit * qtd * (1 - desconto), 2),
            "timestamp":        dt,
            "ano":              dt.year,
            "mes":              dt.month,
            "dia":              dt.day,
            "metodo_pagamento": random.choice(["MBWay", "Cartao", "MB", "PayPal"]),
            "estado":           random.choices(
                                    ["Concluida", "Cancelada", "Devolvida"],
                                    weights=[0.88, 0.08, 0.04])[0],
        })
    return pd.DataFrame(registos)


if __name__ == "__main__":
    print("=" * 55)
    print("  Fonte BATCH — Gerador Sintético")
    print("=" * 55)

    os.makedirs(os.path.join(RAW_PATH, "clientes"),   exist_ok=True)
    os.makedirs(os.path.join(RAW_PATH, "produtos"),   exist_ok=True)
    os.makedirs(os.path.join(RAW_PATH, "transacoes"), exist_ok=True)

    clientes = gerar_clientes(N_CLIENTES)
    clientes.to_parquet(os.path.join(RAW_PATH, "clientes", "clientes.parquet"), index=False)
    print(f"  [OK] Clientes guardados: {len(clientes):,} registos")

    produtos = gerar_produtos(N_PRODUTOS)
    produtos.to_parquet(os.path.join(RAW_PATH, "produtos", "produtos.parquet"), index=False)
    print(f"  [OK] Produtos guardados: {len(produtos):,} registos")

    # Chunks pequenos para funcionar em qualquer máquina
    CHUNK    = 50_000
    n_chunks = max(1, N_TRANSACOES // CHUNK)
    restante = N_TRANSACOES % CHUNK

    print(f"  A gerar {N_TRANSACOES:,} transacoes em {n_chunks} chunks...")
    for c in range(n_chunks):
        tamanho  = CHUNK if (restante == 0 or c < n_chunks - 1) else restante
        chunk_df = gerar_transacoes(tamanho, clientes, produtos)
        out_path = os.path.join(RAW_PATH, "transacoes", f"transacoes_{c:04d}.parquet")
        chunk_df.to_parquet(out_path, index=False)
        print(f"  [OK] Chunk {c+1}/{n_chunks} guardado ({tamanho:,} linhas)")

    # Tamanho total real
    pasta_trx   = os.path.join(RAW_PATH, "transacoes")
    total_bytes = sum(
        os.path.getsize(os.path.join(pasta_trx, f))
        for f in os.listdir(pasta_trx)
        if f.endswith(".parquet")
    )
    print(f"\n  Batch completo! {total_bytes / 1e6:.1f} MB na raw zone.")
    print(f"  Path: {RAW_PATH}")
