"""
04_gerador_nao_estruturado.py
Gera dados nao estruturados / semi-estruturados:
  - Reviews de texto livre (JSON com schema inconsistente)
  - Logs de navegacao aninhados (JSON nested)
Guarda na raw zone como ficheiros JSON.
"""
import os
import json
import random
import sys
from datetime import datetime, timedelta

import windows_fix  # noqa — corrige HADOOP_HOME no Windows
from faker import Faker

from config import (RAW_PATH, N_REVIEWS, CATEGORIAS, CATEGORIA_WEIGHTS,
                    REGIOES, REGIAO_WEIGHTS)

fake = Faker("pt_PT")
Faker.seed(77)
random.seed(77)

REVIEWS_PATH = os.path.join(RAW_PATH, "reviews")
LOGS_PATH    = os.path.join(RAW_PATH, "logs_navegacao")

# ── Reviews ────────────────────────────────────────────────

def gerar_review(i: int) -> dict:
    """
    Schema INTENCIALMENTE INCONSISTENTE entre registos —
    para testar robustez da indexacao em dados nao estruturados.
    """
    categoria = random.choices(CATEGORIAS, weights=CATEGORIA_WEIGHTS)[0]
    rating    = random.choices([1,2,3,4,5], weights=[0.05,0.08,0.15,0.32,0.40])[0]

    review = {
        "review_id":   f"REV{i:09d}",
        "produto_id":  f"PRD{random.randint(0, 9999):07d}",
        "cliente_id":  f"CLI{random.randint(0, 99999):08d}",
        "categoria":   categoria,
        "rating":      rating,
        "data":        fake.date_between(start_date="-2y", end_date="today").isoformat(),
        "texto":       fake.paragraph(nb_sentences=random.randint(2, 8)),
    }

    # Campos opcionais (schema inconsistente — só alguns registos têm)
    if random.random() < 0.6:
        review["titulo"] = fake.sentence(nb_words=random.randint(3, 8))

    if random.random() < 0.4:
        review["tags"] = random.sample(
            ["entrega rápida", "bom preço", "qualidade", "recomendo",
             "dececionante", "perfeito", "frágil", "excelente"],
            k=random.randint(1, 3)
        )

    if random.random() < 0.3:
        review["imagens"] = [
            f"https://cdn.loja.pt/img/{fake.uuid4()}.jpg"
            for _ in range(random.randint(1, 4))
        ]

    if random.random() < 0.25:
        review["resposta_loja"] = {
            "texto": fake.sentence(nb_words=12),
            "data":  fake.date_between(start_date="-1y", end_date="today").isoformat(),
        }

    # Simular sentiment score (campo que pode estar ausente ou em formatos diferentes)
    r = random.random()
    if r < 0.5:
        review["sentiment_score"] = round(random.uniform(-1, 1), 4)
    elif r < 0.7:
        review["sentiment"] = "positivo" if rating >= 4 else ("negativo" if rating <= 2 else "neutro")

    return review

# ── Logs de navegação ───────────────────────────────────────

def gerar_log_sessao(i: int) -> dict:
    """Log de navegacao com estrutura aninhada."""
    cliente_id = f"CLI{random.randint(0, 99999):08d}"
    regiao     = random.choices(REGIOES, weights=REGIAO_WEIGHTS)[0]
    inicio     = datetime(2024, 1, 1) + timedelta(
                    seconds=random.randint(0, 365*24*3600))
    duracao_s  = random.randint(30, 1800)

    n_paginas  = random.randint(1, 20)
    paginas    = []
    t          = inicio
    for _ in range(n_paginas):
        paginas.append({
            "url":         f"/{random.choice(['produto','categoria','pesquisa','carrinho','checkout'])}/"
                           f"{fake.slug()}",
            "tempo_ms":    random.randint(200, 5000),
            "timestamp":   t.isoformat(),
            "acao":        random.choice(["view", "click", "add_cart", "remove_cart", "scroll"]),
        })
        t += timedelta(seconds=random.randint(5, 120))

    log = {
        "sessao_id":   f"SES{i:010d}",
        "cliente_id":  cliente_id,
        "regiao":      regiao,
        "dispositivo": random.choice(["mobile", "desktop", "tablet"]),
        "browser":     random.choice(["Chrome", "Firefox", "Safari", "Edge"]),
        "inicio":      inicio.isoformat(),
        "duracao_segundos": duracao_s,
        "n_paginas":   n_paginas,
        "paginas":     paginas,           # campo nested
        "converteu":   random.random() < 0.12,
    }

    # Campos opcionais
    if random.random() < 0.5:
        log["utm_source"] = random.choice(["google", "facebook", "email", "direto"])
    if random.random() < 0.3:
        log["geoloc"] = {"lat": round(random.uniform(36.9, 41.9), 6),
                          "lon": round(random.uniform(-9.5, -6.2), 6)}
    return log

# ── Main ────────────────────────────────────────────────────

def escrever_jsonl(records: list, path: str):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")

if __name__ == "__main__":
    print("=" * 55)
    print("  Fonte NAO ESTRUTURADA — Reviews e Logs")
    print("=" * 55)

    os.makedirs(REVIEWS_PATH, exist_ok=True)
    os.makedirs(LOGS_PATH,    exist_ok=True)

    # Reviews em chunks de 50k
    CHUNK = 50_000
    n_chunks = N_REVIEWS // CHUNK
    print(f"\n  A gerar {N_REVIEWS:,} reviews ({n_chunks} ficheiros)...")
    for c in range(n_chunks):
        reviews = [gerar_review(c * CHUNK + i) for i in range(CHUNK)]
        path = os.path.join(REVIEWS_PATH, f"reviews_{c:04d}.jsonl")
        escrever_jsonl(reviews, path)
        size_mb = os.path.getsize(path) / 1e6
        print(f"  Chunk {c+1}/{n_chunks} — {size_mb:.1f} MB → {os.path.basename(path)}")

    # Logs de navegacao
    N_LOGS = 100_000
    print(f"\n  A gerar {N_LOGS:,} logs de sessao...")
    logs = [gerar_log_sessao(i) for i in range(N_LOGS)]
    path_logs = os.path.join(LOGS_PATH, "logs_navegacao.jsonl")
    escrever_jsonl(logs, path_logs)
    size_mb = os.path.getsize(path_logs) / 1e6
    print(f"  [OK] Logs guardados: {size_mb:.1f} MB → {path_logs}")

    print(f"\n  Dados nao estruturados completos!")
    print(f"  Reviews: {REVIEWS_PATH}")
    print(f"  Logs:    {LOGS_PATH}")