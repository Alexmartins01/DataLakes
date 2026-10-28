"""
tecnicas.py
Normalizacao do conjunto de tecnicas de particionamento.

A tecnica QUILTS foi retirada do estudo: na implementacao adotada selecionava
as mesmas colunas e gerava as mesmas particoes que a AQWA, pelo que os seus
resultados eram redundantes. A CompSort, que era a P9, passou a ser a P8.

Os resultados gravados ANTES desta alteracao (bruto_*.csv e validacao_*.csv)
ainda trazem 'P8_QUILTS' e 'P9_CompSort'. A funcao normalizar_tecnicas()
converte-os para a numeracao atual no momento da leitura, de modo que o
scoring e as visualizacoes possam ser regenerados SEM voltar a correr o
benchmark. E idempotente: aplicada a resultados novos, nao altera nada.
"""

# Tecnicas retiradas do estudo (linhas eliminadas na leitura)
TECNICAS_REMOVIDAS = ("P8_QUILTS",)

# Tecnicas renumeradas: nome antigo -> nome atual
TECNICAS_RENOMEADAS = {"P9_CompSort": "P8_CompSort"}

# Ordem canonica atual das tecnicas de particionamento
ORDEM_TECNICAS = ["P1_Range", "P2_Quantis", "P3_Gini", "P4_SOP", "P5_Zorder",
                  "P6_Hilbert", "P7_AQWA", "P8_CompSort"]


def normalizar_tecnicas(df):
    """
    Devolve uma copia do DataFrame sem as tecnicas removidas e com as
    renumeradas ja no nome atual. Atua sobre as colunas 'particao_id' e
    'combinacao' (ex.: 'P9_CompSort_I2_Bitmap' -> 'P8_CompSort_I2_Bitmap'),
    quando existem. A ordem importa: primeiro remove, depois renomeia —
    de outro modo a CompSort renumerada seria confundida com a QUILTS.
    """
    if df is None or len(df) == 0:
        return df
    df = df.copy()

    if "particao_id" in df.columns:
        df = df[~df["particao_id"].isin(TECNICAS_REMOVIDAS)]

    if "combinacao" in df.columns:
        comb = df["combinacao"].astype("string")
        remover = comb.isin(TECNICAS_REMOVIDAS)
        for t in TECNICAS_REMOVIDAS:
            remover = remover | comb.str.startswith(t + "_")
        df = df[~remover.fillna(False).astype(bool)]

    if "particao_id" in df.columns:
        df["particao_id"] = df["particao_id"].replace(TECNICAS_RENOMEADAS)

    if "combinacao" in df.columns:
        for antigo, novo in TECNICAS_RENOMEADAS.items():
            df["combinacao"] = df["combinacao"].str.replace(
                rf"^{antigo}(?=_|$)", novo, regex=True)

    return df.reset_index(drop=True)


def tecnica_retirada(nome):
    """True se 'nome' (id de tecnica ou nome de combinacao/pasta) e de uma tecnica retirada."""
    nome = str(nome)
    return any(nome == t or nome.startswith(t + "_") for t in TECNICAS_REMOVIDAS)


def nome_atual(nome):
    """
    Converte um id de tecnica ou nome de combinacao gravado com a numeracao
    antiga para a atual ('P9_CompSort_I2_Bitmap' -> 'P8_CompSort_I2_Bitmap').
    Nomes ja atuais sao devolvidos sem alteracao.
    """
    nome = str(nome)
    for antigo, novo in TECNICAS_RENOMEADAS.items():
        if nome == antigo or nome.startswith(antigo + "_"):
            return novo + nome[len(antigo):]
    return nome


def resolver_tecnicas(texto, validas=None):
    """
    Converte uma lista escrita pelo utilizador ('P5,P6' ou
    'P5_Zorder,P6_Hilbert') numa lista de ids de tecnicas. Aceita o id
    completo ou so o prefixo. Devolve None quando nao ha filtro (todas).
    """
    validas = list(validas or ORDEM_TECNICAS)
    if texto is None or not str(texto).strip():
        return None
    escolhidas = []
    for t in (x.strip() for x in str(texto).split(",") if x.strip()):
        achadas = [p for p in validas
                   if p.lower() == t.lower() or p.lower().startswith(t.lower() + "_")]
        if len(achadas) != 1:
            raise SystemExit(f"Tecnica desconhecida ou ambigua: '{t}'. "
                             f"Validas: {', '.join(validas)}")
        if achadas[0] not in escolhidas:
            escolhidas.append(achadas[0])
    return escolhidas
