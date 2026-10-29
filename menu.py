"""
menu.py
Menu interactivo do pipeline do lago de dados.
Colocar na raiz do projecto (ao lado da pasta src/).

Fluxo:
  1. escolher a acao:
       1  Gerar dados        (3 fontes + silver)
       2  Construir matrizes (particoes em disco; escolher quais tecnicas)
       3  Correr benchmark   (escolher quais tecnicas medir)
       4  Scoring + Visualizacoes
  2. escolher o(s) volume(s) de dados (ex.: 25x,5x)
  3. para 2 e 3, escolher as tecnicas de particionamento (ex.: P2,P3,...,P8)
  4. executar e, no fim, voltar ao menu ou sair.

Nas visualizacoes, se forem escolhidos TODOS os volumes, faz tambem a
comparacao entre volumes (scoring --comparar-volumes) por defeito.
"""
import os
import re
import sys
import glob
import importlib.util
import subprocess
from datetime import datetime

RAIZ = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(RAIZ, "src")
RESULTADOS = os.path.join(SRC, "resultados", "completo")
CONFIG_PATH = os.path.join(SRC, "config.py")

# Volumes do estudo (sufixo aplicado ao dataset base).
VOLUMES = ["normal_1x", "normal_5x", "normal_25x"]

# Tecnicas de particionamento (id curto -> id completo).
TECNICAS = ["P1_Range", "P2_Quantis", "P3_Gini", "P4_SOP",
            "P5_Zorder", "P6_Hilbert", "P7_AQWA", "P8_CompSort"]

GERADORES = [
    ("gerar_batch.py",           "Fonte BATCH (transacoes)"),
    ("gerar_streaming.py",       "Fonte STREAMING (eventos)"),
    ("gerar_nao_estruturado.py", "Fonte NAO ESTRUTURADA (reviews)"),
    ("silver.py",                "Unificar as 3 fontes -> Silver"),
]


class C:
    RESET="\033[0m"; BOLD="\033[1m"; DIM="\033[2m"
    CYAN="\033[36m"; GREEN="\033[32m"; YELLOW="\033[33m"
    RED="\033[31m"; BLUE="\033[34m"; MAG="\033[35m"


def limpar():
    os.system("cls" if os.name == "nt" else "clear")


# ═══════════════════════════════════════════════════════════════
# EXECUCAO DE SCRIPTS
# ═══════════════════════════════════════════════════════════════

def correr_script(ficheiro, descricao, args_extra=None, env_extra=None):
    caminho = os.path.join(SRC, ficheiro)
    if not os.path.isfile(caminho):
        print(f"\n{C.RED}[ERRO] Script nao encontrado: {caminho}{C.RESET}")
        return False
    print(f"\n{C.BOLD}{C.BLUE}{'─'*60}{C.RESET}")
    print(f"{C.BOLD}▶ {descricao}{C.RESET}")
    print(f"{C.DIM}  {ficheiro} {' '.join(args_extra or [])}{C.RESET}")
    print(f"{C.BOLD}{C.BLUE}{'─'*60}{C.RESET}\n")
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    inicio = datetime.now()
    try:
        r = subprocess.run([sys.executable, ficheiro] + list(args_extra or []),
                           cwd=SRC, env=env)
        dur = (datetime.now() - inicio).total_seconds()
        if r.returncode == 0:
            print(f"\n{C.GREEN}✔ Concluido em {dur:.0f}s{C.RESET}")
            return True
        print(f"\n{C.RED}✘ Erro (codigo {r.returncode}) apos {dur:.0f}s{C.RESET}")
        return False
    except KeyboardInterrupt:
        print(f"\n{C.YELLOW}⚠ Interrompido{C.RESET}")
        return False
    except Exception as e:
        print(f"\n{C.RED}✘ Falha: {e}{C.RESET}")
        return False


def _tem_resultados(nome):
    return bool(glob.glob(os.path.join(RESULTADOS, f"bruto_{nome}_*.csv")))


def _carregar_config():
    """Le src/config.py para obter os volumes base de registos. Devolve o
    modulo, ou None se nao der (usa-se um fallback nesse caso)."""
    try:
        spec = importlib.util.spec_from_file_location("config_menu", CONFIG_PATH)
        cfg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cfg)
        return cfg
    except Exception as e:
        print(f"{C.YELLOW}[aviso] nao li config.py ({e}); uso valores por defeito.{C.RESET}")
        return None


def _multiplicador(volume):
    """Extrai o multiplicador do sufixo do volume: 'normal_5x' -> 5."""
    m = re.search(r"_(\d+)x$", volume)
    return int(m.group(1)) if m else 1


def _env_para_volume(volume, cfg):
    """
    Constroi as variaveis de ambiente que os geradores leem, para ESTE volume:
      - DL_DATASETS_OVERRIDE = nome da pasta a gerar (ex.: normal_5x)
      - DL_N_REGISTOS / DL_N_STREAMING / DL_N_REVIEWS = volume base × multiplicador
    O numero base vem do config (N_REGISTOS, N_REGISTOS_STREAMING,
    N_REGISTOS_REVIEWS); se o config nao der, usa-se um fallback razoavel.
    """
    mult = _multiplicador(volume)
    base_batch  = getattr(cfg, "N_REGISTOS", 1_000_000) if cfg else 1_000_000
    base_stream = getattr(cfg, "N_REGISTOS_STREAMING", 150_000) if cfg else 150_000
    base_rev    = getattr(cfg, "N_REGISTOS_REVIEWS", 200_000) if cfg else 200_000
    return {
        "DL_DATASETS_OVERRIDE": volume,
        "DL_N_REGISTOS":  str(base_batch * mult),
        "DL_N_STREAMING": str(base_stream * mult),
        "DL_N_REVIEWS":   str(base_rev * mult),
    }


# ═══════════════════════════════════════════════════════════════
# ESCOLHAS
# ═══════════════════════════════════════════════════════════════

def escolher_volumes(titulo="Escolher volume(s) de dados"):
    """
    Devolve (lista_de_volumes, escolheu_todos). Aceita varios por virgula
    (ex.: '3,2' = 25x e 5x) ou '0' = todos. Vazio/invalido -> None.
    """
    print(f"\n{C.BOLD}{titulo}{C.RESET}\n")
    print(f"  {C.BOLD}0{C.RESET}  Todos ({len(VOLUMES)})")
    for i, v in enumerate(VOLUMES, 1):
        ja = f"  {C.GREEN}(tem resultados){C.RESET}" if _tem_resultados(v) else ""
        print(f"  {C.BOLD}{i}{C.RESET}  {v}{ja}")
    print(f"\n{C.DIM}  (varios: separa por virgula, ex. 3,2){C.RESET}")
    esc = input(f"\n{C.BOLD}> {C.RESET}").strip()
    if esc == "0":
        return list(VOLUMES), True
    if not esc:
        return None, False
    try:
        idxs = [int(x) for x in esc.split(",") if x.strip()]
        vols = [VOLUMES[i-1] for i in idxs if 1 <= i <= len(VOLUMES)]
        # manter a ordem canonica (1x,5x,25x) independentemente da ordem escrita
        vols = [v for v in VOLUMES if v in vols]
        if not vols:
            return None, False
        return vols, (len(vols) == len(VOLUMES))
    except ValueError:
        return None, False


def escolher_tecnicas():
    """
    Devolve uma string 'P2,P3,...' para passar a --tecnicas, ou None (todas).
    Aceita ids curtos (P2) ou indices da lista. '0' = todas.
    """
    print(f"\n{C.BOLD}Escolher tecnicas de particionamento{C.RESET}\n")
    print(f"  {C.BOLD}0{C.RESET}  Todas ({len(TECNICAS)})")
    for i, t in enumerate(TECNICAS, 1):
        print(f"  {C.BOLD}{i}{C.RESET}  {t}")
    print(f"\n{C.DIM}  (varias: por virgula; aceita P2,P3 ou 2,3){C.RESET}")
    esc = input(f"\n{C.BOLD}> {C.RESET}").strip()
    if esc in ("0", ""):
        return None
    pedidos = [x.strip() for x in esc.split(",") if x.strip()]
    ids = []
    for p in pedidos:
        if p.isdigit():
            k = int(p)
            if 1 <= k <= len(TECNICAS):
                ids.append(TECNICAS[k-1].split("_")[0])   # P2_Quantis -> P2
        else:
            ids.append(p.upper())
    return ",".join(ids) if ids else None


# ═══════════════════════════════════════════════════════════════
# ACOES
# ═══════════════════════════════════════════════════════════════

def acao_gerar_dados():
    vols, _ = escolher_volumes("Gerar dados — escolher volume(s)")
    if not vols:
        print(f"{C.RED}Nenhum volume valido.{C.RESET}"); return
    cfg = _carregar_config()
    print(f"\n{C.MAG}Vai gerar (3 fontes + silver) para: {', '.join(vols)}{C.RESET}")
    for v in vols:
        env = _env_para_volume(v, cfg)
        mult = _multiplicador(v)
        print(f"\n{C.BOLD}{C.MAG}━━ {v}  (×{mult}: batch {int(env['DL_N_REGISTOS']):,}) ━━{C.RESET}")
        # Geradores (batch/streaming/reviews): leem o volume e o nome da pasta
        # das variaveis de ambiente (DL_*). Nao aceitam --dataset.
        for f, d in GERADORES[:-1]:
            correr_script(f, f"[{v}] {d}", env_extra=env)
        # Silver: aceita --dataset; passa-se tambem o env por seguranca.
        correr_script(GERADORES[-1][0], f"[{v}] {GERADORES[-1][1]}",
                      args_extra=["--dataset", v], env_extra=env)


def acao_construir_matrizes():
    vols, _ = escolher_volumes("Construir matrizes — escolher volume(s)")
    if not vols:
        print(f"{C.RED}Nenhum volume valido.{C.RESET}"); return
    tecnicas = escolher_tecnicas()
    txt = tecnicas or "todas"
    print(f"\n{C.MAG}Construir particoes [{txt}] para: {', '.join(vols)}{C.RESET}")
    for v in vols:
        args = ["--dataset", v]
        if tecnicas:
            args += ["--tecnicas", tecnicas]
        correr_script("construir_matrices.py", f"[{v}] construir particoes ({txt})", args)


def acao_benchmark():
    vols, _ = escolher_volumes("Benchmark — escolher volume(s)")
    if not vols:
        print(f"{C.RED}Nenhum volume valido.{C.RESET}"); return
    tecnicas = escolher_tecnicas()
    txt = tecnicas or "todas"
    print(f"\n{C.MAG}Benchmark [{txt}] para: {', '.join(vols)}{C.RESET}")
    for v in vols:
        args = ["--dataset", v]
        if tecnicas:
            args += ["--tecnicas", tecnicas]
        correr_script("benchmark_completo.py", f"[{v}] benchmark ({txt})", args)


def acao_scoring_visualizacoes():
    vols, todos = escolher_volumes("Scoring + Visualizacoes — escolher volume(s)")
    if not vols:
        print(f"{C.RED}Nenhum volume valido.{C.RESET}"); return

    # graficos e scoring por cada volume
    for v in vols:
        correr_script("visualizacoes.py", f"[{v}] graficos", ["--dataset", v])
        correr_script("scoring.py", f"[{v}] ranking TOPSIS", ["--dataset", v])

    # se foram escolhidos TODOS os volumes, comparar entre volumes por defeito
    if todos:
        com_res = [v for v in vols if _tem_resultados(v)]
        if len(com_res) >= 2:
            print(f"\n{C.MAG}Comparacao entre volumes: {', '.join(com_res)}{C.RESET}")
            correr_script("scoring.py", "Comparacao entre volumes",
                          ["--comparar-volumes", ",".join(com_res)])
        else:
            print(f"\n{C.YELLOW}Comparacao entre volumes precisa de >=2 volumes "
                  f"com resultados (tens {len(com_res)}).{C.RESET}")


# ═══════════════════════════════════════════════════════════════
# ECRA PRINCIPAL
# ═══════════════════════════════════════════════════════════════

def mostrar_menu():
    print(f"{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}  Pipeline do Lago de Dados — Menu{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}{'='*60}{C.RESET}\n")
    print(f"  {C.GREEN}{C.BOLD}1{C.RESET}  Gerar dados        {C.DIM}(3 fontes + silver){C.RESET}")
    print(f"  {C.GREEN}{C.BOLD}2{C.RESET}  Construir matrizes {C.DIM}(particoes em disco; escolher tecnicas){C.RESET}")
    print(f"  {C.GREEN}{C.BOLD}3{C.RESET}  Correr benchmark   {C.DIM}(escolher tecnicas a medir){C.RESET}")
    print(f"  {C.GREEN}{C.BOLD}4{C.RESET}  Scoring + Visualizacoes {C.DIM}(todos os volumes -> comparar){C.RESET}")
    print(f"\n  {C.BOLD}{C.RED}Q{C.RESET}  Sair")


def pausa_voltar():
    while True:
        r = input(f"\n{C.BOLD}Voltar ao menu [m] ou sair [q]? {C.RESET}").strip().lower()
        if r in ("m", ""):
            return True
        if r == "q":
            return False


def main():
    if not os.path.isdir(SRC):
        print(f"{C.RED}[ERRO] Pasta src/ nao encontrada em {RAIZ}{C.RESET}")
        sys.exit(1)

    while True:
        limpar()
        mostrar_menu()
        esc = input(f"\n{C.BOLD}> {C.RESET}").strip().lower()

        if esc == "q":
            print(f"\n{C.CYAN}Ate logo!{C.RESET}\n"); break
        elif esc == "1":
            acao_gerar_dados()
            if not pausa_voltar(): break
        elif esc == "2":
            acao_construir_matrizes()
            if not pausa_voltar(): break
        elif esc == "3":
            acao_benchmark()
            if not pausa_voltar(): break
        elif esc == "4":
            acao_scoring_visualizacoes()
            if not pausa_voltar(): break
        else:
            input(f"{C.RED}Opcao invalida. Enter...{C.RESET}")

    print(f"{C.CYAN}Sessao terminada.{C.RESET}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n\n{C.CYAN}Interrompido. Ate logo!{C.RESET}\n")
