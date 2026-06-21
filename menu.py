"""
menu.py
Menu interactivo para correr o pipeline do lago de dados.
Colocar na raiz do projecto (ao lado da pasta src/).

Estrutura esperada:
  projeto/
    menu.py          <- este ficheiro
    src/
      gerar_batch.py
      gerar_streaming.py
      gerar_nao_estruturado.py
      silver.py
      construir_matrices.py
      benchmark_completo.py
      visualizacoes.py
"""
import os
import sys
import subprocess
from datetime import datetime

# ── Caminhos ─────────────────────────────────────────────────
RAIZ = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(RAIZ, "src")

# ── Pipeline: ordem, nome do ficheiro e descricao ────────────
# A ordem desta lista e a ordem de execucao em "correr tudo".
PIPELINE = [
    ("gerar_batch.py",           "Gerar fonte BATCH (transacoes) -> Bronze"),
    ("gerar_streaming.py",       "Gerar fonte STREAMING (eventos) -> Bronze"),
    ("gerar_nao_estruturado.py", "Gerar fonte NAO ESTRUTURADA (reviews) -> Bronze"),
    ("silver.py",                "Unificar 3 fontes + schema enforcement -> Silver"),
    ("construir_matrices.py",    "Construir matriz P×I (45 combos) -> Gold"),
    ("benchmark_completo.py",    "Benchmark 62 queries x 45 combos x 5 datasets"),
    ("visualizacoes.py",         "Gerar graficos compreensivos dos resultados"),
]

# Cores ANSI (degradam bem se o terminal nao suportar)
class C:
    RESET = "\033[0m"; BOLD = "\033[1m"; DIM = "\033[2m"
    CYAN = "\033[36m"; GREEN = "\033[32m"; YELLOW = "\033[33m"
    RED = "\033[31m"; BLUE = "\033[34m"

def limpar_ecra():
    os.system("cls" if os.name == "nt" else "clear")

def cabecalho():
    print(f"{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}  Pipeline do Lago de Dados — Menu{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")

def verificar_script(ficheiro):
    """Confirma que o script existe em src/."""
    return os.path.isfile(os.path.join(SRC, ficheiro))

def correr_script(ficheiro, descricao):
    """Executa um script de src/ e reporta o resultado."""
    caminho = os.path.join(SRC, ficheiro)
    if not os.path.isfile(caminho):
        print(f"\n{C.RED}[ERRO] Script nao encontrado: {caminho}{C.RESET}")
        return False

    print(f"\n{C.BOLD}{C.BLUE}{'─'*60}{C.RESET}")
    print(f"{C.BOLD}▶ {descricao}{C.RESET}")
    print(f"{C.DIM}  {ficheiro}{C.RESET}")
    print(f"{C.BOLD}{C.BLUE}{'─'*60}{C.RESET}\n")

    inicio = datetime.now()
    try:
        # Correr com o mesmo interpretador, a partir da pasta src
        resultado = subprocess.run(
            [sys.executable, ficheiro],
            cwd=SRC,
        )
        dur = (datetime.now() - inicio).total_seconds()
        if resultado.returncode == 0:
            print(f"\n{C.GREEN}✔ Concluido em {dur:.0f}s{C.RESET}")
            return True
        else:
            print(f"\n{C.RED}✘ Terminou com erro (codigo {resultado.returncode}) "
                  f"apos {dur:.0f}s{C.RESET}")
            return False
    except KeyboardInterrupt:
        print(f"\n{C.YELLOW}⚠ Interrompido pelo utilizador{C.RESET}")
        return False
    except Exception as e:
        print(f"\n{C.RED}✘ Falha ao executar: {e}{C.RESET}")
        return False

def correr_tudo():
    """Corre todos os scripts do pipeline em sequencia."""
    print(f"\n{C.BOLD}A correr o pipeline completo ({len(PIPELINE)} passos){C.RESET}")
    inicio = datetime.now()
    falhas = []
    for i, (ficheiro, desc) in enumerate(PIPELINE, 1):
        print(f"\n{C.BOLD}{C.YELLOW}[Passo {i}/{len(PIPELINE)}]{C.RESET}")
        ok = correr_script(ficheiro, desc)
        if not ok:
            falhas.append(ficheiro)
            resp = input(f"\n{C.YELLOW}Passo falhou. Continuar mesmo assim? "
                         f"[s/N] {C.RESET}").strip().lower()
            if resp != "s":
                print(f"{C.RED}Pipeline interrompido.{C.RESET}")
                break
    dur = (datetime.now() - inicio).total_seconds()
    print(f"\n{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")
    if falhas:
        print(f"{C.YELLOW}Pipeline terminou com {len(falhas)} falha(s): "
              f"{', '.join(falhas)}{C.RESET}")
    else:
        print(f"{C.GREEN}Pipeline completo concluido em {dur/60:.1f} min{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")

def mostrar_menu():
    cabecalho()
    print(f"\n  {C.BOLD}Escolhe uma opcao:{C.RESET}\n")
    print(f"  {C.GREEN}{C.BOLD}T{C.RESET}  Correr TUDO (pipeline completo)\n")
    for i, (ficheiro, desc) in enumerate(PIPELINE, 1):
        existe = verificar_script(ficheiro)
        marca = f"{C.GREEN}●{C.RESET}" if existe else f"{C.RED}○{C.RESET}"
        print(f"  {C.BOLD}{i}{C.RESET}  {marca} {desc}")
        print(f"      {C.DIM}{ficheiro}{C.RESET}")
    print(f"\n  {C.BOLD}{C.RED}Q{C.RESET}  Sair")
    print(f"\n{C.DIM}  ● script encontrado   ○ em falta{C.RESET}")

def pausa_voltar():
    """Pausa apos uma execucao e pergunta se volta ao menu ou sai."""
    print()
    while True:
        resp = input(f"{C.BOLD}Voltar ao menu [m] ou sair [q]? {C.RESET}").strip().lower()
        if resp in ("m", ""):
            return True   # volta ao menu
        if resp == "q":
            return False  # sai

def main():
    if not os.path.isdir(SRC):
        print(f"{C.RED}[ERRO] Pasta src/ nao encontrada em {RAIZ}{C.RESET}")
        print(f"Estrutura esperada: {RAIZ}/src/<scripts>.py")
        sys.exit(1)

    while True:
        limpar_ecra()
        mostrar_menu()
        escolha = input(f"\n{C.BOLD}> {C.RESET}").strip().lower()

        if escolha == "q":
            print(f"\n{C.CYAN}Ate logo!{C.RESET}\n")
            break

        elif escolha == "t":
            correr_tudo()
            if not pausa_voltar():
                break

        elif escolha.isdigit() and 1 <= int(escolha) <= len(PIPELINE):
            ficheiro, desc = PIPELINE[int(escolha) - 1]
            correr_script(ficheiro, desc)
            if not pausa_voltar():
                break

        else:
            input(f"{C.RED}Opcao invalida. Enter para continuar...{C.RESET}")

    print(f"{C.CYAN}Sessao terminada.{C.RESET}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n\n{C.CYAN}Interrompido. Ate logo!{C.RESET}\n")
