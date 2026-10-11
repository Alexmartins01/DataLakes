"""
menu.py
Menu interactivo para correr o pipeline do lago de dados.
Colocar na raiz do projecto (ao lado da pasta src/).

Le a configuracao de src/config.py ao abrir e permite:
  - escolher o(s) conjunto(s) de dados (ou todos)
  - escolher o motor de execucao (cpu / gpu / auto)
  - gerar dados com um numero de registos definido pelo utilizador
  - correr o pipeline completo ou cada script individualmente
"""
import os
import sys
import glob
import subprocess
import importlib.util
from datetime import datetime

RAIZ = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(RAIZ, "src")
CONFIG_PATH = os.path.join(SRC, "config.py")
# Os scripts correm com cwd=SRC e gravam via config.BASE_DIR (a pasta de
# config.py, que esta em src/). O menu tem de olhar para o MESMO sitio,
# senao _tem_resultados nao encontra os CSVs. Fica, pois, sob SRC.
RESULTADOS = os.path.join(SRC, "resultados", "completo")

PIPELINE = [
    ("gerar_batch.py",           "Gerar fonte BATCH (transacoes) -> Bronze"),
    ("gerar_streaming.py",       "Gerar fonte STREAMING (eventos) -> Bronze"),
    ("gerar_nao_estruturado.py", "Gerar fonte NAO ESTRUTURADA (reviews) -> Bronze"),
    ("silver.py",                "Unificar 3 fontes + schema enforcement -> Silver"),
    ("construir_matrices.py",    "Construir matriz P×I -> Gold"),
    ("benchmark_completo.py",    "Benchmark (motor configuravel: CPU/GPU)"),
    ("validar_skipping.py",      "Validar skipping da PARTICAO (simulado vs DuckDB)"),
    ("validar_indices.py",       "Validar os INDICES (correcao e precisao)"),
    ("scoring.py",               "Score Entropy-Weight + TOPSIS (ranking das tecnicas)"),
    ("visualizacoes.py",         "Gerar graficos compreensivos dos resultados"),
]
GERADORES = ["gerar_batch.py", "gerar_streaming.py", "gerar_nao_estruturado.py"]

class C:
    RESET="\033[0m"; BOLD="\033[1m"; DIM="\033[2m"
    CYAN="\033[36m"; GREEN="\033[32m"; YELLOW="\033[33m"
    RED="\033[31m"; BLUE="\033[34m"; MAG="\033[35m"

def limpar():
    os.system("cls" if os.name == "nt" else "clear")

# ── Ler config dinamicamente ─────────────────────────────────
def carregar_config():
    """Importa src/config.py de forma isolada e devolve o modulo."""
    try:
        spec = importlib.util.spec_from_file_location("config_menu", CONFIG_PATH)
        cfg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cfg)
        return cfg
    except Exception as e:
        print(f"{C.RED}[ERRO] Nao foi possivel ler config.py: {e}{C.RESET}")
        return None

def datasets_ativos_str(cfg):
    da = getattr(cfg, "DATASETS_ATIVOS", "all")
    if da == "all":
        disp = getattr(cfg, "DATASETS_DISPONIVEIS", [])
        return f"todos ({len(disp)})"
    if isinstance(da, str):
        return da
    return ", ".join(da)

# ── Editar config (reescreve as linhas-chave) ────────────────
def set_config_valor(chave, valor_py):
    """
    Reescreve uma atribuicao de topo no config.py.
    valor_py e a representacao em codigo (ex: '"all"', "['normal']", '"gpu"').
    """
    linhas = open(CONFIG_PATH, encoding="utf-8").read().splitlines()
    novo = []
    encontrou = False
    for ln in linhas:
        stripped = ln.lstrip()
        if stripped.startswith(chave) and "=" in ln and not stripped.startswith("#"):
            # preservar comentario inline se existir
            comentario = ""
            if "#" in ln:
                comentario = "  " + ln[ln.index("#"):]
            novo.append(f"{chave} = {valor_py}{comentario}")
            encontrou = True
        else:
            novo.append(ln)
    if encontrou:
        open(CONFIG_PATH, "w", encoding="utf-8").write("\n".join(novo) + "\n")
    return encontrou

# ── Execucao de scripts ──────────────────────────────────────
def correr_script(ficheiro, descricao, env_extra=None, args_extra=None):
    caminho = os.path.join(SRC, ficheiro)
    if not os.path.isfile(caminho):
        print(f"\n{C.RED}[ERRO] Script nao encontrado: {caminho}{C.RESET}")
        return False
    print(f"\n{C.BOLD}{C.BLUE}{'─'*60}{C.RESET}")
    print(f"{C.BOLD}▶ {descricao}{C.RESET}")
    print(f"{C.DIM}  {ficheiro}{C.RESET}")
    print(f"{C.BOLD}{C.BLUE}{'─'*60}{C.RESET}\n")
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    cmd = [sys.executable, ficheiro] + list(args_extra or [])
    inicio = datetime.now()
    try:
        r = subprocess.run(cmd, cwd=SRC, env=env)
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

def correr_tudo(env_extra=None):
    print(f"\n{C.BOLD}Pipeline completo ({len(PIPELINE)} passos){C.RESET}")
    inicio = datetime.now()
    falhas = []
    for i, (f, d) in enumerate(PIPELINE, 1):
        print(f"\n{C.BOLD}{C.YELLOW}[Passo {i}/{len(PIPELINE)}]{C.RESET}")
        if not correr_script(f, d, env_extra):
            falhas.append(f)
            if input(f"\n{C.YELLOW}Falhou. Continuar? [s/N] {C.RESET}").strip().lower() != "s":
                break
    dur = (datetime.now() - inicio).total_seconds()
    print(f"\n{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")
    if falhas:
        print(f"{C.YELLOW}Terminou com {len(falhas)} falha(s): {', '.join(falhas)}{C.RESET}")
    else:
        print(f"{C.GREEN}Pipeline completo em {dur/60:.1f} min{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")

# ── Estudo de escalabilidade (multiplos volumes) ─────────────
def _pipeline_de_um_volume(nome, nb, ns, nr, etiqueta=""):
    """Corre o pipeline (sem visualizacoes/scoring) para UM volume."""
    passos_com_arg = {"silver.py", "construir_matrices.py",
                      "benchmark_completo.py", "validar_skipping.py",
                      "validar_indices.py"}
    env_vol = {
        "DL_N_REGISTOS":  str(nb),
        "DL_N_STREAMING": str(ns),
        "DL_N_REVIEWS":   str(nr),
        "DL_DATASETS_OVERRIDE": nome,
    }
    falhas = []
    for f, d in PIPELINE:
        if f in ("scoring.py", "visualizacoes.py"):
            continue   # correm a parte, sobre os resultados ja gravados
        args = ["--dataset", nome] if f in passos_com_arg else None
        ok = correr_script(f, f"[{nome}]{etiqueta} {d}", env_extra=env_vol, args_extra=args)
        if not ok:
            falhas.append(f"{nome}:{f}")
            if input(f"\n{C.YELLOW}Falhou. Continuar? [s/N] {C.RESET}").strip().lower() != "s":
                break
    return falhas


def correr_volume_individual(cfg):
    """
    Permite escolher UM volume e correr o pipeline apenas para esse volume.
    Os resultados ficam gravados (bruto_<nome>_<ts>.csv); a comparacao entre
    volumes pode ser feita depois, pela opcao 'C', sem re-executar nada.
    """
    try:
        volumes = cfg.volumes_a_processar()
    except Exception as e:
        print(f"{C.RED}[ERRO] config.volumes_a_processar() indisponivel: {e}{C.RESET}")
        input(f"\n{C.DIM}Enter para continuar...{C.RESET}")
        return

    print(f"\n{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}  Correr UM volume{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")
    for i, (nome, nb, ns, nr) in enumerate(volumes, 1):
        total = nb + ns + nr
        ja = "  " + C.GREEN + "(ja tem resultados)" + C.RESET if _tem_resultados(nome) else ""
        print(f"  {C.BOLD}{i}{C.RESET}  {nome:14s} {C.DIM}~{total:,} registos{C.RESET}{ja}")
    print(f"  {C.BOLD}0{C.RESET}  Voltar")

    esc = input(f"\n{C.BOLD}Volume a correr: {C.RESET}").strip()
    if esc in ("0", ""):
        return
    try:
        idx = int(esc) - 1
        nome, nb, ns, nr = volumes[idx]
    except (ValueError, IndexError):
        print(f"{C.RED}Opcao invalida.{C.RESET}")
        input(f"\n{C.DIM}Enter para continuar...{C.RESET}")
        return

    print(f"\n{C.BOLD}{C.MAG}{'━'*60}{C.RESET}")
    print(f"{C.BOLD}{C.MAG}  VOLUME: {nome}  (~{nb+ns+nr:,} registos){C.RESET}")
    print(f"{C.BOLD}{C.MAG}{'━'*60}{C.RESET}")
    inicio = datetime.now()
    falhas = _pipeline_de_um_volume(nome, nb, ns, nr)

    # graficos deste volume (leitura do CSV que acabou de ser gravado)
    correr_script("visualizacoes.py", f"Graficos de {nome}",
                  args_extra=["--dataset", nome])

    dur = (datetime.now() - inicio).total_seconds()
    print(f"\n{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")
    if falhas:
        print(f"{C.YELLOW}Terminou com falhas: {', '.join(falhas)}{C.RESET}")
    else:
        print(f"{C.GREEN}Volume {nome} completo em {dur/60:.1f} min{C.RESET}")
    print(f"{C.DIM}Para comparar volumes ja corridos, usa a opcao 'C'.{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")


def correr_estudo_volumes(cfg):
    """Corre o pipeline para TODOS os volumes, um a seguir ao outro."""
    try:
        volumes = cfg.volumes_a_processar()
    except Exception as e:
        print(f"{C.RED}[ERRO] config.volumes_a_processar() indisponivel: {e}{C.RESET}")
        input(f"\n{C.DIM}Enter para continuar...{C.RESET}")
        return

    print(f"\n{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}  Estudo de escalabilidade — {len(volumes)} volumes{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")
    for nome, nb, ns, nr in volumes:
        print(f"  {C.BOLD}{nome}{C.RESET}: {C.DIM}~{nb+ns+nr:,} registos{C.RESET}")
    if input(f"\n{C.YELLOW}Isto pode demorar bastante. Continuar? [s/N] {C.RESET}").strip().lower() != "s":
        return

    inicio = datetime.now()
    falhas = []
    for vi, (nome, nb, ns, nr) in enumerate(volumes, 1):
        print(f"\n{C.BOLD}{C.MAG}{'━'*60}{C.RESET}")
        print(f"{C.BOLD}{C.MAG}  VOLUME {vi}/{len(volumes)}: {nome}{C.RESET}")
        print(f"{C.BOLD}{C.MAG}{'━'*60}{C.RESET}")
        falhas += _pipeline_de_um_volume(nome, nb, ns, nr, f" [{vi}/{len(volumes)}]")

    comparar_volumes_existentes(cfg, silencioso=True)

    dur = (datetime.now() - inicio).total_seconds()
    print(f"\n{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")
    if falhas:
        print(f"{C.YELLOW}Terminou com {len(falhas)} falha(s): {', '.join(falhas)}{C.RESET}")
    else:
        print(f"{C.GREEN}Estudo de volumes completo em {dur/60:.1f} min{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")


def _tem_resultados(nome):
    """Ha CSV de resultados para este dataset?"""
    padrao = os.path.join(RESULTADOS, f"bruto_{nome}_*.csv")
    return bool(glob.glob(padrao))


def comparar_volumes_existentes(cfg, silencioso=False):
    """
    Compara os volumes que JA TEM resultados gravados, sem re-executar o
    pipeline. Gera os graficos de cada volume e os dois graficos de
    comparacao (ranking do score e posicao relativa de latencia).
    """
    try:
        volumes = [v[0] for v in cfg.volumes_a_processar()]
    except Exception:
        volumes = []

    com_res = [n for n in volumes if _tem_resultados(n)]
    sem_res = [n for n in volumes if not _tem_resultados(n)]

    if not silencioso:
        print(f"\n{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")
        print(f"{C.BOLD}{C.CYAN}  Comparacao entre volumes (sem re-executar){C.RESET}")
        print(f"{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")
        for n in volumes:
            marca = f"{C.GREEN}●{C.RESET}" if n in com_res else f"{C.RED}○{C.RESET}"
            estado = "resultados encontrados" if n in com_res else "SEM resultados — corre-o primeiro"
            print(f"  {marca} {n:14s} {C.DIM}{estado}{C.RESET}")

    if len(com_res) < 2:
        print(f"\n{C.RED}[ERRO] Sao precisos pelo menos 2 volumes com resultados.{C.RESET}")
        if sem_res:
            print(f"{C.DIM}Em falta: {', '.join(sem_res)}. Usa a opcao 'U' para os correr.{C.RESET}")
        if not silencioso:
            input(f"\n{C.DIM}Enter para continuar...{C.RESET}")
        return

    if sem_res and not silencioso:
        print(f"\n{C.YELLOW}Aviso: {', '.join(sem_res)} sem resultados; "
              f"a comparacao usara apenas {', '.join(com_res)}.{C.RESET}")
        if input(f"{C.YELLOW}Continuar assim? [s/N] {C.RESET}").strip().lower() != "s":
            return

    print(f"\n{C.BOLD}{C.MAG}{'━'*60}{C.RESET}")
    print(f"{C.BOLD}{C.MAG}  ANALISE COMPARATIVA: {', '.join(com_res)}{C.RESET}")
    print(f"{C.BOLD}{C.MAG}{'━'*60}{C.RESET}")
    correr_script("visualizacoes.py", "Graficos por volume")
    correr_script("scoring.py", "Comparacao entre volumes",
                  args_extra=["--comparar-volumes", ",".join(com_res)])
    if not silencioso:
        print(f"\n{C.GREEN}Comparacao concluida.{C.RESET}")
def menu_datasets(cfg):
    disp = getattr(cfg, "DATASETS_DISPONIVEIS", [])
    print(f"\n{C.BOLD}Escolher conjunto(s) de dados{C.RESET}\n")
    print(f"  {C.BOLD}0{C.RESET}  Todos")
    for i, d in enumerate(disp, 1):
        print(f"  {C.BOLD}{i}{C.RESET}  {d}")
    print(f"\n{C.DIM}  (para varios, separa por virgulas: ex. 1,2){C.RESET}")
    esc = input(f"\n{C.BOLD}> {C.RESET}").strip()
    if esc == "0":
        set_config_valor("DATASETS_ATIVOS", '"all"')
        print(f"{C.GREEN}Definido: todos os datasets{C.RESET}")
    elif esc:
        try:
            idxs = [int(x) for x in esc.split(",") if x.strip()]
            escolhidos = [disp[i-1] for i in idxs if 1 <= i <= len(disp)]
            if escolhidos:
                rep = "[" + ", ".join(f'"{d}"' for d in escolhidos) + "]"
                set_config_valor("DATASETS_ATIVOS", rep)
                print(f"{C.GREEN}Definido: {', '.join(escolhidos)}{C.RESET}")
        except Exception:
            print(f"{C.RED}Selecao invalida.{C.RESET}")
    input(f"\n{C.DIM}Enter para continuar...{C.RESET}")

def menu_motor(cfg):
    print(f"\n{C.BOLD}Escolher motor de execucao do benchmark{C.RESET}\n")
    print(f"  {C.BOLD}1{C.RESET}  CPU  (DuckDB, multi-core)")
    print(f"  {C.BOLD}2{C.RESET}  GPU  (RAPIDS cuDF, requer GPU NVIDIA)")
    print(f"  {C.BOLD}3{C.RESET}  Auto (GPU se disponivel, senao CPU)")
    print(f"  {C.BOLD}4{C.RESET}  Comparar CPU vs GPU  (liga/desliga)")
    esc = input(f"\n{C.BOLD}> {C.RESET}").strip()
    if esc == "1":
        set_config_valor("MOTOR_BENCHMARK", '"cpu"')
        print(f"{C.GREEN}Motor: CPU{C.RESET}")
    elif esc == "2":
        set_config_valor("MOTOR_BENCHMARK", '"gpu"')
        print(f"{C.GREEN}Motor: GPU{C.RESET}")
    elif esc == "3":
        set_config_valor("MOTOR_BENCHMARK", '"auto"')
        print(f"{C.GREEN}Motor: Auto{C.RESET}")
    elif esc == "4":
        atual = getattr(cfg, "COMPARAR_CPU_GPU", False)
        set_config_valor("COMPARAR_CPU_GPU", str(not atual))
        print(f"{C.GREEN}Comparar CPU vs GPU: {not atual}{C.RESET}")
    input(f"\n{C.DIM}Enter para continuar...{C.RESET}")

def menu_gerar_custom(cfg):
    """Gera dados com um numero de registos definido pelo utilizador."""
    print(f"\n{C.BOLD}Gerar dados com numero de registos personalizado{C.RESET}\n")
    atual = getattr(cfg, "N_REGISTOS", 1_000_000)
    print(f"  Valor atual (batch): {atual:,}")
    val = input(f"\n  Numero de registos de transacoes (batch) [{atual}]: ").strip()
    if not val:
        n = atual
    else:
        try:
            n = int(val.replace("_", "").replace(",", "").replace(".", ""))
            if n < 1:
                raise ValueError
        except ValueError:
            print(f"{C.RED}Valor invalido.{C.RESET}")
            input(f"\n{C.DIM}Enter para continuar...{C.RESET}")
            return
    # Streaming e reviews proporcionais (mantem as proporcoes ~15% e ~20%)
    n_stream = max(1, int(n * 0.15))
    n_rev = max(1, int(n * 0.20))
    print(f"\n  Vai gerar por dataset:")
    print(f"    batch     : {n:,}")
    print(f"    streaming : {n_stream:,}")
    print(f"    reviews   : {n_rev:,}")
    if input(f"\n  Confirmar e gerar agora? [s/N] ").strip().lower() != "s":
        return
    env = {"DL_N_REGISTOS": str(n),
           "DL_N_STREAMING": str(n_stream),
           "DL_N_REVIEWS": str(n_rev)}
    for f in GERADORES:
        desc = next(d for ff, d in PIPELINE if ff == f)
        correr_script(f, desc, env_extra=env)

# ── Ecra principal ───────────────────────────────────────────
def mostrar_menu(cfg):
    print(f"{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}  Pipeline do Lago de Dados — Menu{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}{'='*60}{C.RESET}")
    # Estado da config
    ds = datasets_ativos_str(cfg)
    motor = getattr(cfg, "MOTOR_BENCHMARK", "auto")
    comparar = getattr(cfg, "COMPARAR_CPU_GPU", False)
    nreg = getattr(cfg, "N_REGISTOS", 1_000_000)
    sem_idx = getattr(cfg, "SEM_INDEXACAO", False)
    motor_txt = motor + (" + comparar CPU/GPU" if comparar else "")
    if sem_idx:
        modo_txt = "SEM indexacao (so 9 particoes)"
    else:
        modo_txt = "particionamento + indexacao (45 combos)"
    print(f"  {C.DIM}Datasets:{C.RESET} {C.BOLD}{ds}{C.RESET}    "
          f"{C.DIM}Motor:{C.RESET} {C.BOLD}{motor_txt}{C.RESET}    "
          f"{C.DIM}Registos:{C.RESET} {C.BOLD}{nreg:,}{C.RESET}")
    print(f"  {C.DIM}Modo:{C.RESET} {C.BOLD}{modo_txt}{C.RESET}")
    print(f"{C.CYAN}{'-'*60}{C.RESET}")

    print(f"\n  {C.MAG}{C.BOLD}C{C.RESET}  Configurar datasets")
    print(f"  {C.MAG}{C.BOLD}M{C.RESET}  Configurar motor (CPU/GPU)")
    print(f"  {C.MAG}{C.BOLD}I{C.RESET}  Alternar construcao SEM indexacao (so 9 particoes)")
    print(f"  {C.MAG}{C.BOLD}G{C.RESET}  Gerar dados com nº de registos personalizado")
    print(f"\n  {C.GREEN}{C.BOLD}T{C.RESET}  Correr TUDO (pipeline completo, 1 volume)")
    mults = getattr(cfg, "VOLUME_MULTIPLICADORES", [1, 5, 25])
    mult_txt = "/".join(f"{m}x" for m in mults)
    print(f"\n  {C.BOLD}{C.CYAN}Estudo de escalabilidade ({mult_txt}):{C.RESET}")
    print(f"  {C.GREEN}{C.BOLD}U{C.RESET}  Correr UM volume (a escolher)")
    print(f"  {C.GREEN}{C.BOLD}V{C.RESET}  Correr TODOS os volumes de seguida")
    print(f"  {C.GREEN}{C.BOLD}K{C.RESET}  COMPARAR volumes ja corridos {C.DIM}(nao re-executa){C.RESET}\n")
    for i, (f, d) in enumerate(PIPELINE, 1):
        existe = os.path.isfile(os.path.join(SRC, f))
        marca = f"{C.GREEN}●{C.RESET}" if existe else f"{C.RED}○{C.RESET}"
        print(f"  {C.BOLD}{i}{C.RESET}  {marca} {d}")
    print(f"\n  {C.DIM}Nota: os passos 7 (validar) e 8 (scoring) usam os{C.RESET}")
    print(f"  {C.DIM}resultados do benchmark (passo 6); corre-o primeiro.{C.RESET}")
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
        cfg = carregar_config()   # le a config a cada volta (reflecte mudancas)
        if cfg is None:
            sys.exit(1)
        mostrar_menu(cfg)
        esc = input(f"\n{C.BOLD}> {C.RESET}").strip().lower()

        if esc == "q":
            print(f"\n{C.CYAN}Ate logo!{C.RESET}\n"); break
        elif esc == "c":
            menu_datasets(cfg)
        elif esc == "m":
            menu_motor(cfg)
        elif esc == "i":
            atual = getattr(cfg, "SEM_INDEXACAO", False)
            set_config_valor("SEM_INDEXACAO", str(not atual))
            estado = "ativada" if not atual else "desativada"
            print(f"\n{C.GREEN}Construcao SEM indexacao {estado}.{C.RESET}")
            if not atual:
                print(f"{C.DIM}  A Gold tera so as 9 tecnicas de particionamento.{C.RESET}")
                print(f"{C.DIM}  Corre 'construir_matrices' para reconstruir.{C.RESET}")
            input(f"{C.DIM}Enter para continuar...{C.RESET}")
        elif esc == "g":
            menu_gerar_custom(cfg)
            if not pausa_voltar(): break
        elif esc == "t":
            correr_tudo()
            if not pausa_voltar(): break
        elif esc == "v":
            correr_estudo_volumes(cfg)
            if not pausa_voltar(): break
        elif esc == "u":
            correr_volume_individual(cfg)
            if not pausa_voltar(): break
        elif esc == "k":
            comparar_volumes_existentes(cfg)
            if not pausa_voltar(): break
        elif esc.isdigit() and 1 <= int(esc) <= len(PIPELINE):
            f, d = PIPELINE[int(esc) - 1]
            correr_script(f, d)
            if not pausa_voltar(): break
        else:
            input(f"{C.RED}Opcao invalida. Enter...{C.RESET}")

    print(f"{C.CYAN}Sessao terminada.{C.RESET}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n\n{C.CYAN}Interrompido. Ate logo!{C.RESET}\n")
