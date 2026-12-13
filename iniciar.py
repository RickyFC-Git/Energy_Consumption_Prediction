"""Arranca a apresentação e o protótipo ao mesmo tempo.

Uso (a partir da raiz do repositório):
    python iniciar.py

- Apresentação:  http://localhost:8502  (abre sozinha no browser)
- Protótipo:     http://localhost:8501  (botão no fim da página "Modelos")

Para parar os dois, carrega Ctrl+C neste terminal.
"""
import os
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
PORTA_PROTOTIPO, PORTA_APRESENTACAO = 8501, 8502


def arrancar(script, porta, ambiente=None):
    # Cada app corre a partir da sua pasta, para usar o seu próprio .streamlit/config.toml (cores).
    caminho = RAIZ / script
    cmd = [sys.executable, "-m", "streamlit", "run", caminho.name,
           "--server.port", str(porta), "--server.headless", "true", "--browser.gatherUsageStats", "false"]
    return subprocess.Popen(cmd, cwd=caminho.parent, env={**os.environ, **(ambiente or {})})


def porta_aberta(porta):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("localhost", porta)) == 0


def esperar(processo, porta, nome, limite=90):
    """Espera até a aplicação responder (o primeiro arranque pode demorar)."""
    inicio = time.time()
    while time.time() - inicio < limite:
        if processo.poll() is not None:
            print(f"\n[ERRO] O {nome} parou ao arrancar (código {processo.returncode}). "
                  "Vê a mensagem de erro acima neste terminal.")
            return False
        if porta_aberta(porta):
            return True
        time.sleep(1)
    print(f"\n[ERRO] O {nome} não respondeu na porta {porta} em {limite} s.")
    return False


def main():
    for porta in (PORTA_PROTOTIPO, PORTA_APRESENTACAO):
        if porta_aberta(porta):
            print(f"[AVISO] A porta {porta} já está ocupada (talvez de uma execução anterior). "
                  "Fecha esse terminal ou reinicia o computador e tenta outra vez.")
    url_prototipo = f"http://localhost:{PORTA_PROTOTIPO}"
    url_apresentacao = f"http://localhost:{PORTA_APRESENTACAO}"
    prototipo = arrancar("prototipo/app.py", PORTA_PROTOTIPO)
    apresentacao = arrancar("apresentacao/app.py", PORTA_APRESENTACAO, {"PROTOTIPO_URL": url_prototipo})

    print("\nA arrancar... (pode demorar uns segundos)")
    ok_apr = esperar(apresentacao, PORTA_APRESENTACAO, "dashboard de apresentação")
    ok_pro = esperar(prototipo, PORTA_PROTOTIPO, "protótipo")
    if ok_apr:
        print(f"\nApresentação: {url_apresentacao}")
        webbrowser.open(url_apresentacao)
    if ok_pro:
        print(f"Protótipo:    {url_prototipo}")
    print("\nCtrl+C para parar.\n")

    processos = [p for p, ok in [(apresentacao, ok_apr), (prototipo, ok_pro)] if ok]
    try:
        while processos and any(p.poll() is None for p in processos):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in (prototipo, apresentacao):
            if p.poll() is None:
                p.terminate()
        for p in (prototipo, apresentacao):
            p.wait()


if __name__ == "__main__":
    main()