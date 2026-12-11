"""Arranca a apresentação e o protótipo ao mesmo tempo.

Uso (a partir da raiz do repositório):
    python iniciar.py

- Protótipo:     http://localhost:8501
- Apresentação:  http://localhost:8502  (abre no browser; o botão "Abrir o protótipo" leva ao protótipo)

Para parar os dois, carrega Ctrl+C neste terminal.
"""
import os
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


def main():
    url_prototipo = f"http://localhost:{PORTA_PROTOTIPO}"
    processos = [
        arrancar("prototipo/app.py", PORTA_PROTOTIPO),
        arrancar("apresentacao/app.py", PORTA_APRESENTACAO, {"PROTOTIPO_URL": url_prototipo}),
    ]
    print(f"\nProtótipo:    {url_prototipo}\nApresentação: http://localhost:{PORTA_APRESENTACAO}\n"
          "Ctrl+C para parar.\n")
    time.sleep(4)
    webbrowser.open(f"http://localhost:{PORTA_APRESENTACAO}")
    try:
        while all(p.poll() is None for p in processos):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in processos:
            p.terminate()
        for p in processos:
            p.wait()


if __name__ == "__main__":
    main()
