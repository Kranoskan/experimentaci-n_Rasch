#!/usr/bin/env python3
"""Conserva solo las partidas evaluadas (con [%eval) de un PGN de Lichess.

Uso:
    python limpiador.py
    python limpiador.py entrada.pgn salida.pgn
"""
import os
import sys
import time

ENTRADA = "lichess_db_standard_rated_2026-11.pgn"
SALIDA = "lichess_db_standard_rated_2026-11_evaluadas.pgn"

BLOQUE = 16 * 1024 * 1024      # se leen 16 MB cada vez
SEPARADOR = b"\n[Event "       # inicio de cada partida
MARCA = b"[%eval"              # solo aparece en partidas evaluadas


def limpiar(entrada, salida):
    if os.path.abspath(entrada) == os.path.abspath(salida):
        sys.exit("La salida no puede ser el mismo archivo que la entrada.")
    if os.path.exists(salida):
        sys.exit(f"Ya existe '{salida}'. Bórralo o elige otro nombre.")

    tamano = os.path.getsize(entrada)
    temporal = salida + ".parcial"
    total = guardadas = leido = 0
    inicio = ultimo_aviso = time.time()

    with open(entrada, "rb") as fin, open(temporal, "wb", buffering=BLOQUE) as fout:
        # El salto de línea inicial permite detectar también la primera partida
        resto = b"\n"

        while bloque := fin.read(BLOQUE):
            leido += len(bloque)
            partidas = (resto + bloque).split(SEPARADOR)
            resto = partidas.pop()  # la última puede estar incompleta

            for partida in partidas:
                if not partida:
                    continue
                total += 1
                if MARCA in partida:
                    guardadas += 1
                    fout.writelines((b"[Event ", partida, b"\n"))

            ahora = time.time()
            if ahora - ultimo_aviso >= 2:
                ultimo_aviso = ahora
                velocidad = leido / (ahora - inicio)
                faltan = (tamano - leido) / velocidad / 60
                print(f"\r{leido / tamano:6.1%} | {velocidad / 1e6:6.0f} MB/s | "
                      f"quedan {faltan:5.1f} min | guardadas {guardadas:,} de {total:,}",
                      end="", flush=True)

        # Última partida del archivo
        if resto.strip():
            total += 1
            if MARCA in resto:
                guardadas += 1
                fout.writelines((b"[Event ", resto))

    os.replace(temporal, salida)  # solo se renombra si todo ha ido bien

    print(f"\nTerminado en {(time.time() - inicio) / 60:.1f} min")
    print(f"Partidas leídas:     {total:,}")
    print(f"Partidas guardadas:  {guardadas:,}")
    print(f"Partidas eliminadas: {total - guardadas:,}")
    print(f"Archivo creado:      {salida}")


if __name__ == "__main__":
    args = sys.argv[1:]
    limpiar(args[0] if args else ENTRADA, args[1] if len(args) > 1 else SALIDA)