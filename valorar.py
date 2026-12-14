#!/usr/bin/env python3
"""Crea una tabla jugador x tablero con la valoración (%eval) de cada posición.

No necesita instalar ninguna librería.
Uso:
    python valorar.py                        # procesa todo el archivo
    python valorar.py --max-partidas 10000   # prueba con las primeras 10.000
    python valorar.py --csv 50               # exporta además 50 columnas a CSV

La tabla es dispersa (casi todas las casillas están vacías), así que se guarda
en SQLite:  jugadores = filas, tableros = columnas, valores = casillas.

En cada tablero: MAYÚSCULAS = blancas, minúsculas = negras, '.' = vacía.
"""
import argparse
import collections
import csv
import itertools
import multiprocessing
import os
import re
import sqlite3
import time

ENTRADA = "lichess_db_standard_rated_2026-11_evaluadas.pgn"
BASE_DATOS = "valoraciones.db"
VALOR_MATE = 100.0          # valor numérico para un mate anunciado (#n)
LOTE = 200                  # partidas que recibe cada proceso de una vez
MAX_CACHE = 2_000_000       # posiciones recordadas en memoria

TOKEN = re.compile(r"\{[^}]*\}|[^\s{}]+")   # un comentario o una palabra
EVAL = re.compile(r"\[%eval ([^\]\s,]+)")
RESULTADOS = {"1-0", "0-1", "1/2-1/2", "*"}


# --- Tablero: matriz 8x8 guardada como lista de 64 casillas (fila * 8 + columna).
#     La fila 0 es la octava fila; la columna 0 es la columna "a".
INICIAL = list("rnbqkbnr" + "p" * 8 + "." * 32 + "P" * 8 + "RNBQKBNR")
RECTAS = ((1, 0), (-1, 0), (0, 1), (0, -1))
DIAGONALES = ((1, 1), (1, -1), (-1, 1), (-1, -1))


def alcanza(t, pieza, origen, destino):
    """¿Puede la pieza ir de origen a destino según su forma de moverse?"""
    f0, c0 = divmod(origen, 8)
    f1, c1 = divmod(destino, 8)
    df, dc = f1 - f0, c1 - c0
    if pieza == "N":
        return df * df + dc * dc == 5
    if pieza == "K":
        return abs(df) <= 1 and abs(dc) <= 1
    recta = df == 0 or dc == 0
    diagonal = abs(df) == abs(dc)
    if not ((recta and pieza in "RQ") or (diagonal and pieza in "BQ")):
        return False
    paso = ((df > 0) - (df < 0)) * 8 + ((dc > 0) - (dc < 0))
    casilla = origen + paso
    while casilla != destino:           # el camino debe estar libre
        if t[casilla] != ".":
            return False
        casilla += paso
    return True


def deja_rey_en_jaque(t, origen, destino, blancas):
    """Descarta piezas clavadas cuando hay dos candidatas."""
    copia = t[:]
    copia[destino], copia[origen] = copia[origen], "."
    fila, col = divmod(copia.index("K" if blancas else "k"), 8)
    enemigas_rectas = "rq" if blancas else "RQ"
    enemigas_diagonales = "bq" if blancas else "BQ"
    for direcciones, enemigas in ((RECTAS, enemigas_rectas),
                                  (DIAGONALES, enemigas_diagonales)):
        for df, dc in direcciones:
            f, c = fila + df, col + dc
            while 0 <= f < 8 and 0 <= c < 8:
                pieza = copia[f * 8 + c]
                if pieza != ".":
                    if pieza in enemigas:
                        return True
                    break
                f, c = f + df, c + dc
    return False


def mover(t, jugada, blancas):
    """Aplica a la matriz una jugada en notación algebraica (Nbd7, exd6, O-O...)."""
    jugada = jugada.rstrip("+#?!")

    if jugada[0] == "O":                                # enroque
        base = 56 if blancas else 0
        rey, torre = ("K", "R") if blancas else ("k", "r")
        if jugada == "O-O":
            t[base + 4:base + 8] = [".", torre, rey, "."]
        else:
            t[base:base + 5] = [".", ".", rey, torre, "."]
        return

    promocion = None
    if "=" in jugada:
        jugada, promocion = jugada.split("=")

    pieza = jugada[0] if jugada[0] in "KQRBN" else "P"
    columna = ord(jugada[-2]) - 97
    destino = (8 - int(jugada[-1])) * 8 + columna
    ficha = pieza if blancas else pieza.lower()

    if pieza == "P":
        atras = 8 if blancas else -8
        if "x" in jugada:
            origen = destino + atras + (ord(jugada[0]) - 97) - columna
            if t[destino] == ".":                       # captura al paso
                t[destino + atras] = "."
        else:
            origen = destino + atras
            if t[origen] == ".":                        # avance de dos casillas
                origen += atras
        if promocion:
            ficha = promocion if blancas else promocion.lower()
    else:
        pista = jugada[1:-2].replace("x", "")           # desambiguación
        candidatas = []
        for i in range(64):
            if t[i] != ficha or not alcanza(t, pieza, i, destino):
                continue
            nombre = "abcdefgh"[i % 8] + str(8 - i // 8)
            if all(c in nombre for c in pista):
                candidatas.append(i)
        if len(candidatas) > 1:
            candidatas = [i for i in candidatas
                          if not deja_rey_en_jaque(t, i, destino, blancas)]
        if len(candidatas) != 1:
            raise ValueError(f"jugada no válida: {jugada}")
        origen = candidatas[0]

    t[origen] = "."
    t[destino] = ficha


def valor_numerico(texto, movieron_blancas):
    """Valoración desde el punto de vista de las blancas."""
    if texto.startswith("#"):
        n = int(texto[1:])
        if n == 0:                      # mate ya dado: gana quien acaba de mover
            return VALOR_MATE if movieron_blancas else -VALOR_MATE
        return VALOR_MATE if n > 0 else -VALOR_MATE
    return float(texto)


def analizar_partida(partida):
    """Trabajo de CPU: devuelve las posiciones de una partida y su valoración."""
    blancas, negras, jugadas = partida
    t = INICIAL[:]
    turno_blancas = True
    posiciones = []                     # [casillas, valor o None]
    error = None
    try:
        for token in TOKEN.findall(jugadas):
            if token[0] == "{":
                encontrado = EVAL.search(token)
                if encontrado and posiciones:
                    posiciones[-1][1] = valor_numerico(
                        encontrado.group(1), not turno_blancas)
            elif token in RESULTADOS or token[0].isdigit() or token[0] == "$":
                continue                # resultado, número de jugada o anotación
            else:
                mover(t, token, turno_blancas)
                turno_blancas = not turno_blancas
                posiciones.append(["".join(t), None])
    except (ValueError, IndexError) as e:
        error = str(e)
    return blancas, negras, posiciones, error


def analizar_lote(lote):
    return [analizar_partida(p) for p in lote]


def en_paralelo(partidas, procesos):
    """Reparte lotes entre procesos sin cargar el archivo entero en memoria.

    Genera (resultados_del_lote, bytes_leidos) en el orden original.
    """
    with multiprocessing.Pool(procesos) as pool:
        pendientes = collections.deque()
        lote = []
        leido = 0
        for blancas, negras, jugadas, leido in partidas:
            lote.append((blancas, negras, jugadas))
            if len(lote) == LOTE:
                pendientes.append((pool.apply_async(analizar_lote, (lote,)), leido))
                lote = []
                if len(pendientes) >= procesos * 3:
                    resultado, hasta = pendientes.popleft()
                    yield resultado.get(), hasta
        if lote:
            pendientes.append((pool.apply_async(analizar_lote, (lote,)), leido))
        while pendientes:
            resultado, hasta = pendientes.popleft()
            yield resultado.get(), hasta


def crear_base(ruta):
    db = sqlite3.connect(ruta)
    db.executescript("""
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = OFF;       -- mucho más rápido al escribir
        PRAGMA cache_size = -1000000;   -- hasta 1 GB de caché
        CREATE TABLE IF NOT EXISTS jugadores (
            id INTEGER PRIMARY KEY,
            usuario TEXT NOT NULL UNIQUE,   -- para reconocer al jugador
            nombre TEXT);                   -- usuario,elo1,elo2,...
        CREATE TABLE IF NOT EXISTS tableros (
            id INTEGER PRIMARY KEY, casillas TEXT NOT NULL UNIQUE);
        CREATE TABLE IF NOT EXISTS valores (
            jugador INTEGER NOT NULL, tablero INTEGER NOT NULL, valor REAL NOT NULL,
            PRIMARY KEY (jugador, tablero)) WITHOUT ROWID;
    """)
    # Convierte una base creada con la versión anterior (sin elos)
    if "usuario" not in [c[1] for c in db.execute("PRAGMA table_info(jugadores)")]:
        db.executescript("""
            BEGIN;
            ALTER TABLE jugadores RENAME TO jugadores_antigua;
            CREATE TABLE jugadores (
                id INTEGER PRIMARY KEY, usuario TEXT NOT NULL UNIQUE, nombre TEXT);
            INSERT INTO jugadores SELECT id, nombre, nombre FROM jugadores_antigua;
            DROP TABLE jugadores_antigua;
            COMMIT;
        """)
    # La primera columna es siempre el tablero inicial
    db.execute("INSERT OR IGNORE INTO tableros (casillas) VALUES (?)",
               ("".join(INICIAL),))
    return db


def buscar_id(db, cache, tabla, campo, texto):
    """Devuelve el id de una fila o columna, creándola solo si no existe."""
    i = cache.get(texto)
    if i is None:
        cur = db.execute(f"INSERT OR IGNORE INTO {tabla} ({campo}) VALUES (?)", (texto,))
        if cur.rowcount == 1:
            i = cur.lastrowid
        else:
            i = db.execute(f"SELECT id FROM {tabla} WHERE {campo} = ?",
                           (texto,)).fetchone()[0]
        if len(cache) >= MAX_CACHE:
            cache.clear()
        cache[texto] = i
    return i


def guardar_lote(db, resultados, cache_j, cache_t):
    valores = []
    elos = collections.defaultdict(str)     # elos nuevos de cada jugador
    for (blancas, elo_b), (negras, elo_n), posiciones, _ in resultados:
        jb = buscar_id(db, cache_j, "jugadores", "usuario", blancas)
        jn = buscar_id(db, cache_j, "jugadores", "usuario", negras)
        elos[jb] += "," + elo_b
        elos[jn] += "," + elo_n
        for casillas, v in posiciones:
            columna = buscar_id(db, cache_t, "tableros", "casillas", casillas)
            if v is not None:
                valores.append((jb, columna, v))
                valores.append((jn, columna, 0.0 - v))
    # Si la casilla ya tenía número, se sustituye
    db.executemany("INSERT OR REPLACE INTO valores VALUES (?, ?, ?)", valores)
    db.executemany(
        "UPDATE jugadores SET nombre = COALESCE(nombre, usuario) || ? WHERE id = ?",
        ((texto, i) for i, texto in elos.items()))
    db.commit()


def leer_partidas(ruta):
    """Genera (blancas, negras, jugadas, bytes_leidos) partida a partida."""
    blancas = negras = None
    elo_b = elo_n = "?"
    jugadas = []
    leido = 0
    with open(ruta, "rb") as f:
        for linea in f:
            leido += len(linea)
            if linea.startswith(b"[Event "):
                if blancas and negras and jugadas:
                    yield (blancas, elo_b), (negras, elo_n), " ".join(jugadas), leido
                blancas = negras = None
                elo_b = elo_n = "?"
                jugadas = []
            elif linea.startswith(b'[White "'):
                blancas = linea.decode("utf-8", "replace").split('"')[1]
            elif linea.startswith(b'[Black "'):
                negras = linea.decode("utf-8", "replace").split('"')[1]
            elif linea.startswith(b'[WhiteElo "'):
                elo_b = linea.decode("utf-8", "replace").split('"')[1]
            elif linea.startswith(b'[BlackElo "'):
                elo_n = linea.decode("utf-8", "replace").split('"')[1]
            elif not linea.startswith(b"[") and linea.strip():
                jugadas.append(linea.decode("utf-8", "replace").strip())
    if blancas and negras and jugadas:
        yield (blancas, elo_b), (negras, elo_n), " ".join(jugadas), leido


def exportar_csv(db, n, ruta="muestra.csv"):
    """Exporta las primeras n columnas y los jugadores con algún valor en ellas."""
    columnas = db.execute(
        "SELECT id, casillas FROM tableros ORDER BY id LIMIT ?", (n,)).fetchall()
    posicion = {col: i for i, (col, _) in enumerate(columnas)}
    ultima = columnas[-1][0]
    filas = {}
    consulta = """SELECT j.nombre, v.tablero, v.valor FROM valores v
                  JOIN jugadores j ON j.id = v.jugador
                  WHERE v.tablero <= ?"""
    for nombre, col, valor in db.execute(consulta, (ultima,)):
        filas.setdefault(nombre, [""] * len(columnas))[posicion[col]] = valor

    with open(ruta, "w", newline="", encoding="utf-8") as f:
        salida = csv.writer(f)
        salida.writerow(["jugador"] + [
            "/".join(c[i:i + 8] for i in range(0, 64, 8)) for _, c in columnas])
        for nombre in sorted(filas):
            salida.writerow([nombre] + filas[nombre])
    print(f"Muestra exportada a {ruta}")


def main():
    p = argparse.ArgumentParser(description="Tabla de valoración de posiciones")
    p.add_argument("entrada", nargs="?", default=ENTRADA)
    p.add_argument("--db", default=BASE_DATOS)
    p.add_argument("--max-partidas", type=int)
    p.add_argument("--csv", type=int, metavar="COLUMNAS")
    p.add_argument("--procesos", type=int,
                   default=max(1, (os.cpu_count() or 2) - 1))
    args = p.parse_args()

    tamano = os.path.getsize(args.entrada)
    db = crear_base(args.db)
    cache_j, cache_t = {}, {}
    total = errores = 0
    inicio = time.time()

    partidas = itertools.islice(leer_partidas(args.entrada), args.max_partidas)
    for resultados, leido in en_paralelo(partidas, args.procesos):
        guardar_lote(db, resultados, cache_j, cache_t)
        for r in resultados:
            total += 1
            if r[3]:
                errores += 1
                print(f"\nPartida {total} incompleta: {r[3]}")
        print(f"\r{leido / tamano:6.2%} | {total:,} partidas | "
              f"{total / (time.time() - inicio):,.0f} partidas/s",
              end="", flush=True)
    db.commit()

    filas = db.execute("SELECT COUNT(*) FROM jugadores").fetchone()[0]
    columnas = db.execute("SELECT COUNT(*) FROM tableros").fetchone()[0]
    print(f"\nPartidas procesadas: {total:,} (con errores: {errores:,})")
    print(f"Filas (jugadores):   {filas:,}")
    print(f"Columnas (tableros): {columnas:,}")
    print(f"Tiempo:              {(time.time() - inicio) / 60:.1f} min")

    if args.csv:
        exportar_csv(db, args.csv)
    db.close()


if __name__ == "__main__":
    main()