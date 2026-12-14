#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ejecuta el analisis Rasch (rasch.py) directamente sobre valoraciones.db.

  Alumnos   = jugadores
  Preguntas = posiciones (tableros), con nombre P<id>
  Respuesta = 1 si valor >  umbral  (posicion favorable para el jugador)
              0 si valor < -umbral  (desfavorable)
              vacio si esta igualada o el jugador no paso por ella

Uso:
    python rasch_db.py valoraciones.db --salida resultados
Admite ademas todas las opciones de rasch.py (--grupos, --simulaciones...).
"""
import argparse
import os
import sqlite3
import sys

import numpy as np
import pandas as pd

import rasch    # tu script original, guardado como rasch.py

cargar_csv = rasch.cargar_datos

propio = argparse.ArgumentParser(add_help=False)
propio.add_argument("--umbral", type=float, default=0.5)
propio.add_argument("--max-preguntas", type=int, default=300)
propio.add_argument("--max-alumnos", type=int, default=5000)
propio.add_argument("--min-posiciones", type=int, default=20)
opciones, resto = propio.parse_known_args()


def cargar_db(archivo, sep=";", min_respuestas=10):
    if not os.path.isfile(archivo):
        raise ValueError(f"No existe la base de datos '{archivo}'.")
    u = abs(opciones.umbral)
    db = sqlite3.connect(archivo)

    print("Seleccionando posiciones (puede tardar con bases grandes)...")
    db.execute("CREATE TEMP TABLE sel_t (id INTEGER PRIMARY KEY)")
    db.execute("""
        INSERT INTO sel_t
        SELECT tablero FROM valores
        WHERE ABS(valor) > ? AND tablero > 1        -- 1 = tablero inicial
        GROUP BY tablero HAVING COUNT(*) >= ?
        ORDER BY COUNT(*) DESC LIMIT ?""",
               (u, min_respuestas, opciones.max_preguntas))

    print("Seleccionando jugadores...")
    db.execute("CREATE TEMP TABLE sel_j (id INTEGER PRIMARY KEY)")
    db.execute("""
        INSERT INTO sel_j
        SELECT v.jugador FROM valores v JOIN sel_t t ON t.id = v.tablero
        WHERE ABS(v.valor) > ?
        GROUP BY v.jugador HAVING COUNT(*) >= ?
        ORDER BY COUNT(*) DESC LIMIT ?""",
               (u, opciones.min_posiciones, opciones.max_alumnos))

    posiciones = db.execute("""
        SELECT t.id, t.casillas FROM tableros t JOIN sel_t s ON s.id = t.id
        ORDER BY t.id""").fetchall()
    jugadores = db.execute("""
        SELECT j.id, j.nombre FROM jugadores j JOIN sel_j s ON s.id = j.id
        ORDER BY j.id""").fetchall()
    if len(posiciones) < 6 or len(jugadores) < 3:
        raise ValueError(
            f"Datos insuficientes: {len(posiciones)} posiciones y "
            f"{len(jugadores)} jugadores. Baja --umbral, --min-respuestas "
            f"o --min-posiciones.")

    columna = {t: i for i, (t, _) in enumerate(posiciones)}
    fila = {j: i for i, (j, _) in enumerate(jugadores)}
    X = np.full((len(fila), len(columna)), np.nan)

    for j, t, v in db.execute("""
            SELECT v.jugador, v.tablero, v.valor FROM valores v
            JOIN sel_j a ON a.id = v.jugador
            JOIN sel_t b ON b.id = v.tablero
            WHERE ABS(v.valor) > ?""", (u,)):
        X[fila[j], columna[t]] = 1.0 if v > 0 else 0.0
    db.close()

    # Que posicion es cada P<id>
    pd.DataFrame({
        "Pregunta": [f"P{t}" for t, _ in posiciones],
        "Tablero": ["/".join(c[i:i + 8] for i in range(0, 64, 8))
                    for _, c in posiciones],
    }).to_csv("posiciones.csv", sep=";", index=False, encoding="utf-8-sig")

    pd.DataFrame(
        X, index=pd.Index([n for _, n in jugadores], name="Jugador"),
        columns=[f"P{t}" for t, _ in posiciones],
    ).to_csv("matriz_rasch.csv", sep=";", encoding="utf-8-sig",
             float_format="%.0f")

    # Se reutilizan las validaciones de tu script
    return cargar_csv("matriz_rasch.csv", ";", min_respuestas)


if __name__ == "__main__":
    rasch.cargar_datos = cargar_db
    sys.argv = [sys.argv[0]] + resto
    try:
        rasch.main()
    except ValueError as e:
        print(f"ERROR: {e}")
        sys.exit(1)