#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Genera una matriz de respuestas 0/1 (con celdas vacias) siguiendo un modelo
Rasch multidimensional, para probar descubrir_dimensiones.py.

Uso minimo:
    python generar_datos_prueba.py 400 60
Ejemplo completo:
    python generar_datos_prueba.py 500 200 --grupos 4 --correlacion 0.3 \
        --vacias 0.4 --dificultad-media 0.5 --mixtas 0.1
"""
import argparse
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="Generador de datos de prueba")
    ap.add_argument("participantes", type=int, help="Numero de alumnos")
    ap.add_argument("preguntas", type=int, help="Numero de preguntas")

    ap.add_argument("--grupos", type=int, default=3,
                    help="Dimensiones reales (def. 3)")
    ap.add_argument("--correlacion", type=float, default=0.4,
                    help="Correlacion entre capacidades de los grupos, "
                         "0-0.95 (def. 0.4). Alta = grupos dificiles de "
                         "separar; baja = grupos muy nitidos")
    ap.add_argument("--desigualdad", type=float, default=0.0,
                    help="0 = grupos del mismo tamano; 1 = muy desiguales "
                         "(def. 0)")
    ap.add_argument("--mixtas", type=float, default=0.0,
                    help="Proporcion de preguntas que miden dos dimensiones "
                         "a la vez (def. 0)")

    ap.add_argument("--dificultad-media", type=float, default=0.0,
                    help="Dificultad media en logits. Positivo = preguntas "
                         "mas dificiles (def. 0)")
    ap.add_argument("--dificultad-sd", type=float, default=1.0,
                    help="Dispersion de las dificultades (def. 1)")
    ap.add_argument("--capacidad-media", type=float, default=0.0,
                    help="Capacidad media de los alumnos (def. 0)")
    ap.add_argument("--capacidad-sd", type=float, default=1.0,
                    help="Dispersion de las capacidades (def. 1)")

    ap.add_argument("--vacias", type=float, default=0.0,
                    help="Proporcion de celdas sin contestar, 0-0.95 "
                         "(def. 0)")
    ap.add_argument("--patron-vacias", choices=["aleatorio", "bloques"],
                    default="aleatorio",
                    help="'aleatorio': celdas sueltas; 'bloques': cada "
                         "alumno contesta solo un subconjunto de preguntas "
                         "(tipo cuadernillos)")

    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--sep", default=";")
    ap.add_argument("--salida", default="respuestas.csv")
    a = ap.parse_args()

    n, p, D = a.participantes, a.preguntas, a.grupos
    if not (1 <= D <= p):
        raise SystemExit("ERROR: grupos debe estar entre 1 y preguntas.")
    if not (0 <= a.vacias < 1):
        raise SystemExit("ERROR: vacias debe estar entre 0 y 0.95.")
    rho = min(max(a.correlacion, 0.0), 0.95)
    rng = np.random.default_rng(a.semilla)

    # --- Capacidades: D dimensiones correlacionadas ---
    C = np.full((D, D), rho) + np.eye(D) * (1 - rho)
    theta = rng.multivariate_normal(np.zeros(D), C, n) * a.capacidad_sd \
        + a.capacidad_media

    # --- Pertenencia de preguntas a grupos ---
    pesos = np.exp(-a.desigualdad * 2 * np.arange(D) / max(D - 1, 1))
    pesos /= pesos.sum()
    grupo = rng.choice(D, size=p, p=pesos)
    grupo[:D] = np.arange(D)                   # al menos 1 pregunta por grupo

    # --- Preguntas mixtas: segunda dimension con peso 50 % ---
    W = np.zeros((p, D))
    W[np.arange(p), grupo] = 1.0
    es_mixta = np.zeros(p, dtype=bool)
    if D > 1 and a.mixtas > 0:
        es_mixta = rng.random(p) < a.mixtas
        for i in np.where(es_mixta)[0]:
            otra = rng.choice([g for g in range(D) if g != grupo[i]])
            W[i, grupo[i]] = W[i, otra] = 0.5

    # --- Respuestas ---
    dificultad = rng.normal(a.dificultad_media, a.dificultad_sd, p)
    capacidad_item = theta @ W.T               # alumnos x preguntas
    prob = 1 / (1 + np.exp(-(capacidad_item - dificultad)))
    X = (rng.random((n, p)) < prob).astype(float)

    # --- Celdas vacias ---
    if a.vacias > 0:
        if a.patron_vacias == "aleatorio":
            X[rng.random((n, p)) < a.vacias] = np.nan
        else:
            # Cada alumno ve un subconjunto aleatorio de preguntas
            for i in range(n):
                k = max(2, int(round(p * (1 - a.vacias))))
                ocultas = rng.choice(p, size=p - k, replace=False)
                X[i, ocultas] = np.nan

    nombres_p = [f"Pregunta{j + 1}" for j in range(p)]
    nombres_a = [f"Persona{i + 1}" for i in range(n)]
    df = pd.DataFrame(X, index=nombres_a, columns=nombres_p)
    df.index.name = "Persona"
    df.to_csv(a.salida, sep=a.sep, encoding="utf-8-sig", na_rep="",
              float_format="%.0f")

    # --- Solucion real, para comparar con el resultado del programa ---
    real = pd.DataFrame({
        "Pregunta": nombres_p,
        "Grupo_real": grupo + 1,
        "Mixta": es_mixta,
        "Dificultad_real": dificultad,
    })
    ruta_real = a.salida.rsplit(".", 1)[0] + "_real.csv"
    real.to_csv(ruta_real, sep=a.sep, index=False, encoding="utf-8-sig",
                float_format="%.3f")

    print(f"Matriz: {a.salida}  ({n} alumnos x {p} preguntas)")
    print(f"Solucion real: {ruta_real}")
    print(f"Celdas vacias: {np.isnan(X).mean():.1%} | "
          f"Proporcion media de aciertos: {np.nanmean(X):.2f}")
    print("Preguntas por grupo real: " +
          ", ".join(f"G{g + 1}={np.sum(grupo == g)}" for g in range(D)))


if __name__ == "__main__":
    main()