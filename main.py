#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DESCUBRIMIENTO AUTOMATICO DE DIMENSIONES CON MODELO RASCH (v2)

Flujo:
  1. Calibracion Rasch GLOBAL (todas las preguntas): dificultades y capacidades.
  2. Residuos estandarizados del Rasch -> correlaciones por pares completos.
     (Al trabajar con residuos se elimina el artefacto de "factores de
     dificultad" y se tratan correctamente los datos faltantes.)
  3. Numero de dimensiones: analisis paralelo por simulacion bajo el propio
     modelo Rasch (el "nulo" correcto: datos unidimensionales).
  4. Clasificacion: k-means sobre las cargas del PCA de residuos + refinado
     por afinidad, con grupo minimo, categoria "Sin clasificar" y deteccion
     de preguntas "Mixtas".
  5. Capacidades por grupo con dificultades ANCLADAS a la calibracion global
     -> todos los logits estan en la misma metrica y son comparables.
  6. Error estandar, fiabilidad, ajuste infit/outfit y correlaciones
     corregidas por atenuacion entre grupos.

Entrada : CSV con ';' (fila 1 = nombres de preguntas, columna 1 = alumnos),
          valores 0, 1 o celda vacia.
Salidas : grupos_preguntas.txt, logits_alumnos.csv, logits_alumnos_detalle.csv,
          clasificacion_preguntas.csv, correlaciones_grupos.csv,
          analisis_paralelo.csv, preguntas_descartadas.csv (si procede)

Dependencias: pip install numpy pandas scipy scikit-learn
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.special import expit
from sklearn.cluster import KMeans


# ============================================================
# 1. LECTURA Y VALIDACION
# ============================================================

def cargar_datos(archivo, sep=";", min_respuestas=10):
    tabla = pd.read_csv(
        archivo, sep=sep, index_col=0,
        skipinitialspace=True, encoding="utf-8-sig"
    )
    tabla.index = tabla.index.astype(str)
    tabla.columns = tabla.columns.astype(str)

    tabla = tabla.dropna(axis=1, how="all")

    antes = int(tabla.notna().sum().sum())
    tabla = tabla.apply(pd.to_numeric, errors="coerce")
    despues = int(tabla.notna().sum().sum())
    if despues < antes:
        print(f"AVISO: {antes - despues} celdas no numericas "
              f"se han tratado como vacias.")

    valores = tabla.to_numpy(dtype=float)
    if np.any(~np.isnan(valores) & ~np.isin(valores, [0, 1])):
        raise ValueError("Las respuestas deben ser 0, 1 o celdas vacias.")

    # Alumnos sin ninguna respuesta
    con_datos = tabla.notna().sum(axis=1) > 0
    n_sin_datos = int((~con_datos).sum())
    tabla = tabla.loc[con_datos]

    # Preguntas con pocas respuestas o sin variabilidad
    descartadas = []
    conservar = []
    for nombre in tabla.columns:
        col = tabla[nombre].dropna()
        if len(col) < min_respuestas:
            descartadas.append((nombre, f"menos de {min_respuestas} respuestas"))
        elif col.nunique() < 2:
            descartadas.append((nombre, "sin variabilidad (todas iguales)"))
        else:
            conservar.append(nombre)
    tabla = tabla[conservar]

    if tabla.shape[1] < 6:
        raise ValueError("Quedan menos de 6 preguntas utilizables.")
    if tabla.shape[0] < 3:
        raise ValueError("Hay muy pocos alumnos.")

    # Avisos de fiabilidad del analisis
    n, p = tabla.shape
    cobertura = tabla.notna().to_numpy().mean()
    if n < 100:
        print(f"AVISO: solo {n} alumnos. Con tan pocos datos la estructura "
              f"dimensional y las dificultades seran inestables.")
    if p > n:
        print(f"AVISO: hay mas preguntas ({p}) que alumnos ({n}). "
              f"Los resultados seran ruidosos; interpretalos con cautela.")
    if cobertura < 0.3:
        print(f"AVISO: solo el {cobertura:.0%} de la matriz tiene respuestas.")

    return tabla, descartadas, n_sin_datos


# ============================================================
# 2. MODELO RASCH (MAP con prior normal sobre capacidades)
# ============================================================

def ajustar_rasch(X, M, b_fijas=None, theta0=None, b0=None,
                  max_iter=500, tol=1e-5, sd_theta=3.0):
    """
    X: respuestas (NaN permitido). M: mascara 1/0 de celdas observadas.
    Si b_fijas se indica, solo se estiman las capacidades (anclaje).
    """
    n, p = X.shape
    X0 = np.where(M > 0, X, 0.0)
    prec = 1.0 / sd_theta ** 2

    theta = np.zeros(n) if theta0 is None else theta0.astype(float).copy()
    if b_fijas is not None:
        b = b_fijas.astype(float).copy()
    else:
        b = np.zeros(p) if b0 is None else b0.astype(float).copy()

    convergio = False
    for _ in range(max_iter):
        theta_ant, b_ant = theta.copy(), b.copy()

        # --- capacidades (Newton) ---
        P = expit(theta[:, None] - b[None, :])
        W = P * (1 - P) * M
        res = (X0 - P) * M
        paso = (res.sum(1) - prec * theta) / (W.sum(1) + prec)
        theta = theta + np.clip(paso, -1.0, 1.0)

        # --- dificultades (Newton), solo si no estan ancladas ---
        if b_fijas is None:
            P = expit(theta[:, None] - b[None, :])
            W = P * (1 - P) * M
            res = (X0 - P) * M
            paso_b = res.sum(0) / np.maximum(W.sum(0), 1e-6)
            b = np.clip(b - np.clip(paso_b, -1.0, 1.0), -8.0, 8.0)
            # Identificacion: media de dificultades = 0
            desplaz = b.mean()
            b -= desplaz
            theta -= desplaz

        cambio = max(np.max(np.abs(theta - theta_ant)),
                     np.max(np.abs(b - b_ant)))
        if cambio < tol:
            convergio = True
            break

    # --- cantidades finales ---
    P = np.clip(expit(theta[:, None] - b[None, :]), 1e-6, 1 - 1e-6)
    var = P * (1 - P)
    W = var * M
    res = (X0 - P) * M
    Z = res / np.sqrt(var)                      # residuos estandarizados

    n_obs_p = M.sum(1)
    n_obs_i = M.sum(0)
    se_theta = 1.0 / np.sqrt(W.sum(1) + prec)
    se_b = 1.0 / np.sqrt(np.maximum(W.sum(0), 1e-6))

    puntaje = X0.sum(1)
    extremo = (n_obs_p > 0) & ((puntaje == 0) | (puntaje == n_obs_p))

    sin_datos = n_obs_p == 0
    theta = np.where(sin_datos, np.nan, theta)
    se_theta = np.where(sin_datos, np.nan, se_theta)

    return {
        "theta": theta, "b": b, "se_theta": se_theta, "se_b": se_b,
        "P": P, "Z": Z, "n_obs_p": n_obs_p, "n_obs_i": n_obs_i,
        "extremo": extremo, "convergio": convergio,
        "outfit": (Z ** 2).sum(0) / np.maximum(n_obs_i, 1),
        "infit": (res ** 2).sum(0) / np.maximum(W.sum(0), 1e-9),
    }


def fiabilidad_separacion(theta, se, extremo):
    """Fiabilidad de separacion de personas (excluye puntuaciones extremas)."""
    ok = np.isfinite(theta) & ~extremo
    if ok.sum() < 5:
        return np.nan
    var_obs = np.var(theta[ok], ddof=1)
    if var_obs <= 0:
        return np.nan
    return float(max(0.0, (var_obs - np.mean(se[ok] ** 2)) / var_obs))


# ============================================================
# 3. CORRELACIONES DE RESIDUOS (PAREJAS COMPLETAS)
# ============================================================

def correlaciones_residuales(Z, M, min_pares=20):
    """
    Correlacion de Pearson entre columnas de Z usando solo los alumnos que
    respondieron ambas preguntas. Totalmente vectorizado.
    """
    n = M.T @ M                       # alumnos comunes a cada par
    A = Z * M                         # residuos solo en celdas observadas
    C = A.T @ A                       # suma de productos en parejas completas
    S_i = A.T @ M                     # suma de z_i entre alumnos comunes
    S_j = M.T @ A                     # suma de z_j entre alumnos comunes
    Q_i = (A ** 2).T @ M
    Q_j = M.T @ (A ** 2)

    nn = np.maximum(n, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_i = S_i / nn
        mean_j = S_j / nn
        cov = C / nn - mean_i * mean_j
        var_i = Q_i / nn - mean_i ** 2
        var_j = Q_j / nn - mean_j ** 2
        R = cov / np.sqrt(var_i * var_j)

    R[n < min_pares] = 0.0
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    R = np.clip((R + R.T) / 2, -1, 1)
    np.fill_diagonal(R, 1.0)
    return R, n


def autovalores_superiores(R, k, con_vectores=False):
    p = R.shape[0]
    k = min(k, p)
    if con_vectores:
        v, vec = eigh(R, subset_by_index=[p - k, p - 1])
        return v[::-1], vec[:, ::-1]
    v = eigh(R, subset_by_index=[p - k, p - 1], eigvals_only=True)
    return v[::-1]


# ============================================================
# 4. NUMERO DE DIMENSIONES: ANALISIS PARALELO BAJO RASCH
# ============================================================

def analisis_paralelo(X, M, ajuste, R_obs, n_sim, max_grupos,
                      min_pares, rng, percentil=99):
    k = min(max_grupos, R_obs.shape[0] - 1)
    observado = autovalores_superiores(R_obs, k)

    nulos = np.zeros((n_sim, k))
    P = ajuste["P"]
    t0 = time.time()

    for s in range(n_sim):
        # Datos unidimensionales Rasch con el mismo patron de ausencias
        Xs = np.where(M > 0, (rng.random(P.shape) < P).astype(float), np.nan)
        aj = ajustar_rasch(Xs, M, theta0=np.nan_to_num(ajuste["theta"]),
                           b0=ajuste["b"], max_iter=300, tol=1e-5)
        Rs, _ = correlaciones_residuales(aj["Z"], M, min_pares)
        nulos[s] = autovalores_superiores(Rs, k)

        if (s + 1) % 10 == 0 or s + 1 == n_sim:
            print(f"   simulacion {s + 1}/{n_sim} "
                  f"({time.time() - t0:.0f}s)")

    p95 = np.percentile(nulos, percentil, axis=0)

    # Dimensiones residuales = autovalores consecutivos sobre el nulo
    extra = 0
    for o, r in zip(observado, p95):
        if o > r:
            extra += 1
        else:
            break

    n_dim = min(extra + 1, max_grupos)
    return n_dim, observado, p95


# ============================================================
# 5. CLASIFICACION DE PREGUNTAS
# ============================================================

def afinidades(R, grupos, G):
    """Correlacion media de cada pregunta con los demas miembros de cada grupo."""
    p = R.shape[0]
    R0 = R.copy()
    np.fill_diagonal(R0, 0.0)
    H = np.zeros((p, G))
    H[np.arange(p), grupos] = 1.0
    cuentas = H.sum(0)[None, :] - H           # miembros excluyendose a si misma
    suma = R0 @ H
    with np.errstate(divide="ignore", invalid="ignore"):
        aff = np.where(cuentas >= 1, suma / np.maximum(cuentas, 1), -np.inf)
    return aff


def refinar(R, grupos, G, max_iter=50):
    for _ in range(max_iter):
        aff = afinidades(R, grupos, G)
        nuevo = np.argmax(aff, axis=1)
        if np.array_equal(nuevo, grupos):
            break
        grupos = nuevo
    return grupos


def clasificar_preguntas(R, cargas, n_dim, min_preguntas, pares_medios,
                         z_crit, seed):
    """
    Devuelve: grupo (0 = sin clasificar, 1..G), estado, matriz de afinidades.
    """
    p = R.shape[0]

    if n_dim == 1:
        grupo = np.ones(p, dtype=int)
        estado = np.array(["Clasificada"] * p, dtype=object)
        return grupo, estado, np.zeros((p, 1)), 1

    # --- agrupacion inicial: k-means sobre cargas residuales ---
    X_km = cargas[:, :n_dim - 1]
    G = n_dim
    grupos = KMeans(n_clusters=G, n_init=20,
                    random_state=seed).fit_predict(X_km)
    grupos = refinar(R, grupos, G)

    # --- disolver grupos demasiado pequenos ---
    while True:
        tamanos = np.bincount(grupos, minlength=G)
        pequenos = [g for g in range(G) if 0 < tamanos[g] < min_preguntas]
        vacios = [g for g in range(G) if tamanos[g] == 0]
        if not pequenos and not vacios:
            break
        if G <= 1:
            break
        quitar = pequenos[0] if pequenos else vacios[0]
        # reasignar sus preguntas al mejor grupo restante
        aff = afinidades(R, grupos, G)
        aff[:, quitar] = -np.inf
        miembros = grupos == quitar
        grupos[miembros] = np.argmax(aff[miembros], axis=1)
        # recompactar etiquetas
        restantes = [g for g in range(G) if g != quitar]
        mapa = {g: i for i, g in enumerate(restantes)}
        grupos = np.array([mapa[g] for g in grupos])
        G -= 1
        if G > 1:
            grupos = refinar(R, grupos, G)

    # --- ordenar grupos por tamano (grupo 1 = el mayor) ---
    tamanos = np.bincount(grupos, minlength=G)
    orden = np.argsort(-tamanos)
    mapa = {g_viejo: g_nuevo for g_nuevo, g_viejo in enumerate(orden)}
    grupos = np.array([mapa[g] for g in grupos])

    # --- estado de cada pregunta ---
    aff = afinidades(R, grupos, G)
    if G == 1:
        grupo = np.ones(p, dtype=int)
        estado = np.array(["Clasificada"] * p, dtype=object)
        return grupo, estado, aff, 1

    orden_aff = np.argsort(-aff, axis=1)
    ar = np.arange(p)
    mejor_g = orden_aff[:, 0]
    mejor = aff[ar, mejor_g]
    segundo = aff[ar, orden_aff[:, 1]]

    # Referencia: afinidad media con los grupos que NO son el mejor
    aff_fin = np.where(np.isfinite(aff), aff, np.nan)
    suma_otros = np.nansum(aff_fin, axis=1) - mejor
    ref = suma_otros / (G - 1)
    separacion = mejor - ref

    # Error estandar aproximado de una diferencia de afinidades medias:
    # cada afinidad es un promedio de (m-1) correlaciones con ~n alumnos.
    m = np.bincount(grupos, minlength=G)[mejor_g]
    se = np.sqrt(2.0) / np.sqrt(max(pares_medios, 1.0) * np.maximum(m - 1, 1))
    umbral_i = z_crit * se

    estado = np.array(["Clasificada"] * p, dtype=object)
    grupo = grupos + 1

    sin_clas = separacion < umbral_i
    mixta = (~sin_clas) & (G > 2) & ((mejor - segundo) < umbral_i)

    estado[mixta] = "Mixta"
    estado[sin_clas] = "Sin clasificar"
    grupo[sin_clas] = 0

    # Un grupo que tras esto queda por debajo del minimo se disuelve
    for g in range(1, G + 1):
        if 0 < np.sum(grupo == g) < min_preguntas:
            estado[grupo == g] = "Sin clasificar"
            grupo[grupo == g] = 0

    # Renumerar los grupos supervivientes (el mayor es el Grupo 1)
    cuentas = {g: int(np.sum(grupo == g)) for g in range(1, G + 1)}
    vivos = [g for g in sorted(cuentas, key=lambda x: -cuentas[x])
             if cuentas[g] > 0]
    mapa = {g_viejo: g_nuevo + 1 for g_nuevo, g_viejo in enumerate(vivos)}
    mapa[0] = 0
    grupo = np.array([mapa[g] for g in grupo])
    aff = aff[:, [g - 1 for g in vivos]]
    G = len(vivos)

    if G == 0:
        raise ValueError("Ningun grupo alcanza el tamano minimo; "
                         "prueba con --grupos 1 o baja --min-preguntas-grupo.")

    return grupo, estado, aff, G


# ============================================================
# 6. PROGRAMA PRINCIPAL
# ============================================================

def main():
    ap = argparse.ArgumentParser(
        description="Descubrimiento de dimensiones con Rasch (residuos)"
    )
    ap.add_argument("archivo", help="CSV con la matriz de respuestas")
    ap.add_argument("--sep", default=";", help="Separador del CSV (def. ';')")
    ap.add_argument("--grupos", type=int, default=None,
                    help="Numero fijo de dimensiones (si se omite, se estima)")
    ap.add_argument("--max-grupos", type=int, default=8,
                    help="Maximo de dimensiones a buscar (def. 8)")
    ap.add_argument("--simulaciones", type=int, default=100,
                    help="Simulaciones del analisis paralelo (def. 100)")
    ap.add_argument("--percentil", type=float, default=99,
                    help="Percentil del nulo simulado que debe superarse "
                         "(def. 99; 95 es mas permisivo)")
    ap.add_argument("--min-preguntas-grupo", type=int, default=5,
                    help="Tamano minimo de un grupo (def. 5)")
    ap.add_argument("--min-respuestas", type=int, default=10,
                    help="Respuestas minimas por pregunta (def. 10)")
    ap.add_argument("--min-pares", type=int, default=20,
                    help="Alumnos comunes minimos para correlacionar "
                         "dos preguntas (def. 20)")
    ap.add_argument("--z-clasificacion", type=float, default=2.0,
                    help="Exigencia para clasificar una pregunta, en errores "
                         "estandar (def. 2; mas alto = mas 'sin clasificar')")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--salida", default=".", help="Carpeta de salida")
    args = ap.parse_args()

    os.makedirs(args.salida, exist_ok=True)
    ruta = lambda f: os.path.join(args.salida, f)
    rng = np.random.default_rng(args.semilla)

    # ---------------- Lectura ----------------
    print("Leyendo matriz...")
    tabla, descartadas, n_sin_datos = cargar_datos(
        args.archivo, args.sep, args.min_respuestas
    )
    personas = tabla.index.to_numpy()
    preguntas = tabla.columns.to_numpy()
    X = tabla.to_numpy(dtype=float)
    M = (~np.isnan(X)).astype(float)
    n, p = X.shape

    print(f"Alumnos: {n} | Preguntas: {p} | "
          f"Cobertura: {M.mean():.0%}")
    if n_sin_datos:
        print(f"  ({n_sin_datos} alumnos sin respuestas descartados)")
    if descartadas:
        print(f"  ({len(descartadas)} preguntas descartadas; "
              f"ver preguntas_descartadas.csv)")
        pd.DataFrame(descartadas, columns=["Pregunta", "Motivo"]).to_csv(
            ruta("preguntas_descartadas.csv"), sep=";", index=False,
            encoding="utf-8-sig")

    # ---------------- Rasch global ----------------
    print("Calibracion Rasch global...")
    glob = ajustar_rasch(X, M)
    if not glob["convergio"]:
        print("AVISO: la calibracion global no convergio por completo.")
    b = glob["b"]

    # ---------------- Residuos ----------------
    print("Correlaciones de residuos...")
    min_pares = args.min_pares
    R, npares = correlaciones_residuales(glob["Z"], M, min_pares)

    # ---------------- Numero de dimensiones ----------------
    tabla_pa = None
    if args.grupos is not None:
        n_dim = args.grupos
        if not 1 <= n_dim <= min(args.max_grupos, p - 1):
            raise ValueError("Numero de grupos fuera de rango.")
        print(f"Dimensiones fijadas por el usuario: {n_dim}")
    else:
        print(f"Analisis paralelo ({args.simulaciones} simulaciones "
              f"bajo el modelo Rasch)...")
        n_dim, obs, p95 = analisis_paralelo(
            X, M, glob, R, args.simulaciones, args.max_grupos,
            min_pares, rng, args.percentil
        )
        tabla_pa = pd.DataFrame({
            "Componente_residual": np.arange(1, len(obs) + 1),
            "Autovalor_observado": obs,
            "Percentil_nulo_simulado": p95,
            "Supera_nulo": obs > p95,
        })
        tabla_pa.to_csv(ruta("analisis_paralelo.csv"), sep=";", index=False,
                        encoding="utf-8-sig", float_format="%.4f")
        print(f"Dimensiones detectadas: {n_dim}")

    # ---------------- Cargas residuales y clasificacion ----------------
    n_comp = max(1, n_dim - 1)
    valores, vectores = autovalores_superiores(R, n_comp, con_vectores=True)
    cargas = vectores * np.sqrt(np.maximum(valores, 0))[None, :]

    pares_medios = npares[np.triu_indices(p, 1)].mean()

    grupo, estado, aff, G = clasificar_preguntas(
        R, cargas, n_dim, args.min_preguntas_grupo, pares_medios,
        args.z_clasificacion, args.semilla
    )

    # ---------------- Capacidades por grupo (dificultades ancladas) -----
    print("Calculando capacidades por grupo (escala comun)...")
    res = pd.DataFrame({"Persona": personas})
    det = pd.DataFrame({"Persona": personas})

    res["Global"] = glob["theta"]
    det["Global"] = glob["theta"]
    det["EE_Global"] = glob["se_theta"]
    det["N_Global"] = glob["n_obs_p"].astype(int)
    det["Extremo_Global"] = glob["extremo"]

    thetas, ses, extremos, fiabs = [], [], [], {}
    fiabs["Global"] = fiabilidad_separacion(
        glob["theta"], glob["se_theta"], glob["extremo"])

    for g in range(1, G + 1):
        idx = np.where(grupo == g)[0]
        if G == 1:
            aj = glob
        else:
            aj = ajustar_rasch(X[:, idx], M[:, idx], b_fijas=b[idx])
        nombre = f"Grupo {g}"
        res[nombre] = aj["theta"]
        det[nombre] = aj["theta"]
        det[f"EE {nombre}"] = aj["se_theta"]
        det[f"N {nombre}"] = aj["n_obs_p"].astype(int)
        det[f"Extremo {nombre}"] = aj["extremo"]
        thetas.append(aj["theta"])
        ses.append(aj["se_theta"])
        extremos.append(aj["extremo"])
        fiabs[nombre] = fiabilidad_separacion(
            aj["theta"], aj["se_theta"], aj["extremo"])

    res.insert(2, "Promedio_grupos",
               np.nanmean(np.column_stack(thetas), axis=1))

    res.to_csv(ruta("logits_alumnos.csv"), sep=";", index=False,
               encoding="utf-8-sig", float_format="%.3f")
    det.to_csv(ruta("logits_alumnos_detalle.csv"), sep=";", index=False,
               encoding="utf-8-sig", float_format="%.3f")

    # ---------------- Correlaciones entre grupos ----------------
    filas = []
    for a in range(G):
        for c in range(a + 1, G):
            ok = (np.isfinite(thetas[a]) & np.isfinite(thetas[c])
                  & ~extremos[a] & ~extremos[c])
            if ok.sum() < 10:
                continue
            r = np.corrcoef(thetas[a][ok], thetas[c][ok])[0, 1]
            ra, rc = fiabs[f"Grupo {a + 1}"], fiabs[f"Grupo {c + 1}"]
            if np.isfinite(ra) and np.isfinite(rc) and ra > 0 and rc > 0:
                r_corr = r / np.sqrt(ra * rc)
            else:
                r_corr = np.nan
            filas.append({"Grupo_A": a + 1, "Grupo_B": c + 1,
                          "Alumnos": int(ok.sum()),
                          "Correlacion": r,
                          "Correlacion_corregida": r_corr})
    tabla_corr = pd.DataFrame(filas)
    if len(tabla_corr):
        tabla_corr.to_csv(ruta("correlaciones_grupos.csv"), sep=";",
                          index=False, encoding="utf-8-sig",
                          float_format="%.3f")

    # ---------------- Archivo de preguntas ----------------
    d = {
        "Pregunta": preguntas,
        "Grupo": grupo,
        "Estado": estado,
    }
    for k in range(aff.shape[1]):
        d[f"Afinidad_{k + 1}"] = aff[:, k] if G > 1 else np.nan
    for k in range(cargas.shape[1]):
        d[f"Carga_residual_{k + 1}"] = cargas[:, k]
    d["Dificultad"] = b
    d["EE_Dificultad"] = glob["se_b"]
    d["Infit"] = glob["infit"]
    d["Outfit"] = glob["outfit"]
    d["N_respuestas"] = glob["n_obs_i"].astype(int)
    d["Prop_aciertos"] = np.nansum(np.where(M > 0, X, 0), 0) / np.maximum(
        glob["n_obs_i"], 1)

    pd.DataFrame(d).replace(-np.inf, np.nan).to_csv(
        ruta("clasificacion_preguntas.csv"), sep=";", index=False,
        encoding="utf-8-sig", float_format="%.3f")

    # ---------------- grupos_preguntas.txt ----------------
    with open(ruta("grupos_preguntas.txt"), "w", encoding="utf-8") as f:
        for g in range(1, G + 1):
            nombres = [preguntas[i] for i in np.where(grupo == g)[0]]
            f.write(f"Grupo {g}:\n{{" + "; ".join(nombres) + "}\n\n")
        sc = [preguntas[i] for i in np.where(grupo == 0)[0]]
        if sc:
            f.write("Sin clasificar:\n{" + "; ".join(sc) + "}\n\n")
        mx = [preguntas[i] for i in np.where(estado == "Mixta")[0]]
        if mx:
            f.write("Preguntas mixtas (incluidas en su grupo principal):\n{"
                    + "; ".join(mx) + "}\n")

    # ---------------- Resumen ----------------
    print("\nPROCESO TERMINADO")
    print("-" * 50)
    print(f"Alumnos: {n} | Preguntas analizadas: {p} | Grupos: {G}")
    print(f"Fiabilidad Global (separacion de personas): "
          f"{fiabs['Global']:.2f}")
    for g in range(1, G + 1):
        n_g = int(np.sum(grupo == g))
        n_m = int(np.sum((grupo == g) & (estado == "Mixta")))
        rel = fiabs[f"Grupo {g}"]
        aviso = "  <- pocas preguntas" if n_g < args.min_preguntas_grupo else ""
        print(f"Grupo {g}: {n_g} preguntas ({n_m} mixtas) | "
              f"fiabilidad {rel:.2f}{aviso}")
    n_sc = int(np.sum(grupo == 0))
    if n_sc:
        print(f"Sin clasificar: {n_sc} preguntas")

    mal_ajuste = int(np.sum((glob["infit"] > 1.3) | (glob["infit"] < 0.7)))
    print(f"Preguntas con infit fuera de 0.7-1.3: {mal_ajuste}")

    if len(tabla_corr):
        print("\nCorrelaciones corregidas por atenuacion entre grupos:")
        for _, r in tabla_corr.iterrows():
            marca = "  (muy altas: dimensiones casi identicas)" \
                if r["Correlacion_corregida"] > 0.95 else ""
            print(f"  G{int(r['Grupo_A'])}-G{int(r['Grupo_B'])}: "
                  f"{r['Correlacion_corregida']:.2f}{marca}")

    print(f"\nArchivos en: {os.path.abspath(args.salida)}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as e:
        print(f"ERROR: {e}")
        sys.exit(1)