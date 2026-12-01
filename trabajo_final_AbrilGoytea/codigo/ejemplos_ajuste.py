"""Ejemplos didacticos de la guia. Requiere Python 3 y NumPy.

No resuelve las consignas de electrodos: el ejemplo de placas es analitico.
Los datos de temperatura son sinteticos, no mediciones de laboratorio.
"""
from pathlib import Path
import csv
import numpy as np


def busqueda_coordenadas(residuos, p0, inferior, superior,
                         paso_inicial=0.2, paso_minimo=0.001,
                         max_evaluaciones=2000):
    """Minimiza mean(r**2) con pasos en parametros normalizados a [0,1].

    residuos(p) devuelve un vector de dimension fija, o None si la geometria
    es inadmisible. Un fallo del solver debe lanzar una excepcion, no None.
    No certifica minimo global ni estacionariedad en todas las direcciones.
    """
    lo, hi, p = [np.asarray(v, dtype=float) for v in (inferior, superior, p0)]
    if lo.ndim != 1 or hi.shape != lo.shape or p.shape != lo.shape:
        raise ValueError('Los parametros y limites deben ser vectores iguales')
    if not np.all(np.isfinite(np.r_[lo, hi, p])) or np.any(hi <= lo):
        raise ValueError('Limites no finitos o intervalos vacios')
    if np.any(p < lo) or np.any(p > hi):
        raise ValueError('Punto inicial fuera de los limites')
    if not 0 < paso_minimo <= paso_inicial <= 1 or max_evaluaciones < 1:
        raise ValueError('Pasos o presupuesto invalidos')
    historial = []
    dimension = None

    def evaluar(q):
        nonlocal dimension
        p_actual = lo + q * (hi - lo)
        r = residuos(p_actual.copy())
        if r is None:
            costo = float('inf')
        else:
            r = np.asarray(r, dtype=float)
            if r.ndim != 1 or r.size == 0 or not np.all(np.isfinite(r)):
                raise ValueError('Residuo vacio, no finito o no vectorial')
            if dimension is None:
                dimension = r.size
            if dimension != r.size:
                raise ValueError('Cambio la cantidad de residuos')
            costo = float(np.mean(r * r))
        historial.append([len(historial) + 1, *p_actual.tolist(), costo])
        return costo

    q = (p - lo) / (hi - lo)
    costo = evaluar(q)
    if not np.isfinite(costo):
        raise ValueError('El punto inicial debe ser admisible')
    paso = paso_inicial
    motivo = 'presupuesto de evaluaciones'
    while len(historial) < max_evaluaciones:
        mejora = False
        completo = True
        for k in range(q.size):
            candidatos = []
            for signo in (-1, 1):
                candidato = q.copy()
                candidato[k] = np.clip(q[k] + signo * paso, 0, 1)
                if np.array_equal(candidato, q):
                    continue
                if len(historial) >= max_evaluaciones:
                    completo = False
                    break
                candidatos.append((evaluar(candidato), candidato))
            if candidatos:
                nuevo_costo, nuevo_q = min(candidatos, key=lambda par: par[0])
                if nuevo_costo < costo:
                    costo, q, mejora = nuevo_costo, nuevo_q, True
            if not completo:
                break
        if not completo:
            break
        if not mejora:
            if paso <= paso_minimo:
                motivo = 'sin mejora a la escala minima explorada'
                break
            paso = max(paso / 2, paso_minimo)
    return {'p': lo + q * (hi - lo), 'J': costo,
            'motivo': motivo, 'paso': paso, 'historial': historial}


def guardar(ruta, columnas, filas):
    with ruta.open('w', newline='', encoding='utf-8') as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(columnas)
        escritor.writerows(filas)


def ejemplo_placas(salida):
    # Placas ideales infinitas: E=V/d. No hay malla ni campos de borde.
    voltaje, objetivo = 1.0, 1.25

    def residuos(p):
        return np.array([(voltaje / p[0] - objetivo) / objetivo])

    resultado = busqueda_coordenadas(residuos, [1.6], [0.2], [2.0],
                                     paso_minimo=0.0001)
    guardar(salida / 'placas_historial.csv', ['evaluacion', 'd_m', 'J'],
            resultado['historial'])
    print('Placas ideales: d = %.7f m; referencia = %.7f m; J = %.3g' %
          (resultado['p'][0], voltaje / objetivo, resultado['J']))
    print('  Parada:', resultado['motivo'])


def ejemplo_termico(salida):
    rng = np.random.default_rng(2026)
    capacidad, ambiente, H_real, sigma = 43.0, 22.0, 0.04, 0.2
    tiempos = np.linspace(0, 1800, 19)

    def predecir(H, T0):
        return ambiente + (T0 - ambiente) * np.exp(-H * tiempos / capacidad)

    # T0 se prescribe independientemente; no se toma del dato ruidoso en t=0.
    ajuste = predecir(H_real, 70.0) + rng.normal(0, sigma, tiempos.size)
    validacion = predecir(H_real, 50.0) + rng.normal(0, sigma, tiempos.size)

    def residuos(p):
        return (predecir(p[0], 70.0) - ajuste) / sigma

    exploracion = [(H, float(np.mean(residuos([H]) ** 2)))
                   for H in np.linspace(0.005, 0.1, 40)]
    inicio = min(exploracion, key=lambda par: par[1])[0]
    resultado = busqueda_coordenadas(residuos, [inicio], [0.005], [0.1],
                                     paso_minimo=0.00001)
    H = resultado['p'][0]
    guardar(salida / 'termico_barrido.csv', ['H_W_K', 'J'], exploracion)
    guardar(salida / 'termico_historial.csv', ['evaluacion', 'H_W_K', 'J'],
            resultado['historial'])
    guardar(salida / 'termico_datos_sinteticos.csv',
            ['t_s', 'ajuste_C', 'prediccion_ajuste_C',
             'validacion_C', 'prediccion_validacion_C'],
            zip(tiempos, ajuste, predecir(H, 70.0),
                validacion, predecir(H, 50.0)))
    error = float(np.sqrt(np.mean((predecir(H, 50.0) - validacion) ** 2)))
    print('Datos SINTETICOS: H ajustado = %.7f W/K; H generador = %.7f W/K' %
          (H, H_real))
    print('  RMS de prediccion en el segundo ensayo = %.5f C' % error)
    print('  Parada:', resultado['motivo'])


if __name__ == '__main__':
    salida = Path(__file__).resolve().parent / 'resultados'
    salida.mkdir(exist_ok=True)
    ejemplo_placas(salida)
    ejemplo_termico(salida)
