"""Archivo 2: Diseno inverso de electrodos 2D para campo cuadrupolar.
"""
from pathlib import Path
import json
import numpy as np
from ejemplos_ajuste import busqueda_coordenadas, guardar

# Parametros fijos del problema (adimensionales, l = 10 cm)
LX, LZ = 3.05, 2.05      # Hoja real de 30.5 cm x 20.5 cm
ANCHO_TRAZO = 0.06       # 0.6 cm (6 mm de pintura conductora)
R_UTIL = 0.25            # Region util: [-0.25, 0.25]^2 (5 cm x 5 cm)
G_OBJ = 4.0              # Gradiente adimensional objetivo fijo
E_ESC = G_OBJ * R_UTIL   # Escala global no nula (= 1.0)
MARGEN_BORDE = 0.05      # 0.5 cm de margen libre respecto al borde

# 25 puntos de control fijos en la region util
COORDS = np.linspace(-R_UTIL, R_UTIL, 5)
PUNTOS_CONTROL = [(float(xx), float(zz)) for zz in COORDS for xx in COORDS]


def resolver_laplace(xi, zeta, fijo, voltaje, tolerancia=1e-8, max_barridos=15000):
    """Gauss-Seidel por dos colores con sobrerrelajacion (borde exterior aislado)."""
    gx = 1.0 / (xi[1] - xi[0])**2
    gz = 1.0 / (zeta[1] - zeta[0])**2
    diagonal = np.full(fijo.shape, 2.0 * gx + 2.0 * gz)
    diagonal[:, [0, -1]] -= gx
    diagonal[[0, -1], :] -= gz

    def vecinos(u):
        suma = np.zeros_like(u)
        suma[:, 1:] += gx * u[:, :-1]
        suma[:, :-1] += gx * u[:, 1:]
        suma[1:, :] += gz * u[:-1, :]
        suma[:-1, :] += gz * u[1:, :]
        return suma

    u = voltaje.copy()
    j, i = np.indices(fijo.shape)
    colores = [((i + j) % 2 == color) & ~fijo for color in (0, 1)]
    for barrido in range(max_barridos):
        for mascara in colores:
            correccion = vecinos(u) / diagonal - u
            u[mascara] += 1.65 * correccion[mascara]
        if barrido % 10 == 0:
            residuo = (vecinos(u) - diagonal * u) / diagonal
            if np.max(np.abs(residuo[~fijo])) < tolerancia:
                return u
    raise RuntimeError('Laplace no convergio')


def observar(xi, zeta, campo, puntos):
    """Interpolacion bilineal en posiciones arbitrarias."""
    return np.array([
        np.interp(zz, zeta, [np.interp(xx, xi, fila) for fila in campo])
        for xx, zz in puntos
    ])


def construir_electrodos(xi, zeta, params, familia='curva'):
    """Genera mascara y potencial para 4 electrodos simetricos.

    params = (a, b, c): abertura, extension, inclinacion/curvatura.
    Devuelve None si la geometria viola margenes o se superpone.
    """
    a, b, c = params
    limite = min(LX, LZ) / 2.0 - MARGEN_BORDE
    if a + c + ANCHO_TRAZO / 2.0 > limite or b / 2.0 > limite:
        return None

    XI, ZETA = np.meshgrid(xi, zeta)
    mitad_w = ANCHO_TRAZO / 2.0

    if familia == 'recta':
        perfil_x = a + c * (2.0 * np.abs(ZETA) / b)
        perfil_z = a + c * (2.0 * np.abs(XI) / b)
    elif familia == 'curva':
        perfil_x = a + c * (2.0 * ZETA / b)**2
        perfil_z = a + c * (2.0 * XI / b)**2
    else:
        raise ValueError(f'Familia desconocida: {familia}')

    pos = (np.abs(ZETA) <= b / 2.0) & (np.abs(np.abs(XI) - perfil_x) <= mitad_w)
    neg = (np.abs(XI) <= b / 2.0) & (np.abs(np.abs(ZETA) - perfil_z) <= mitad_w)

    if not pos.any() or not neg.any() or np.any(pos & neg):
        return None
    en_util = (np.abs(XI) <= R_UTIL) & (np.abs(ZETA) <= R_UTIL)
    if np.any((pos | neg) & en_util):
        return None

    fijo = pos | neg
    voltaje = np.zeros_like(XI)
    voltaje[pos] = 1.0
    voltaje[neg] = -1.0
    return fijo, voltaje


def evaluar(params, familia='curva', nx=76, nz=51):
    """Resuelve Laplace y calcula residuos y metricas cuadrupolares."""
    dxi, dzeta = LX / nx, LZ / nz
    xi = -LX / 2.0 + (np.arange(nx) + 0.5) * dxi
    zeta = -LZ / 2.0 + (np.arange(nz) + 0.5) * dzeta

    elec = construir_electrodos(xi, zeta, params, familia=familia)
    if elec is None:
        return None
    fijo, voltaje = elec

    u = resolver_laplace(xi, zeta, fijo, voltaje)
    du_dzeta, du_dxi = np.gradient(u, dzeta, dxi)
    ex_mapa, ez_mapa = -du_dxi, -du_dzeta

    ex = observar(xi, zeta, ex_mapa, PUNTOS_CONTROL)
    ez = observar(xi, zeta, ez_mapa, PUNTOS_CONTROL)
    px = np.array([p[0] for p in PUNTOS_CONTROL])
    pz = np.array([p[1] for p in PUNTOS_CONTROL])

    ex_obj, ez_obj = -G_OBJ * px, G_OBJ * pz
    err_x, err_z = ex - ex_obj, ez - ez_obj
    errores = np.r_[err_x, err_z]
    rms_total = float(np.sqrt(np.mean(err_x**2 + err_z**2)))

    # Gradiente efectivo, error de amplitud y error de linealidad
    denom = float(np.sum(px**2 + pz**2))
    g_eff = float(np.sum(-ex * px + ez * pz) / denom)
    err_amplitud = abs(g_eff - G_OBJ)
    rms_linealidad = float(np.sqrt(np.mean((ex + g_eff * px)**2 + (ez - g_eff * pz)**2)))

    # Punto nulo dentro de la region util
    XI, ZETA = np.meshgrid(xi, zeta)
    en_util = (np.abs(XI) <= R_UTIL) & (np.abs(ZETA) <= R_UTIL)
    mod_e = np.hypot(ex_mapa, ez_mapa)
    mod_e_util = np.where(en_util, mod_e, np.inf)
    idx_nulo = np.unravel_index(np.argmin(mod_e_util), mod_e.shape)
    punto_nulo = (float(xi[idx_nulo[1]]), float(zeta[idx_nulo[0]]))

    # Radio de la region lineal (error < 5% de E_ESC)
    err_mapa = np.hypot(ex_mapa - (-G_OBJ * XI), ez_mapa - (G_OBJ * ZETA))
    radios = np.hypot(XI, ZETA)
    fuera_tol = err_mapa > 0.05 * E_ESC
    r_lineal = float(np.min(radios[fuera_tol])) if np.any(fuera_tol) else float(np.max(radios))

    return {
        'residuos': errores / E_ESC,
        'rms_total': rms_total,
        'g_eff': g_eff,
        'err_amplitud': err_amplitud,
        'rms_linealidad': rms_linealidad,
        'punto_nulo': punto_nulo,
        'r_lineal': r_lineal,
        'xi': xi, 'zeta': zeta, 'u': u, 'fijo': fijo,
        'ex_mapa': ex_mapa, 'ez_mapa': ez_mapa
    }


def optimizar_familia(familia, iniciales, inferior, superior, res_dir):
    """Corre busqueda_coordenadas desde 3 puntos iniciales y valida en malla fina."""
    cache = {}

    def residuos(p):
        clave = tuple(np.round(p, 10))
        if clave not in cache:
            res = evaluar(p, familia=familia, nx=76, nz=51)
            cache[clave] = None if res is None else res['residuos']
        return cache[clave]

    corridas = []
    for p0 in iniciales:
        r = busqueda_coordenadas(
            residuos, p0, inferior, superior,
            paso_inicial=0.2, paso_minimo=0.02, max_evaluaciones=250
        )
        corridas.append(r)

    mejor_corrida = min(corridas, key=lambda r: r['J'])
    p_ini = np.array(iniciales[0])
    p_opt = mejor_corrida['p']

    antes = evaluar(p_ini, familia=familia, nx=76, nz=51)
    despues = evaluar(p_opt, familia=familia, nx=76, nz=51)
    antes_fino = evaluar(p_ini, familia=familia, nx=152, nz=102)
    despues_fino = evaluar(p_opt, familia=familia, nx=152, nz=102)

    guardar(
        res_dir / f'historial_{familia}.csv',
        ['evaluacion', 'a', 'b', 'c', 'J_normalizado'],
        mejor_corrida['historial']
    )

    claves = ('rms_total', 'g_eff', 'err_amplitud', 'rms_linealidad', 'r_lineal', 'punto_nulo')
    return {
        'familia': familia,
        'p_inicial': p_ini.tolist(),
        'p_optimo': p_opt.tolist(),
        'p_inicial_cm': (p_ini * 10.0).tolist(),
        'p_optimo_cm': (p_opt * 10.0).tolist(),
        'motivo_parada': mejor_corrida['motivo'],
        'costos_por_inicio': [r['J'] for r in corridas],
        'malla_76x51': {
            'inicial': {k: antes[k] for k in claves},
            'optimo': {k: despues[k] for k in claves}
        },
        'malla_152x102': {
            'inicial': {k: antes_fino[k] for k in claves},
            'optimo': {k: despues_fino[k] for k in claves}
        }
    }


def main():
    raiz = Path(__file__).resolve().parent.parent
    res_dir = raiz / 'resultados'
    res_dir.mkdir(exist_ok=True)

    inferior = [0.45, 0.30, 0.00]
    superior = [0.85, 1.10, 0.35]
    iniciales = [
        [0.65, 0.50, 0.00],
        [0.75, 0.70, 0.10],
        [0.55, 0.80, 0.20],
    ]

    resumen = {}
    for familia in ('recta', 'curva'):
        print(f'Optimizando familia: {familia}...')
        resumen[familia] = optimizar_familia(familia, iniciales, inferior, superior, res_dir)

    (res_dir / 'resumen_cuadrupolo.json').write_text(
        json.dumps(resumen, indent=2) + '\n', encoding='utf-8'
    )
    print(json.dumps(resumen, indent=2))
    print(f'\nResultados guardados en: {res_dir}')


if __name__ == '__main__':
    main()