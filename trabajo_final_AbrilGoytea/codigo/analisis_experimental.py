
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cuadrupolo_ajuste import evaluar, observar, G_OBJ

# Tensiones medidas en la fuente (V- conectado directo a tierra = 0.0 V)
V_POS = 15.5
V_NEG = 0.0
V_MEDIO = 0.5 * (V_POS + V_NEG)
V0 = 0.5 * (V_POS - V_NEG)

L_CM = 10.0          # Longitud de referencia l = 10 cm
SIGMA_POS_CM = 0.1   # Incertidumbre de posicion de la punta (1 mm)


def cargar_mediciones(ruta):
    x_cm, z_cm, v_med, sv = [], [], [], []
    with ruta.open('r', encoding='utf-8') as f:
        for fila in csv.DictReader(f):
            x_cm.append(float(fila['x_cm']))
            z_cm.append(float(fila['z_cm']))
            v_med.append(float(fila['V_med_V']))
            sv.append(float(fila['sigma_V_V']))
    return np.array(x_cm), np.array(z_cm), np.array(v_med), np.array(sv)


def buscar_punto(x_cm, z_cm, u, su, x_obj, z_obj, tol=0.05):
    idx = np.where((np.abs(x_cm - x_obj) < tol) & (np.abs(z_cm - z_obj) < tol))[0]
    if idx.size == 0:
        raise ValueError(f'Falta el punto ({x_obj}, {z_obj}) cm en el CSV')
    return float(u[idx[0]]), float(su[idx[0]])


def estimar_campo_y_gradiente(x_cm, z_cm, u_med, sigma_u):
    """Calcula e_xi, e_zeta por diferencias centradas en puntos vecinos y ajusta g_exp."""
    sigma_xi = SIGMA_POS_CM / L_CM
    pares = [
        ('x', -2.0, (-2.5, 0.0), (-1.5, 0.0)),
        ('x',  0.0, (-1.0, 0.0), ( 1.0, 0.0)),
        ('x',  2.0, ( 1.5, 0.0), ( 2.5, 0.0)),
        ('z', -2.0, (0.0, -2.5), (0.0, -1.5)),
        ('z',  0.0, (0.0, -1.0), (0.0,  1.0)),
        ('z',  2.0, (0.0,  1.5), (0.0,  2.5)),
    ]

    estimaciones = []
    num_g, den_g, var_num_g = 0.0, 0.0, 0.0

    for eje, pos_cm, p_menos, p_mas in pares:
        u1, su1 = buscar_punto(x_cm, z_cm, u_med, sigma_u, *p_menos)
        u2, su2 = buscar_punto(x_cm, z_cm, u_med, sigma_u, *p_mas)
        delta_adim = np.hypot(p_mas[0] - p_menos[0], p_mas[1] - p_menos[1]) / L_CM
        coord_adim = pos_cm / L_CM

        e_val = -(u2 - u1) / delta_adim
        sigma_e = np.sqrt((su1**2 + su2**2) / delta_adim**2 + 2.0 * (e_val * sigma_xi / delta_adim)**2)

        estimaciones.append({
            'eje': eje,
            'coord_cm': pos_cm,
            'coord_adim': coord_adim,
            'e_exp': float(e_val),
            'sigma_e': float(sigma_e),
            'E_exp_V_m': float(e_val * V0 / (L_CM / 100.0)),
            'sigma_E_V_m': float(sigma_e * V0 / (L_CM / 100.0))
        })

        signo = -1.0 if eje == 'x' else 1.0
        num_g += signo * e_val * coord_adim
        den_g += coord_adim**2
        var_num_g += (coord_adim * sigma_e)**2

    g_exp = float(num_g / den_g)
    sigma_g = float(np.sqrt(var_num_g) / den_g)
    return estimaciones, g_exp, sigma_g


def comparar_diseno(nombre, params, ruta_csv, fig_dir):
    x_cm, z_cm, v_med, sv = cargar_mediciones(ruta_csv)
    u_med = (v_med - V_MEDIO) / V0
    sigma_u = sv / V0

    caso = evaluar(params, familia='curva', nx=152, nz=102)
    puntos = list(zip(x_cm / L_CM, z_cm / L_CM))
    u_sim = observar(caso['xi'], caso['zeta'], caso['u'], puntos)

    residuos = u_med - u_sim
    en_util = (np.abs(x_cm) <= 2.5) & (np.abs(z_cm) <= 2.5)
    sin_centro = ~((x_cm == 0.0) & (z_cm == 0.0))

    rms_util = float(np.sqrt(np.mean(residuos[en_util]**2)))
    rms_util_sin_centro = float(np.sqrt(np.mean(residuos[en_util & sin_centro]**2)))
    rms_ext = float(np.sqrt(np.mean(residuos[~en_util]**2))) if np.any(~en_util) else 0.0

    estimaciones, g_exp, sigma_g = estimar_campo_y_gradiente(x_cm, z_cm, u_med, sigma_u)

    # Figura de 2 paneles: potencial en ejes y linealidad del campo
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)

    eje_x = np.abs(z_cm) < 1e-6
    eje_z = np.abs(x_cm) < 1e-6
    axes[0].errorbar(x_cm[eje_x], u_med[eje_x], yerr=sigma_u[eje_x],
                     fmt='o', capsize=3, label='Medido eje x (z=0)')
    axes[0].errorbar(z_cm[eje_z], u_med[eje_z], yerr=sigma_u[eje_z],
                     fmt='s', capsize=3, label='Medido eje z (x=0)')

    s_fino = np.linspace(-4.2, 4.2, 100)
    u_sim_x = observar(caso['xi'], caso['zeta'], caso['u'], [(s / L_CM, 0.0) for s in s_fino])
    u_sim_z = observar(caso['xi'], caso['zeta'], caso['u'], [(0.0, s / L_CM) for s in s_fino])
    axes[0].plot(s_fino, u_sim_x, '-', label='Simulado eje x')
    axes[0].plot(s_fino, u_sim_z, '--', label='Simulado eje z')
    axes[0].set(xlabel='Posición sobre el eje (cm)',
                ylabel=r'Potencial $u = (\varphi - V_{\mathrm{medio}})/V_0$',
                title=f'Potencial medido vs. simulado ({nombre})')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    est_x = [e for e in estimaciones if e['eje'] == 'x']
    est_z = [e for e in estimaciones if e['eje'] == 'z']
    axes[1].errorbar([e['coord_adim'] for e in est_x], [e['e_exp'] for e in est_x],
                     yerr=[e['sigma_e'] for e in est_x], fmt='o', capsize=3, label=r'$e_\xi$ experimental')
    axes[1].errorbar([e['coord_adim'] for e in est_z], [e['e_exp'] for e in est_z],
                     yerr=[e['sigma_e'] for e in est_z], fmt='s', capsize=3, label=r'$e_\zeta$ experimental')
    xi_lin = np.linspace(-0.25, 0.25, 50)
    axes[1].plot(xi_lin, -G_OBJ * xi_lin, '-', alpha=0.7, label=r'Objetivo $-g\xi$')
    axes[1].plot(xi_lin,  G_OBJ * xi_lin, '--', alpha=0.7, label=r'Objetivo $+g\zeta$')
    axes[1].set(xlabel=r'Coordenada adimensional ($\xi$ o $\zeta$)',
                ylabel=r'Campo adimensional $e = lE/V_0$',
                title=f'Campo local ($g_{{exp}} = {g_exp:.2f} \pm {sigma_g:.2f}$)')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.savefig(fig_dir / f'validacion_{nombre}.pdf')
    plt.close(fig)

    return {
        'V_POS_V': V_POS,
        'V_NEG_V': V_NEG,
        'rms_u_region_util': rms_util,
        'rms_u_region_util_sin_centro': rms_util_sin_centro,
        'rms_V_region_util': rms_util * V0,
        'rms_u_puntos_externos': rms_ext,
        'rms_V_puntos_externos': rms_ext * V0,
        'g_exp': g_exp,
        'sigma_g_exp': sigma_g,
        'G_exp_V_m2': g_exp * V0 / (L_CM / 100.0)**2,
        'sigma_G_exp_V_m2': sigma_g * V0 / (L_CM / 100.0)**2,
        'estimaciones_campo': estimaciones
    }


def main():
    raiz = Path(__file__).resolve().parent.parent
    resumen_sim = json.loads((raiz / 'resultados' / 'resumen_cuadrupolo.json').read_text(encoding='utf-8'))
    datos_dir = raiz / 'datos' / 'originales'
    proc_dir = raiz / 'datos' / 'procesados'
    fig_dir = raiz / 'figuras'
    proc_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    salida_exp = {}
    for nombre, clave in [('inicial', 'p_inicial'), ('optimizado', 'p_optimo')]:
        ruta = datos_dir / f'mediciones_{nombre}.csv'
        if ruta.exists():
            salida_exp[nombre] = comparar_diseno(nombre, resumen_sim['curva'][clave], ruta, fig_dir)
            print(f'[{nombre}] Procesado OK -> g_exp = {salida_exp[nombre]["g_exp"]:.3f} +- {salida_exp[nombre]["sigma_g_exp"]:.3f}')
        else:
            print(f'Pendiente: cargar mediciones en {ruta}')

    if salida_exp:
        (proc_dir / 'resultados_experimentales.json').write_text(
            json.dumps(salida_exp, indent=2) + '\n', encoding='utf-8'
        )


if __name__ == '__main__':
    main()
