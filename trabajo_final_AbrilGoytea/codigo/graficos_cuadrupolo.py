"""Archivo 3: Generacion de figuras finales del diseno inverso cuadrupolar.
"""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cuadrupolo_ajuste import evaluar, R_UTIL, G_OBJ


def leer_historial(ruta):
    evals, costos = [], []
    with ruta.open('r', encoding='utf-8') as f:
        for fila in csv.DictReader(f):
            j = float(fila['J_normalizado'])
            if np.isfinite(j):
                evals.append(int(fila['evaluacion']))
                costos.append(j)
    return np.array(evals), np.array(costos)


def main():
    raiz = Path(__file__).resolve().parent.parent
    res_dir = raiz / 'resultados'
    fig_dir = raiz / 'figuras'
    fig_dir.mkdir(exist_ok=True)

    resumen = json.loads((res_dir / 'resumen_cuadrupolo.json').read_text(encoding='utf-8'))
    p_ini = resumen['recta']['p_inicial']
    p_opt = resumen['recta']['p_optimo']

    antes = evaluar(p_ini, familia='recta', nx=152, nz=102)
    despues = evaluar(p_opt, familia='recta', nx=152, nz=102)

    # Figura 1: Geometria, potencial y campo a escala
    fig = plt.figure(figsize=(10.0, 4.0), constrained_layout=True)
    rejilla = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.04])
    axes = [fig.add_subplot(rejilla[0, 0]), fig.add_subplot(rejilla[0, 1])]
    barra = fig.add_subplot(rejilla[0, 2])

    for ax, caso, titulo in zip(axes, [antes, despues],
                                ['Diseño inicial (recto)', 'Diseño optimizado (recto)']):
        x_cm = caso['xi'] * 10.0
        z_cm = caso['zeta'] * 10.0
        im = ax.pcolormesh(x_cm, z_cm, caso['u'], shading='nearest',
                           cmap='RdBu_r', vmin=-1.0, vmax=1.0, rasterized=True)
        ax.contour(x_cm, z_cm, caso['u'], levels=np.linspace(-0.8, 0.8, 9),
                   colors='k', alpha=0.3, linewidths=0.5)
        ax.contour(x_cm, z_cm, caso['fijo'].astype(float), levels=[0.5],
                   colors='k', linewidths=1.2)
        salto = 12
        ax.quiver(x_cm[::salto], z_cm[::salto],
                  caso['ex_mapa'][::salto, ::salto],
                  caso['ez_mapa'][::salto, ::salto],
                  color='k', alpha=0.6)
        r_cm = R_UTIL * 10.0
        ax.add_patch(plt.Rectangle((-r_cm, -r_cm), 2 * r_cm, 2 * r_cm,
                                   fill=False, linestyle='--', edgecolor='black', linewidth=1.1))
        ax.set(xlabel='x (cm)', title=titulo, aspect='equal')

    axes[0].set_ylabel('z (cm)')
    fig.colorbar(im, cax=barra, label=r'Potencial adimensional $u = \varphi/V_0$')
    fig.savefig(fig_dir / 'geometrias_comparacion.pdf')
    plt.close(fig)

    # Figura 2: Mapa de error del campo en la region central
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), constrained_layout=True)
    for ax, caso, titulo in zip(axes, [antes, despues],
                                ['Error de campo: inicial', 'Error de campo: optimizado']):
        XI, ZETA = np.meshgrid(caso['xi'], caso['zeta'])
        err = np.hypot(caso['ex_mapa'] - (-G_OBJ * XI),
                       caso['ez_mapa'] - (G_OBJ * ZETA))
        im = ax.pcolormesh(caso['xi'] * 10.0, caso['zeta'] * 10.0, err,
                           shading='nearest', cmap='viridis', vmin=0.0, vmax=0.35,
                           rasterized=True)
        r_cm = R_UTIL * 10.0
        ax.add_patch(plt.Rectangle((-r_cm, -r_cm), 2 * r_cm, 2 * r_cm,
                                   fill=False, linestyle='--', edgecolor='white', linewidth=1.1))
        ax.set(xlabel='x (cm)', title=titulo, aspect='equal', xlim=(-5, 5), ylim=(-5, 5))

    axes[0].set_ylabel('z (cm)')
    fig.colorbar(im, ax=axes, label=r'$|\mathbf{e} - \mathbf{e}_{\mathrm{obj}}|$')
    fig.savefig(fig_dir / 'mapa_error_campo.pdf')
    plt.close(fig)

    # Figura 3: Evolucion del costo
    fig, ax = plt.subplots(figsize=(6.5, 4.0), constrained_layout=True)
    for familia, etiqueta in [('recta', 'Familia sencilla (segmentos)'),
                              ('curva', 'Familia curva (parábolas)')]:
        ev, j = leer_historial(res_dir / f'historial_{familia}.csv')
        ax.semilogy(ev, np.minimum.accumulate(j), linewidth=1.8, label=etiqueta)

    ax.set(xlabel='Número de evaluación', ylabel=r'Mejor costo acumulado $J$',
           title='Evolución del ajuste por búsqueda por coordenadas')
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig(fig_dir / 'evolucion_costo.pdf')
    plt.close(fig)

    print(f'Figuras guardadas en: {fig_dir}')


if __name__ == '__main__':
    main()