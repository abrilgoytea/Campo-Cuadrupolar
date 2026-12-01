"""Archivo 1: Verificacion del solver de Laplace 2D con potencial cuadrupolar exacto.

"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def resolver_laplace(xi, zeta, fijo, valor_fijo, tolerancia=1e-8, max_barridos=20000):
    """Celdas centradas: borde exterior aislado (si no esta fijo); nodos fijos.

    Gauss-Seidel por dos colores con sobrerrelajacion (omega = 1.65).
    """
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

    u = valor_fijo.copy()
    j, i = np.indices(fijo.shape)
    colores = [((i + j) % 2 == color) & ~fijo for color in (0, 1)]

    for barrido in range(max_barridos):
        for mascara in colores:
            correccion = vecinos(u) / diagonal - u
            u[mascara] += 1.65 * correccion[mascara]
        if barrido % 10 == 0:
            residuo = (vecinos(u) - diagonal * u) / diagonal
            if np.max(np.abs(residuo[~fijo])) < tolerancia:
                return u, barrido
    raise RuntimeError('Laplace no convergio dentro del limite de barridos')


def verificar_malla(nx, nz, Lx_adim=3.05, Lz_adim=2.05, g=1.0, tolerancia=1e-8):
    """Impone u_obj = (g/2)*(xi^2 - zeta^2) en todo el borde y compara en el interior."""
    dxi = Lx_adim / nx
    dzeta = Lz_adim / nz
    xi = -Lx_adim / 2.0 + (np.arange(nx) + 0.5) * dxi
    zeta = -Lz_adim / 2.0 + (np.arange(nz) + 0.5) * dzeta
    XI, ZETA = np.meshgrid(xi, zeta)

    u_exacto = 0.5 * g * (XI**2 - ZETA**2)
    ex_exacto = -g * XI
    ez_exacto = g * ZETA

    fijo = np.zeros_like(u_exacto, dtype=bool)
    fijo[0, :] = True
    fijo[-1, :] = True
    fijo[:, 0] = True
    fijo[:, -1] = True

    valor_fijo = np.zeros_like(u_exacto)
    valor_fijo[fijo] = u_exacto[fijo]

    u_num, barridos = resolver_laplace(xi, zeta, fijo, valor_fijo, tolerancia=tolerancia)

    du_dzeta, du_dxi = np.gradient(u_num, dzeta, dxi)
    ex_num, ez_num = -du_dxi, -du_dzeta

    interior = ~fijo
    err_u = np.abs(u_num - u_exacto)[interior]
    err_e = np.hypot(ex_num - ex_exacto, ez_num - ez_exacto)[interior]

    return {
        'nx': nx, 'nz': nz, 'dxi': dxi, 'dzeta': dzeta, 'barridos': barridos,
        'err_u_max': float(np.max(err_u)),
        'err_u_rms': float(np.sqrt(np.mean(err_u**2))),
        'err_e_max': float(np.max(err_e)),
        'err_e_rms': float(np.sqrt(np.mean(err_e**2))),
        'xi': xi, 'zeta': zeta, 'u_num': u_num, 'u_exacto': u_exacto,
        'ex_num': ex_num, 'ez_num': ez_num
    }


def main():
    raiz = Path(__file__).resolve().parent.parent
    res_dir = raiz / 'resultados'
    fig_dir = raiz / 'figuras'
    res_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    mallas = [(38, 25), (76, 51), (152, 102)]
    filas = []
    ultimo = None

    print('Verificacion del solver (hoja 30.5 x 20.5 cm, g = 1.0)')
    print(f'{"Malla":>10} | {"Barridos":>8} | {"Max |du|":>11} | {"RMS u":>11} | {"Max |de|":>11} | {"RMS e":>11}')
    print('-' * 76)

    for nx, nz in mallas:
        res = verificar_malla(nx, nz, g=1.0, tolerancia=1e-8)
        ultimo = res
        filas.append([nx, nz, res['dxi'], res['dzeta'], res['barridos'],
                      res['err_u_max'], res['err_u_rms'],
                      res['err_e_max'], res['err_e_rms']])
        print(f'{nx:4d}x{nz:<4d} | {res["barridos"]:8d} | {res["err_u_max"]:11.3e} | '
              f'{res["err_u_rms"]:11.3e} | {res["err_e_max"]:11.3e} | {res["err_e_rms"]:11.3e}')

    with (res_dir / 'verificacion_mallas.csv').open('w', newline='', encoding='utf-8') as f:
        escritor = csv.writer(f)
        escritor.writerow(['nx', 'nz', 'dxi', 'dzeta', 'barridos',
                           'err_u_max', 'err_u_rms', 'err_e_max', 'err_e_rms'])
        escritor.writerows(filas)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), constrained_layout=True)

    im = axes[0].pcolormesh(ultimo['xi'], ultimo['zeta'], ultimo['u_num'],
                            shading='nearest', cmap='RdBu_r', rasterized=True)
    axes[0].contour(ultimo['xi'], ultimo['zeta'], ultimo['u_num'],
                    levels=11, colors='k', alpha=0.35, linewidths=0.6)
    salto = 12
    axes[0].quiver(ultimo['xi'][::salto], ultimo['zeta'][::salto],
                   ultimo['ex_num'][::salto, ::salto], ultimo['ez_num'][::salto, ::salto],
                   color='k', alpha=0.7)
    axes[0].set(xlabel=r'$\xi = x/l$', ylabel=r'$\zeta = z/l$',
                title='Potencial y campo numerico (152x102)', aspect='equal')
    fig.colorbar(im, ax=axes[0], label=r'$u = \varphi/V_0$')

    err_mapa = np.abs(ultimo['u_num'] - ultimo['u_exacto'])
    im2 = axes[1].pcolormesh(ultimo['xi'], ultimo['zeta'], err_mapa,
                             shading='nearest', cmap='viridis', rasterized=True)
    axes[1].set(xlabel=r'$\xi = x/l$', ylabel=r'$\zeta = z/l$',
                title=r'Error absoluto $|u_{\mathrm{num}} - u_{\mathrm{obj}}|$', aspect='equal')
    fig.colorbar(im2, ax=axes[1], label=r'$|u_{\mathrm{num}} - u_{\mathrm{obj}}|$')

    fig.savefig(fig_dir / 'verificacion_laplace.pdf')
    plt.close(fig)
    print(f'\nTabla guardada en: {res_dir / "verificacion_mallas.csv"}')
    print(f'Figura guardada en: {fig_dir / "verificacion_laplace.pdf"}')


if __name__ == '__main__':
    main()