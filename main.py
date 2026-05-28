"""
Código para el Taller Bono Individual de Métodos Matemáticos.

Este script genera las figuras :
1. Patrones de armónicos esféricos asociados a multipolos bajos y altos.
2. Gráficas de funciones de Neumann N_0(x), N_1(x) y N_2(x).
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import sph_harm_y, yn


FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(exist_ok=True)


def plot_spherical_harmonic(ell: int, m: int) -> None:
    """
    Grafica la parte real del armónico esférico Y_l^m(theta, phi)
    en una proyección rectangular simple.

    Parámetros
    ----------
    ell:
        Número multipolar l.
    m:
        Número azimutal m, con -ell <= m <= ell.
    """
    if abs(m) > ell:
        raise ValueError("El número m debe cumplir -ell <= m <= ell.")

    theta = np.linspace(0, np.pi, 300)      # ángulo polar
    phi = np.linspace(0, 2 * np.pi, 600)    # ángulo azimutal
    phi_grid, theta_grid = np.meshgrid(phi, theta)

    # scipy.special.sph_harm_y usa la convención sph_harm_y(n, m, theta, phi)
    harmonic = sph_harm_y(ell, m, theta_grid, phi_grid)
    real_part = np.real(harmonic)

    plt.figure(figsize=(9, 4.8))
    image = plt.imshow(
        real_part,
        extent=[0, 360, 0, 180],
        origin="lower",
        aspect="auto",
        cmap="coolwarm",
    )
    plt.colorbar(image, label=rf"Re$(Y_{{{ell},{m}}})$")
    plt.xlabel(r"$\phi$ [grados]")
    plt.ylabel(r"$\theta$ [grados]")
    plt.title(rf"Parte real de $Y_{{{ell},{m}}}(\theta,\phi)$")
    plt.tight_layout()

    output_path = FIGURES_DIR / f"armonico_esferico_l{ell}_m{m}.png"
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Figura guardada: {output_path}")


def plot_spherical_harmonic_comparison() -> None:
    """
    Genera cuatro mapas para comparar multipolos bajos y altos.
    """
    harmonics = [
        (2, 0),    # multipolo bajo: cuadrupolo
        (3, 1),    # multipolo bajo
        (10, 3),   # multipolo alto
        (20, 5),   # multipolo alto
    ]

    for ell, m in harmonics:
        plot_spherical_harmonic(ell, m)


def plot_neumann_functions() -> None:
    """
    Grafica las funciones de Neumann N_0(x), N_1(x) y N_2(x)
    en el intervalo 0.01 <= x <= 20.
    """
    x = np.linspace(0.01, 20, 2000)

    n0 = yn(0, x)
    n1 = yn(1, x)
    n2 = yn(2, x)

    plt.figure(figsize=(9, 5.5))
    plt.plot(x, n0, label=r"$N_0(x)$")
    plt.plot(x, n1, label=r"$N_1(x)$")
    plt.plot(x, n2, label=r"$N_2(x)$")

    plt.axhline(0, color="black", linewidth=0.8)
    plt.xlabel(r"$x$")
    plt.ylabel(r"$N_n(x)$")
    plt.title(r"Funciones de Neumann $N_0(x)$, $N_1(x)$ y $N_2(x)$")
    plt.legend()
    plt.grid(True, alpha=0.35)

    # Se limita el eje vertical para apreciar las oscilaciones.
    # Cerca de x = 0 las funciones divergen y pueden tomar valores muy grandes.
    plt.ylim(-5, 2)
    plt.tight_layout()

    output_path = FIGURES_DIR / "funciones_neumann.png"
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Figura guardada: {output_path}")


def main() -> None:
    """
    Ejecuta la generación de todas las figuras del taller.
    """
    plot_spherical_harmonic_comparison()
    plot_neumann_functions()


if __name__ == "__main__":
    main()