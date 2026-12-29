"""
src/eht_tesis/subanillos.py

Fisica de subanillos de fotones (n >= 1) para Kerr-Newman con carga debil.

Implementa, segun el Perfil de Tesis (UNMSM, 2026):
  * Exponente de Lyapunov orbital gamma_p(a, delta) — ec. 2.24 del perfil
    gamma_p^RN(delta) = sqrt(1 - delta/9 - delta^2/18 + O(delta^3))
  * Parametro de asimetria azimutal delta_p(a, delta) — firma de arrastre de
    marcos + carga (Walia et al. 2025; Berens et al. 2026)
  * Factor de adelgazamiento exponencial f_thin = exp(-2 pi gamma_p) — Sneppen (2021)

Predicciones teoricas para ngEHT y BHEX (lineas de base espaciales).
"""

from __future__ import annotations

import numpy as np

from .modelo import validar_delta, validar_spin, rg


def lyapunov_exponent(a: float, delta: float, rg_val: float,
                      orden: int = 2) -> float:
    """Exponente de Lyapunov orbital gamma_p(a, delta).

    Para el limite estatico (a = 0, Reissner-Nordstrom):
    gamma_p^RN(delta) = sqrt(1 - delta/9 - delta^2/18 + O(delta^3))  [ec. 2.24]

    Con espin, la dependencia es acoplada con delta; se proporciona una
    expansion perturbativa a primer orden en a^2 y delta:
    gamma_p(a, delta) ≈ gamma_p^RN(delta) * (1 - k_spin * (a/r_g)^2)

    Donde k_spin es un coeficiente de orden unidad que depende de la
    metrica completa; por defecto se usa k_spin = 0.5 (estimacion perturbativa).
    """
    validar_delta(delta)
    validar_spin(a, rg_val)

    # Termino de carga (RN)
    gamma_rn = np.sqrt(1.0 - delta / 9.0 - delta**2 / 18.0)

    if abs(a) < 1e-15:
        return float(gamma_rn)

    # Correccion por espin (arrastre de marcos reduce gamma_p)
    k_spin = 0.5
    gamma_p = gamma_rn * (1.0 - k_spin * (a / rg_val) ** 2)
    return float(max(gamma_p, 1e-6))


def azimuthal_asymmetry(a: float, delta: float, rg_val: float,
                        n: int = 1) -> float:
    """Parametro de asimetria azimutal delta_p(a, delta) para subanillo n.

    Cuantifica el desplazamiento angular del centroide de los subanillos
    sucesivos inducido por arrastre de marcos + carga. Dependencia dominante
    en el espin a; la carga modula la separacion entre subanillos.

    Modelo perturbativo (estimacion para tesis):
    delta_p(a, delta) ≈ n * (a / r_g) * (1 - delta/6)
    """
    validar_delta(delta)
    validar_spin(a, rg_val)
    return float(n * (a / rg_val) * (1.0 - delta / 6.0))


def thinning_factor(gamma_p: float) -> float:
    """Factor de adelgazamiento exponencial f_thin = exp(-2 pi gamma_p).

    Sneppen (2021): la divergencia exponencial de geodesicas cercanas a la
    orbita crítica produce un adelgazamiento entre subanillos sucesivos.
    """
    return float(np.exp(-2.0 * np.pi * gamma_p))


def subring_flux_ratio(gamma_p: float, n: int = 1) -> float:
    """Ratio de flujo entre subanillos sucesivos: f_thin^(n) = exp(-2 pi gamma_p n)."""
    return float(np.exp(-2.0 * np.pi * gamma_p * n))
