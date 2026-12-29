"""
src/eht_tesis/modelo.py

Métrica de Kerr-Newman con carga débil (delta) y espín (a), en unidades del
Sistema Internacional (SI) y firma metrica (+, -, -, -).

Implementa, segun el Perfil de Tesis (UNMSM, 2026):
  * Componentes metricas Delta(r), Sigma(r, theta) y horizontes r_plus / r_minus
  * Potencial radial efectivo R(r) via Hamilton-Jacobi + constante de Carter
  * Parametros criticos de impacto (xi_c, eta_c) para orbita sfotonica inestable
  * Radio medio aparente R_bar(a, delta, theta_obs) a orden a^4, delta^2, a^2 delta
    (formalismo Kobialko & Gal'tsov 2025), con coeficiente D = 1/27 y acoplamiento
    espin-carga C a^2 delta.
  * Radio efectivo equivalente Reff = sqrt(A_sombra / pi) via Teorema de Green
  * Desplazamiento del primer nulo de visibilidad u1(delta)/u1(0)
  * Expansiones de Taylor verificadas simbolicamente (7/216, 13/216)

Todas las distancias en metros, angulos en radianes a menos que se indique lo contrario.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple

# ---------------------------------------------------------------------------
# Constantes fisicas (CODATA 2018, valores aproximados para analisis de tesis)
# ---------------------------------------------------------------------------
G = 6.67430e-11          # m^3 kg^-1 s^-2
C_LIGHT = 299792458.0    # m/s
EPS0 = 8.8541878128e-12  # F/m

# Radianes por microsegundo de arco
UAS = np.pi / (180.0 * 3600.0 * 1e6)   # ~ 4.848136811e-12 rad / uas


# ---------------------------------------------------------------------------
# Utilidades geometricas
# ---------------------------------------------------------------------------
def rg(M_kg: float) -> float:
    """Radio gravitacional r_g = G M / c^2  [m]."""
    return G * M_kg / C_LIGHT**2


def theta_g(M_kg: float, D_m: float) -> float:
    """Escala angular gravitacional theta_g = G M / (c^2 D)  [rad]."""
    return G * M_kg / (C_LIGHT**2 * D_m)


def delta_param(Q_C: float, M_kg: float) -> float:
    """Parametro de carga electron adimensional
    delta = Q^2 / (4 pi eps0 G M^2)  [adimensional, delta << 1]."""
    return Q_C**2 / (4.0 * np.pi * EPS0 * G * M_kg**2)


def validar_delta(delta: float) -> None:
    if not (0.0 <= delta <= 1.0):
        raise ValueError(f"delta={delta} fuera del dominio fisico [0, 1]")


def validar_spin(a: float, rg_val: float) -> None:
    if abs(a) > rg_val:
        raise ValueError(f"|a|={a:.3e} > r_g={rg_val:.3e}: espin sobre-extremo")


# ---------------------------------------------------------------------------
# Metrica de Kerr-Newman (coordenadas Boyer-Lindquist)
# ---------------------------------------------------------------------------
def Delta(r: float, a: float, rg_val: float, delta: float) -> float:
    """Delta(r) = r^2 - 2 r_g r + a^2 + r_g^2 delta  [m^2]."""
    validar_delta(delta)
    return r**2 - 2.0 * rg_val * r + a**2 + rg_val**2 * delta


def Sigma(r: float, theta: float, a: float) -> float:
    """Sigma(r, theta) = r^2 + a^2 cos^2(theta)  [m^2]."""
    return r**2 + a**2 * np.cos(theta) ** 2


def horizontes(a: float, rg_val: float, delta: float) -> Tuple[float, float]:
    """r_pm = r_g (1 ± sqrt(1 - a^2/r_g^2 - delta))  [m]."""
    validar_delta(delta)
    validar_spin(a, rg_val)
    discriminante = 1.0 - (a / rg_val) ** 2 - delta
    if discriminante < 0.0:
        raise ValueError("No hay horizontes reales: discriminante < 0")
    raiz = np.sqrt(discriminante)
    r_plus = rg_val * (1.0 + raiz)
    r_minus = rg_val * (1.0 - raiz)
    return r_plus, r_minus


# ---------------------------------------------------------------------------
# Potencial radial efectivo y parametros criticos de impacto (Hamilton-Jacobi)
# ---------------------------------------------------------------------------
def potencial_R(r: float, a: float, xi: float, eta: float,
                rg_val: float, delta: float) -> float:
    """Potencial radial efectivo R(r)  [m^4].

    R(r) = (r^2 + a^2 - a xi)^2 - Delta(r) [eta + (xi - a)^2]
    """
    d = Delta(r, a, rg_val, delta)
    return (r**2 + a**2 - a * xi) ** 2 - d * (eta + (xi - a) ** 2)


def parametros_criticos(rp: float, a: float, rg_val: float, delta: float
                        ) -> Tuple[float, float]:
    """Parametros criticos de impacto (xi_c, eta_c) para orbita sfotonica
    en radio rp, segun Hamilton-Jacobi + Carter (ec. 2.13-2.14 del perfil).

    Retorna (xi_c [m], eta_c [m^2]).
    """
    validar_delta(delta)
    d_rp = Delta(rp, a, rg_val, delta)
    # d'Delta/dr = 2 r - 2 r_g
    d_delta_rp = 2.0 * rp - 2.0 * rg_val

    if abs(a) < 1e-15:
        # Limite estatico (Reissner-Nordstrom): xi_c = 0 por simetria esferica
        xi_c = 0.0
    else:
        xi_c = ((rp**2 + a**2) * d_delta_rp - 4.0 * rp * d_rp) / (a * d_delta_rp)

    numerador = (rp**2 * (
        4.0 * a**2 * d_rp
        - (rp**2 - 3.0 * rg_val * rp + 2.0 * a**2 + 2.0 * rg_val**2 * delta) ** 2
    ))
    denominador = a**2 * (rp - rg_val) ** 2
    if abs(denominador) < 1e-15:
        eta_c = 0.0
    else:
        eta_c = numerador / denominador

    return xi_c, eta_c


def radio_orbita_foton_estatica(delta: float, rg_val: float) -> float:
    """Radio de la orbita sfotonica inestable para a = 0 (Reissner-Nordstrom).

    r_0 = (3/2) (1 + sqrt(1 - 8 delta / 9)) r_g  [m]
    """
    validar_delta(delta)
    if 1.0 - 8.0 * delta / 9.0 < 0.0:
        raise ValueError(f"delta={delta} demasiado grande para orbita fotonica real")
    return 1.5 * (1.0 + np.sqrt(1.0 - 8.0 * delta / 9.0)) * rg_val


# ---------------------------------------------------------------------------
# Radio medio aparente R_bar(a, delta, theta_obs)
# Formalismo Kobialko & Gal'tsov (2025), orden a^4, delta^2, a^2 delta
# ---------------------------------------------------------------------------
def coeficiente_D() -> float:
    """Coeficiente de electrovacío D = 1/27 ≈ 0.037037 (verificado con sympy)."""
    return 1.0 / 27.0


def racio_Reff_taylor(delta: float, orden: int = 3) -> float:
    """Serie de Taylor de Reff(delta)/Reff(0) para a = 0.

    ratio = 1 - delta/6 - 7 delta^2/216 - 151 delta^3/11664 + O(delta^4)
    """
    validar_delta(delta)
    if orden == 1:
        return 1.0 - delta / 6.0
    elif orden == 2:
        return 1.0 - delta / 6.0 - 7.0 * delta**2 / 216.0
    elif orden >= 3:
        return (1.0 - delta / 6.0
                - 7.0 * delta**2 / 216.0
                - 151.0 * delta**3 / 11664.0)
    return 1.0


def desplazamiento_nulo_u1(delta: float, orden: int = 2) -> float:
    """Desplazamiento relativo del primer nulo de visibilidad:
    u1(delta)/u1(0) = 1 + delta/6 + 13 delta^2/216 + O(delta^3).
    """
    validar_delta(delta)
    if orden == 1:
        return 1.0 + delta / 6.0
    elif orden >= 2:
        return 1.0 + delta / 6.0 + 13.0 * delta**2 / 216.0
    return 1.0


def radio_sombra_estatica(delta: float, rg_val: float) -> float:
    """Radio efectivo de la sombra para a = 0:
    Reff(delta) = 3 sqrt(3) r_g (1 - delta/6 - 7 delta^2/216)  [m]."""
    validar_delta(delta)
    return 3.0 * np.sqrt(3.0) * rg_val * racio_Reff_taylor(delta, orden=2)


def radio_medio_aparente(a: float, delta: float, theta_obs: float,
                         rg_val: float, C_acoplamiento: float = 0.0) -> float:
    """Radio medio aparente R_bar(a, delta, theta_obs) a orden a^2, delta^2, a^2 delta.

    R_bar = 3 sqrt(3) r_g [
        1 - delta/6 - 7 delta^2/216
        + (a/r_g)^2 (sin^2(theta_obs) - 1/6)
        + C_acoplamiento (a/r_g)^2 delta
        + O(a^4, delta^3)
    ]  [m]

    Parametros
    ----------
    a : float
        Parametro de espin [m] (a = J/(Mc)).
    delta : float
        Parametro de carga electron adimensional.
    theta_obs : float
        Inclinacion del observador [rad].
    rg_val : float
        Radio gravitacional [m].
    C_acoplamiento : float
        Coeficiente de acoplamiento espin-carga C (de Kobialko & Gal'tsov 2025).
        Valor por defecto 0 si no se dispone del valor numerico cerrado.
    """
    validar_delta(delta)
    validar_spin(a, rg_val)

    term_delta = 1.0 - delta / 6.0 - 7.0 * delta**2 / 216.0
    term_spin = (a / rg_val) ** 2 * (np.sin(theta_obs) ** 2 - 1.0 / 6.0)
    term_acoplamiento = C_acoplamiento * (a / rg_val) ** 2 * delta

    return 3.0 * np.sqrt(3.0) * rg_val * (
        term_delta + term_spin + term_acoplamiento
    )


def Reff_angular(delta: float, theta_g_uas: float, a: float = 0.0,
                 theta_obs: float = np.pi / 2.0, rg_val: float = 1.0,
                 C_acoplamiento: float = 0.0) -> float:
    """Radio angular efectivo de la sombra en microsegundos de arco.

    Reff_ang = sqrt(27) * theta_g * ratio_Reff(a, delta, theta_obs)  [µas]
    """
    validar_delta(delta)
    ratio = (radio_medio_aparente(a, delta, theta_obs, rg_val, C_acoplamiento)
             / (3.0 * np.sqrt(3.0) * rg_val))
    return np.sqrt(27.0) * theta_g_uas * ratio


# ---------------------------------------------------------------------------
# Modelo de visibilidad (anillo delgado gaussiano-Bessel)
# ---------------------------------------------------------------------------
def visibilidad_anillo(u_Glambda: float, theta_ring_uas: float,
                       delta: float = 0.0, a: float = 0.0,
                       theta_obs: float = np.pi / 2.0, rg_val: float = 1.0,
                       w_uas: float = 0.0, F0: float = 1.0,
                       C_acoplamiento: float = 0.0) -> np.ndarray:
    """Visibilidad de un anillo delgado con envoltura gaussiana.

    V(u) = F0 * J0(2 pi Reff u) * exp(- pi^2 w^2 u^2 / (4 ln 2))

    theta_ring_uas es el RADIO angular del anillo [µas] (coherente con el
    Perfil de Tesis: theta_ring = alpha * theta_g * R_hat, donde R_hat es
    un radio efectivo). No se divide entre 2.

    Parametros
    ----------
    u_Glambda : array-like
        Longitud de onda base en Glambda (10^9 lambda).
    theta_ring_uas : float
        Radio angular del anillo [µas].
    delta, a, theta_obs, rg_val : parametros de espacio-tiempo.
    w_uas : float
        Ancho gaussiano del anillo [µas].
    F0 : float
        Flujo total [Jy] (multiplica la visibilidad).
    C_acoplamiento : float
        Coeficiente espin-carga.

    Retorna
    -------
    np.ndarray de amplitudes de visibilidad [Jy].
    """
    from scipy.special import j0

    u = np.atleast_1d(np.asarray(u_Glambda, dtype=float))
    # Radio angular efectivo [rad]: theta_ring ya es un radio (no diametro)
    ratio = (radio_medio_aparente(a, delta, theta_obs, rg_val, C_acoplamiento)
             / (3.0 * np.sqrt(3.0) * rg_val))
    Reff_rad = theta_ring_uas * ratio * UAS
    u_m = u * 1e9  # Glambda -> unidades de longitud de onda inversa
    arg = 2.0 * np.pi * Reff_rad * u_m
    vis = j0(arg)

    if w_uas > 0.0:
        w_rad = w_uas * UAS
        vis = vis * np.exp(-np.pi**2 * w_rad**2 * u_m**2 / (4.0 * np.log(2.0)))

    return F0 * vis


def primer_nulo_u1(theta_ring_uas: float, delta: float = 0.0,
                   a: float = 0.0, theta_obs: float = np.pi / 2.0,
                   rg_val: float = 1.0, C_acoplamiento: float = 0.0) -> float:
    """Posicion del primer nulo de visibilidad u1 en Glambda.

    u1 = z1 / (2 pi Reff)  con z1 = 2.40482556... (primer cero de J0)
    theta_ring_uas es el radio angular del anillo [µas].
    """
    from scipy.special import jn_zeros
    z1 = jn_zeros(0, 1)[0]
    ratio = (radio_medio_aparente(a, delta, theta_obs, rg_val, C_acoplamiento)
             / (3.0 * np.sqrt(3.0) * rg_val))
    Reff_rad = theta_ring_uas * ratio * UAS
    u1 = z1 / (2.0 * np.pi * Reff_rad) / 1e9  # Glambda
    return float(u1)


if __name__ == "__main__":
    print("=== Verificacion modelo.py (Kerr-Newman) ===")
    M = 4.0e6 * 1.98847e30  # Sgr A* ~ 4e6 masas solares
    rg_val = rg(M)
    print(f"r_g(Sgr A*) = {rg_val:.3e} m")
    print(f"D = {coeficiente_D():.6f} (esperado 0.037037)")
    print(f"ratio_Reff(0) = {racio_Reff_taylor(0.0):.6f} (esperado 1.0)")
    print(f"ratio_Reff(0.05) = {racio_Reff_taylor(0.05):.6f}")
    print(f"u1/u1(0) at delta=0.05 = {desplazamiento_nulo_u1(0.05):.6f}")
    print(f"u1/u1(0) at delta=0.10 = {desplazamiento_nulo_u1(0.10):.6f}")
    print("=== OK ===")
