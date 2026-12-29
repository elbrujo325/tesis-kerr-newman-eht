"""
src/eht_tesis/ajuste.py

Modelo fenoménico de visibilidad y ajuste chi^2 (compatibilidad con pipeline
anterior). El modelo base es el anillo delgado gaussiano-Bessel del perfil
de tesis (ec. 3.1):

    V(u; Theta) = F0 * J0(2 pi * theta_ring * u) * exp(- pi^2 w^2 u^2 / (4 ln 2))

donde theta_ring = alpha * theta_g * R_hat(a, delta, theta_obs)
y R_hat = Reff / r_g.

Incluye la degeneracion fundamental delta - theta_g - alpha (ec. 3.2 del perfil).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar, curve_fit
from scipy.special import j0

from .modelo import (
    UAS, rg, delta_param,
    radio_medio_aparente, Reff_angular, visibilidad_anillo,
)


def theta_ring_from_params(delta: float, a: float, theta_g_uas: float,
                           alpha: float, theta_obs: float,
                           rg_val: float, C_acoplamiento: float = 0.0) -> float:
    """Tamano angular del anillo de emisión [µas] (ec. 3.2 del perfil).

    theta_ring = alpha * theta_g * R_hat(a, delta, theta_obs)
    donde R_hat = Reff / r_g (radio adimensional de la sombra).
    """
    # radio_medio_aparente devuelve Reff en metros; dividir por rg_val da R_hat
    R_hat = radio_medio_aparente(a, delta, theta_obs, rg_val, C_acoplamiento) / rg_val
    return alpha * theta_g_uas * R_hat


def model_visibilidad(u_Glambda: float, delta: float, a: float,
                      theta_g_uas: float, alpha: float, F0: float,
                      w_uas: float, theta_obs: float = np.pi / 2.0,
                      rg_val: float = 1.0, C_acoplamiento: float = 0.0
                      ) -> np.ndarray:
    """Visibilidad modelo para un conjunto de parametros Theta."""
    theta_ring = theta_ring_from_params(
        delta, a, theta_g_uas, alpha, theta_obs, rg_val, C_acoplamiento)
    return visibilidad_anillo(
        u_Glambda, theta_ring, delta=delta, a=a, theta_obs=theta_obs,
        rg_val=rg_val, w_uas=w_uas, F0=F0, C_acoplamiento=C_acoplamiento)


def chi2_visibilidad(u_Glambda: np.ndarray, V_obs: np.ndarray,
                     sigma: np.ndarray, delta: float, a: float,
                     theta_g_uas: float, alpha: float, F0: float,
                     w_uas: float, theta_obs: float = np.pi / 2.0,
                     rg_val: float = 1.0, C_acoplamiento: float = 0.0
                     ) -> float:
    """Chi^2 reducido para visibilidades (ajuste punto a punto)."""
    V_model = model_visibilidad(u_Glambda, delta, a, theta_g_uas, alpha,
                                F0, w_uas, theta_obs, rg_val, C_acoplamiento)
    resid = (V_obs - V_model) / sigma
    return float(np.sum(resid**2) / max(len(u_Glambda) - 6, 1))


def ajuste_delta_grid(u_Glambda: np.ndarray, V_obs: np.ndarray,
                      sigma: np.ndarray, delta_grid: np.ndarray,
                      a: float = 0.0, theta_g_uas: float = 5.08,
                      alpha: float = 1.05, F0: float = 1.0,
                      w_uas: float = 20.0, rg_val: float = 1.0,
                      C_acoplamiento: float = 0.0) -> dict:
    """Escanea chi^2 sobre una grilla de delta y devuelve el mejor ajuste."""
    results = []
    for d in delta_grid:
        chi2 = chi2_visibilidad(u_Glambda, V_obs, sigma, d, a, theta_g_uas,
                                alpha, F0, w_uas, rg_val=rg_val,
                                C_acoplamiento=C_acoplamiento)
        results.append({"delta": float(d), "chi2_nu": chi2})
    best = min(results, key=lambda x: x["chi2_nu"])
    return {"best": best, "all": results}


def degeneracion_delta_theta_g(delta: float, theta_g_uas: float,
                               alpha: float = 1.05) -> dict:
    """Cuantifica la degeneracion estricta entre delta y theta_g.

    Un incremento en delta produce una disminución en theta_ring dada por
    dtheta/theta = -delta/6 (primer orden). Este mismo cambio se reproduce
    por una reducción idéntica en theta_g o alpha.
    """
    dtheta_over_theta = -delta / 6.0
    theta_g_equiv = theta_g_uas * (1.0 + dtheta_over_theta)
    return {
        "delta": delta,
        "dtheta_over_theta": dtheta_over_theta,
        "theta_g_equiv_uas": theta_g_equiv,
        "delta_max_approx": 0.5,  # cota sensibilidad EHT 2017/2018 (perfil, sec 1.4.1)
    }
