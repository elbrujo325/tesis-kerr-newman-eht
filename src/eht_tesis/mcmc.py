"""
src/eht_tesis/mcmc.py

Inferencia bayesiana MCMC sobre visibilidades públicas del EHT.

Implementa, segun el Perfil de Tesis (UNMSM, 2026):
  * Muestreo bayesiano con emcee (caminantes enlazados) y dynesty (muestreo
    anidado para evidencia bayesiana Z).
  * 128 caminantes, 50 000 pasos, burn-in de 10 000 (sec. 3.5 del perfil).
  * Priors (Tabla 3.2 del perfil):
      delta   ~ U(0, 1)
      a       ~ U(0, 0.99)
      theta_g (Sgr A*) ~ N(5.08, 0.15) µas   [GRAVITY 2020, 2022]
      theta_g (M87*)   ~ N(3.80, 0.20) µas   [Gebhardt 2011; Akiyama 2019b]
      alpha   ~ N(1.05, 0.05)                [calibracion GRMHD]
      F0      ~ U(0.1, 5.0) Jy
      w       ~ U(1.0, 35.0) µas
  * Likelihood gaussiano independiente en amplitudes |V_i|.
  * Delta BIC para seleccion de modelos (Kerr-Newman vs Kerr neutro).

Requisitos: pip install emcee dynesty
"""

from __future__ import annotations

import numpy as np
from typing import Dict, Optional

from .modelo import rg
from .ajuste import model_visibilidad, theta_ring_from_params


# ---------------------------------------------------------------------------
# Priors (Tabla 3.2 del perfil de tesis)
# ---------------------------------------------------------------------------
PRIORS_SGRA = {
    "delta": ("uniform", 0.0, 1.0),
    "a": ("uniform", 0.0, 0.99),
    "theta_g": ("gaussian", 5.08, 0.15),      # µas, GRAVITY Collaboration
    "alpha": ("gaussian", 1.05, 0.05),
    "F0": ("uniform", 0.1, 5.0),              # Jy
    "w": ("uniform", 1.0, 35.0),              # µas
}

PRIORS_M87 = {
    "delta": ("uniform", 0.0, 1.0),
    "a": ("uniform", 0.0, 0.99),
    "theta_g": ("gaussian", 3.80, 0.20),      # µas, Gebhardt et al. 2011
    "alpha": ("gaussian", 1.05, 0.05),
    "F0": ("uniform", 0.1, 5.0),              # Jy
    "w": ("uniform", 1.0, 35.0),              # µas
}

PARAM_ORDER = ["delta", "a", "theta_g", "alpha", "F0", "w"]


def lnprior(theta: np.ndarray, priors: Dict[str, tuple]) -> float:
    """Log-prior conjunto. Retorna -inf si algun parametro esta fuera de prior."""
    lp = 0.0
    for name, val in zip(PARAM_ORDER, theta):
        kind = priors[name][0]
        if kind == "uniform":
            lo, hi = priors[name][1], priors[name][2]
            if not (lo <= val <= hi):
                return -np.inf
            lp -= np.log(hi - lo)  # densidad uniforme (constante, omite const)
        elif kind == "gaussian":
            mu, sigma = priors[name][1], priors[name][2]
            lp -= 0.5 * ((val - mu) / sigma) ** 2
            lp -= np.log(sigma * np.sqrt(2.0 * np.pi))
    return lp


def lnlikelihood(theta: np.ndarray, u_Glambda: np.ndarray,
                 V_obs: np.ndarray, sigma: np.ndarray,
                 source: str = "SgrA",
                 a_fixed: Optional[float] = None,
                 C_acoplamiento: float = 0.0,
                 theta_obs: float = np.pi / 2.0,
                 M_kg: float = 4.0e6 * 1.98847e30,
                 D_m: float = 8.2e3 * 3.085677581e16
                 ) -> float:
    """Log-verosimilitud gaussiana independiente en amplitudes |V_i|."""
    delta, a, theta_g_uas, alpha, F0, w = theta

    if a_fixed is not None:
        a = a_fixed

    rg_val = rg(M_kg)

    # Modelo de visibilidad
    V_model = model_visibilidad(
        u_Glambda, delta, a, theta_g_uas, alpha, F0, w,
        theta_obs=theta_obs, rg_val=rg_val, C_acoplamiento=C_acoplamiento)

    resid = (V_obs - V_model) / sigma
    return float(-0.5 * np.sum(resid**2))


def lnposterior(theta: np.ndarray, u_Glambda: np.ndarray,
                V_obs: np.ndarray, sigma: np.ndarray,
                priors: Dict[str, tuple], **kwargs) -> float:
    """Log-posterior = log-prior + log-likelihood."""
    lp = lnprior(theta, priors)
    if not np.isfinite(lp):
        return -np.inf
    ll = lnlikelihood(theta, u_Glambda, V_obs, sigma, **kwargs)
    if not np.isfinite(ll):
        return -np.inf
    return lp + ll


# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------
def run_emcee(u_Glambda: np.ndarray, V_obs: np.ndarray, sigma: np.ndarray,
              priors: Dict[str, tuple],
              nwalkers: int = 128, nsteps: int = 50000,
              burnin: int = 10000, seed: int = 42,
              a_fixed: Optional[float] = None,
              C_acoplamiento: float = 0.0,
              theta_obs: float = np.pi / 2.0,
              M_kg: float = 4.0e6 * 1.98847e30,
              D_m: float = 8.2e3 * 3.085677581e16,
              **kwargs) -> dict:
    """Ejecuta muestreo MCMC con emcee.

    Retorna dict con cadenas, muestra plana despues de burn-in,
    y resumen de parametros (mediana + percentiles 16/84).
    """
    try:
        import emcee
    except ImportError as exc:
        raise ImportError(
            "emcee no está instalado. Ejecutar: pip install emcee"
        ) from exc

    ndim = len(PARAM_ORDER)

    # Posición inicial: valores centrales de los priors + pequeno ruido
    rng = np.random.default_rng(seed)
    p0 = []
    for name in PARAM_ORDER:
        kind = priors[name][0]
        if kind == "uniform":
            lo, hi = priors[name][1], priors[name][2]
            p0.append(rng.uniform(lo, hi, size=nwalkers))
        elif kind == "gaussian":
            mu, sigma = priors[name][1], priors[name][2]
            p0.append(rng.normal(mu, sigma * 0.1, size=nwalkers))
    p0 = np.array(p0).T  # shape (nwalkers, ndim)

    sampler = emcee.EnsembleSampler(
        nwalkers, ndim, lnposterior,
        args=(u_Glambda, V_obs, sigma, priors),
        kwargs={"a_fixed": a_fixed, "C_acoplamiento": C_acoplamiento,
                "theta_obs": theta_obs, "M_kg": M_kg, "D_m": D_m, **kwargs},
    )

    sampler.run_mcmc(p0, nsteps, progress=False)

    chain = sampler.get_chain(flat=False)  # shape (nsteps, nwalkers, ndim)
    flat_chain = chain[burnin:, :, :].reshape(-1, ndim)

    # Resumen de parametros
    summary = {}
    for i, name in enumerate(PARAM_ORDER):
        samples = flat_chain[:, i]
        summary[name] = {
            "median": float(np.median(samples)),
            "lo16": float(np.percentile(samples, 16)),
            "hi84": float(np.percentile(samples, 84)),
            "samples": samples,
        }

    return {
        "chain": chain,
        "flat_chain": flat_chain,
        "summary": summary,
        "sampler": sampler,
        "nwalkers": nwalkers,
        "nsteps": nsteps,
        "burnin": burnin,
    }


def run_dynesty(u_Glambda: np.ndarray, V_obs: np.ndarray, sigma: np.ndarray,
                priors: Dict[str, tuple],
                nlive: int = 500, seed: int = 42,
                a_fixed: Optional[float] = None,
                C_acoplamiento: float = 0.0,
                theta_obs: float = np.pi / 2.0,
                **kwargs) -> dict:
    """Ejecuta muestreo anidado con dynesty para estimar la evidencia Z."""
    try:
        import dynesty
    except ImportError as exc:
        raise ImportError(
            "dynesty no está instalado. Ejecutar: pip install dynesty"
        ) from exc

    ndim = len(PARAM_ORDER)

    def prior_transform(u: np.ndarray) -> np.ndarray:
        """Transforma cubo unitario [0,1]^ndim al espacio de priors."""
        theta = np.zeros_like(u)
        for i, name in enumerate(PARAM_ORDER):
            kind = priors[name][0]
            if kind == "uniform":
                lo, hi = priors[name][1], priors[name][2]
                theta[i] = lo + u[i] * (hi - lo)
            elif kind == "gaussian":
                mu, sigma = priors[name][1], priors[name][2]
                # Transformacion inversa de CDF normal (aproximacion Box-Muller)
                from scipy.stats import norm
                theta[i] = norm.ppf(np.clip(u[i], 1e-10, 1 - 1e-10), loc=mu, scale=sigma)
        return theta

    def loglik(theta: np.ndarray) -> float:
        return lnlikelihood(theta, u_Glambda, V_obs, sigma,
                            a_fixed=a_fixed, C_acoplamiento=C_acoplamiento,
                            theta_obs=theta_obs, **kwargs)

    sampler = dynesty.NestedSampler(loglik, prior_transform, ndim,
                                    nlive=nlive, seed=seed)
    sampler.run_nested()

    res = sampler.results
    return {
        "evidence": float(res.logz[-1]),
        "evidence_err": float(res.logzerr[-1]),
        "samples": res.samples,
        "weights": res.weights,
        "logz": res.logz,
        "result": res,
    }


def delta_bic_from_mcmc(chain_kn: np.ndarray, lnL_kn: float,
                        chain_kerr: np.ndarray, lnL_kerr: float,
                        N: int) -> dict:
    """Calcula Delta BIC a partir de resultados MCMC de ambos modelos."""
    k_kn = 6  # delta, a, theta_g, alpha, F0, w
    k_kerr = 5  # a, theta_g, alpha, F0, w (sin delta)

    bic_kn = k_kn * np.log(N) - 2.0 * lnL_kn
    bic_kerr = k_kerr * np.log(N) - 2.0 * lnL_kerr
    d_bic = bic_kn - bic_kerr

    return {
        "BIC_KN": float(bic_kn),
        "BIC_Kerr": float(bic_kerr),
        "DeltaBIC": float(d_bic),
        "interpretacion": _interpret_bic(d_bic),
    }


def _interpret_bic(d_bic: float) -> str:
    if d_bic > 6.0:
        return "Evidencia fuerte a favor del modelo Kerr neutro."
    elif d_bic > 2.0:
        return "Evidencia positiva a favor del modelo Kerr neutro."
    elif d_bic > -2.0:
        return "Modelos indistinguibles con los datos actuales."
    else:
        return "Evidencia a favor de Kerr-Newman."
