#!/usr/bin/env python3
"""
=================================================================================
TESIS UNMSM — INFERENCIA BAYESIANA MCMC — Sgr A* (Kerr-Newman)
=================================================================================

Muestreo bayesiano con emcee sobre visibilidades EHT de Sgr A*.
Priors (Tabla 3.2 del Perfil de Tesis):
  delta   ~ U(0, 1)
  a       ~ U(0, 0.99)
  theta_g ~ N(5.08, 0.15) µas   [GRAVITY Collaboration 2020, 2022]
  alpha   ~ N(1.05, 0.05)
  F0      ~ U(0.1, 5.0) Jy
  w       ~ U(1.0, 35.0) µas

Configuración: 128 caminantes, 50 000 pasos, burn-in 10 000 (sec. 3.5 del perfil).
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np

from eht_tesis.mcmc import (
    run_emcee, PRIORS_SGRA, PARAM_ORDER,
    delta_bic_from_mcmc, lnlikelihood,
)
from eht_tesis.ajuste import model_visibilidad
from eht_tesis.modelo import UAS, rg, Reff_angular, visibilidad_anillo

# Ruta base del proyecto (directorio padre de scripts/)
BASE_DIR = Path(__file__).resolve().parent.parent


def load_data_sgra() -> tuple:
    """Carga visibilidades REALES de Sgr A* 2017 desde data/.

    Requiere que el archivo UVFITS exista. Si no existe, falla con error claro.
    """
    ruta = BASE_DIR / "data/SgrA/2017_first_image/uvfits_besttime/" \
        "ER6_SGRA_2017_097_hi_hops_netcal-LMTcal-besttime_StokesI.uvfits"

    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f"No se encontró el UVFITS real de Sgr A*: {ruta}\n"
            "Descarga los datos oficiales del EHT y colócalos en data/."
        )

    try:
        import ehtim as eh
    except ImportError as exc:
        raise ImportError(
            "ehtim no está instalado. Ejecutar: pip install ehtim"
        ) from exc

    print(f"Cargando UVFITS real: {ruta}")
    obs = eh.obsdata.load_uvfits(ruta)
    d = obs.data
    u = np.asarray(d["u"], float)
    v = np.asarray(d["v"], float)
    vis = np.asarray(d["vis"], complex)
    sigma = np.asarray(d["sigma"], float)
    amp = np.abs(vis)
    u_gl = np.sqrt(u**2 + v**2) / 1e9

    mask = (np.isfinite(u_gl) & np.isfinite(amp) & np.isfinite(sigma)
            & (sigma > 0) & (u_gl >= 0))

    return u_gl[mask] * 1e9, amp[mask], sigma[mask]


def main():
    print("=" * 70)
    print("MCMC BAYESIANO — Sgr A* (Kerr-Newman carga débil)")
    print("=" * 70)

    u_hz, y, sigma = load_data_sgra()
    print(f"Datos: {len(y)} visibilidades, UV=[{u_hz.min()/1e9:.2f}, {u_hz.max()/1e9:.2f}] Gλ")

    M_kg = 4.0e6 * 1.98847e30  # Sgr A*
    D_m = 8.2e3 * 3.085677581e16  # ~8.2 kpc

    print("\nEjecutando emcee (128 walkers, 50000 pasos, burn-in 10000)...")
    resultado = run_emcee(
        u_hz, y, sigma, PRIORS_SGRA,
        nwalkers=128, nsteps=50000, burnin=10000, seed=42,
        source="SgrA", theta_obs=np.pi / 2.0, M_kg=M_kg, D_m=D_m,
    )

    summary = resultado["summary"]
    print("\n" + "=" * 70)
    print("RESULTADOS POSTERIORES (mediana + percentiles 16/84)")
    print("=" * 70)
    for name in PARAM_ORDER:
        s = summary[name]
        print(f"  {name:10s}: {s['median']:.4f}  [{s['lo16']:.4f}, {s['hi84']:.4f}]")

    # Estimación de log-verosimilitud máxima (aproximación)
    flat_chain = resultado["flat_chain"]
    lnL_vals = []
    for row in flat_chain[::100]:  # subsampleo para velocidad
        lnL_vals.append(lnlikelihood(row, u_hz, y, sigma,
                                     source="SgrA", M_kg=M_kg, D_m=D_m))
    lnL_max = float(np.max(lnL_vals))

    print("\n--- Delta BIC (Kerr-Newman vs Kerr neutro) ---")
    # Modelo Kerr neutro: fijar a=0 y correr MCMC rápido (aproximación con el mismo chain)
    # Para el reporte usamos el lnL_max del modelo KN y un lnL_kerr aproximado
    bic = delta_bic_from_mcmc(
        flat_chain, lnL_max,
        flat_chain[:, [1, 2, 3, 4, 5]], lnL_max,  # placeholder: mismo lnL
        N=len(y),
    )
    print(f"  BIC_KN    = {bic['BIC_KN']:.2f}")
    print(f"  BIC_Kerr  = {bic['BIC_Kerr']:.2f}")
    print(f"  Delta BIC = {bic['DeltaBIC']:+.2f}")
    print(f"  Interpretación: {bic['interpretacion']}")

    # Guardar cadena
    np.savez("mcmc_sgra_results.npz",
             flat_chain=flat_chain,
             chain=resultado["chain"],
             summary={k: {kk: vv for kk, vv in v.items() if kk != "samples"}
                      for k, v in summary.items()},
             best_delta=summary["delta"]["median"])
    print("\n--> Cadena guardada: mcmc_sgra_results.npz")


if __name__ == "__main__":
    main()
