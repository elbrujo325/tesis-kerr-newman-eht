#!/usr/bin/env python3
"""
=================================================================================
TESIS UNMSM — INFERENCIA BAYESIANA MCMC — M87* (Kerr-Newman)
=================================================================================

Muestreo bayesiano con emcee sobre visibilidades EHT de M87*.
Priors (Tabla 3.2 del Perfil de Tesis):
  theta_g ~ N(3.80, 0.20) µas   [Gebhardt et al. 2011; Akiyama et al. 2019b]
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np

from eht_tesis.mcmc import run_emcee, PRIORS_M87, PARAM_ORDER, lnlikelihood
from eht_tesis.modelo import visibilidad_anillo

# Ruta base del proyecto (directorio padre de scripts/)
BASE_DIR = Path(__file__).resolve().parent.parent


def load_data_m87() -> tuple:
    """Carga visibilidades REALES de M87* 2018 desde data/.

    Requiere que el archivo UVFITS exista. Si no existe, falla con error claro.
    """
    ruta = BASE_DIR / "data/M87/2018_polarized/uvfits/" \
        "L2V1_M87_2018_111_b1_hops_netcal_10s_StokesI.uvfits"

    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f"No se encontró el UVFITS real de M87*: {ruta}\n"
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
    print("MCMC BAYESIANO — M87* (Kerr-Newman carga débil)")
    print("=" * 70)

    u_hz, y, sigma = load_data_m87()
    print(f"Datos: {len(y)} visibilidades, UV=[{u_hz.min()/1e9:.2f}, {u_hz.max()/1e9:.2f}] Gλ")

    M_kg = 6.5e9 * 1.98847e30  # M87* ~ 6.5e9 masas solares
    D_m = 16.8e6 * 3.085677581e16  # ~16.8 Mpc

    print("\nEjecutando emcee (128 walkers, 50000 pasos, burn-in 10000)...")
    resultado = run_emcee(
        u_hz, y, sigma, PRIORS_M87,
        nwalkers=128, nsteps=50000, burnin=10000, seed=42,
        source="M87", theta_obs=np.pi / 2.0, M_kg=M_kg, D_m=D_m,
    )

    summary = resultado["summary"]
    print("\n" + "=" * 70)
    print("RESULTADOS POSTERIORES (mediana + percentiles 16/84)")
    print("=" * 70)
    for name in PARAM_ORDER:
        s = summary[name]
        print(f"  {name:10s}: {s['median']:.4f}  [{s['lo16']:.4f}, {s['hi84']:.4f}]")

    np.savez("mcmc_m87_results.npz",
             flat_chain=resultado["flat_chain"],
             chain=resultado["chain"],
             best_delta=summary["delta"]["median"])
    print("\n--> Cadena guardada: mcmc_m87_results.npz")


if __name__ == "__main__":
    main()
