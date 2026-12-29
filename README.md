# Análisis Perturbativo de la Sombra de Kerr-Newman con Carga Débil y Espín

**Tesis de pregrado** — Universidad Nacional Mayor de San Marcos (UNMSM)
**Tesista:** Henry Paolo Alfaro Sotil
**Asesor:** Dr. Garin Fedor Janampa Añaños
**Facultad:** Ciencias Físicas — Escuela Profesional de Física
**Perfil de tesis:** `docs/perfil_de_tesis.pdf`

---

## Resumen científico

Este repositorio implementa el análisis completo para validar un modelo de **agujero negro Kerr-Newman con carga débil ($\delta \ll 1$) y espín $a$** contra datos interferométricos reales del **Event Horizon Telescope (EHT)** para Sgr A* y M87*, siguiendo la metodología del Perfil de Tesis (2026).

### Metodología implementada

1. **Métrica Kerr-Newman completa** en SI, firma $(+,-,-,-)$:
   - Componentes $\Delta(r)$, $\Sigma(r,\theta)$, horizontes $r_\pm$.
   - Potencial radial efectivo $R(r)$ via Hamilton-Jacobi + constante de Carter.
   - Parámetros críticos de impacto $(\xi_c, \eta_c)$ para órbita sfotonica inestable.

2. **Radio medio aparente $\bar{R}(a, \delta, \theta_{\rm obs})$** a orden $a^4, \delta^2, a^2\delta$
   (formalismo Kobialko & Gal'tsov 2025), con coeficiente $D = 1/27$ y acoplamiento
   espín-carga $C a^2\delta$.

3. **Radio efectivo equivalente** $R_{\rm eff} = \sqrt{A_{\rm sombra}/\pi}$ via Teorema de Green.

4. **Desplazamiento del primer nulo de visibilidad**:
   $$u_1(\delta)/u_1(0) = 1 + \delta/6 + 13\delta^2/216 + O(\delta^3)$$

5. **Subanillos $n \geq 1$**: exponente de Lyapunov $\gamma_p(a,\delta)$ y asimetría azimutal
   $\delta_p(a,\delta)$, con predicciones para ngEHT/BHEX.

6. **Inferencia bayesiana MCMC** (`emcee` + `dynesty`) sobre visibilidades públicas EHT,
   con priors gaussianos en $\theta_g$ y $\alpha$ (Tabla 3.2 del perfil), y $\Delta\mathrm{BIC}$
   para selección de modelos.

7. **Modelo de visibilidad**: anillo delgado gaussiano-Bessel
   $$V(u) = F_0\,J_0(2\pi\theta_{\rm ring}u)\,e^{-\pi^2 w^2 u^2 / (4\ln 2)}$$
   con $\theta_{\rm ring} = \alpha\,\theta_g\,\hat{R}(a,\delta,\theta_{\rm obs})$.

---

## Estructura del repositorio

```
tesis-kerr-newman-eht/
├── src/
│   └── eht_tesis/                 # Paquete Python principal
│       ├── __init__.py            # Exports y version
│       ├── modelo.py              # Metrica KN, Hamilton-Jacobi, R(r), (xi_c, eta_c),
│       │                          # R_bar(a,delta,theta_obs), nulos u1
│       ├── subanillos.py          # gamma_p(a,delta), delta_p(a,delta), f_thin
│       ├── ajuste.py              # Modelo visibilidad, chi^2, degeneracion delta-theta_g
│       ├── mcmc.py                # Inferencia bayesiana MCMC (emcee + dynesty)
│       └── detectabilidad.py      # Cotas delta_max, Delta BIC, sensibilidad
├── scripts/
│   ├── mcmc_sgra.py               # Inferencia MCMC Sgr A* (perfil, sec 3.5)
│   ├── mcmc_m87.py                # Inferencia MCMC M87*
│   └── plot_summary.py            # Figuras de resumen (Reff vs δ, u1 vs δ, γp vs δ)
├── data/                          # UVFITS EHT (no versionados, ver .gitignore)
├── docs/
│   ├── perfil_de_tesis.pdf        # Perfil de tesis UNMSM (2026)
│   ├── INFORME_TESIS_DETALLADO.*  # Informe tecnico (LaTeX/PDF)
│   ├── INFORME_TESIS_CODIGO_CORREGIDO.md
│   └── FIGURAS_TESIS/             # Figuras para tesis (300 DPI)
├── notebooks/
│   └── pipeline_tesis.ipynb       # Pipeline interactivo (Jupyter)
├── tests/
│   └── test_modelo.py             # Tests de verificacion (pytest)
├── tesis-latex/                   # Tesis LaTeX (Overleaf-ready)
├── pyproject.toml                 # Configuracion paquete Python
├── requirements.txt               # Dependencias
├── LICENSE                        # MIT
└── README.md
```

---

## Instalación rápida

```bash
git clone https://github.com/elbrujo325/tesis-kerr-newman-eht.git
cd tesis-kerr-newman-eht

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

Dependencias clave:
- `numpy`, `scipy`, `matplotlib` — cálculo numérico y visualización
- `astropy` — requerido por `ehtim` (opcional)
- `emcee`, `dynesty` — muestreo MCMC bayesiano
- `sympy` — verificación simbólica de coeficientes (dev)

---

## Pipeline de análisis

### 1. Inferencia bayesiana MCMC — Sgr A* (método del perfil)
```bash
python scripts/mcmc_sgra.py
```
Usa 128 caminantes, 50 000 pasos, burn-in 10 000 (sec. 3.5 del perfil). Priors: $\delta\sim U(0,1)$,
$a\sim U(0,0.99)$, $\theta_g\sim N(5.08,0.15)\,\mu\mathrm{as}$ (GRAVITY),
$\alpha\sim N(1.05,0.05)$.

### 2. Inferencia bayesiana MCMC — M87*
```bash
python scripts/mcmc_m87.py
```
Priors: $\theta_g\sim N(3.80,0.20)\,\mu\mathrm{as}$.

### 3. Figuras de resumen
```bash
python scripts/plot_summary.py
```
Genera: `tesis_resumen.png` (Reff vs δ, u₁ vs δ, γₚ vs δ).

### 4. Tests de verificación teórica
```bash
pytest tests/
```
Verifica coeficientes $7/216$, $13/216$, $D=1/27$ y geometría Kerr-Newman.

### 5. Pipeline interactivo (Jupyter)
```bash
jupyter notebook notebooks/pipeline_tesis.ipynb
```

---

## Datos EHT

Los UVFITS oficiales (Sgr A* 2017, M87* 2018) se gestionan fuera del repositorio
por tamaño. Se descargan por separado y se colocan en `data/`. Ver `.gitignore`.

---

## Documentación técnica

| Archivo | Descripción |
|---------|-------------|
| `docs/perfil_de_tesis.pdf` | Perfil de tesis UNMSM (2026) |
| `docs/INFORME_TESIS_DETALLADO.pdf` | Informe técnico completo |
| `docs/INFORME_TESIS_CODIGO_CORREGIDO.md` | Resumen de implementación |
| `tesis-latex/` | Tesis de pregrado (Overleaf-ready) |

---

## Licencia

MIT License — ver [LICENSE](LICENSE).

---

## Contacto

**Henry Paolo Alfaro Sotil** — UNMSM, Facultad de Ciencias Físicas
✉️ henry.alfaro1@unmsm.edu.pe
