import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d, CubicSpline
from scipy.signal import correlate

# =======================
# 1) Serie sintética
# =======================
np.random.seed(42)

N = 1000
t = np.arange(1, N + 1)

trend  = 0.005 * t
season = 2 * np.sin(2 * np.pi * t / 48) + 0.5 * np.cos(2 * np.pi * t / 24)
noise  = 0.5 * np.random.randn(N)

y_true = 10 + trend + season + noise

# =======================
# 2) Faltantes (MCAR + bloques)
# =======================
y_obs = y_true.copy()

# MCAR 15%
mcar_ratio = 0.15
idx_mcar = np.random.rand(N) < mcar_ratio

# Bloques
block_len = 20
block_starts = [150, 450, 750]
blk_mask = np.zeros(N, dtype=bool)

for s in block_starts:
    blk_mask[s-1 : min(s-1 + block_len, N)] = True

mask = idx_mcar | blk_mask
y_obs[mask] = np.nan

# =======================
# 3) Métodos de imputación
# =======================
idx = ~np.isnan(y_obs)
to, yo = t[idx], y_obs[idx]
ti = t[~idx]

# Lineal
y_lin = y_obs.copy()
f_lin = interp1d(to, yo, kind='linear', fill_value="extrapolate")
y_lin[~idx] = f_lin(ti)

# Spline cúbico
y_spl = y_obs.copy()
cs = CubicSpline(to, yo, bc_type='natural', extrapolate=True)
y_spl[~idx] = cs(ti)

# Polinómico grado 5 (normalización para estabilidad)
deg = 5
t_norm  = (to - to.mean()) / to.std()
ti_norm = (ti - to.mean()) / to.std()

coef = np.polyfit(t_norm, yo, deg)
y_poly = y_obs.copy()
y_poly[~idx] = np.polyval(coef, ti_norm)

# =======================
# 4) Métricas
# =======================
true_miss = y_true[~idx]

rmse = lambda a, b: np.sqrt(np.mean((a - b) ** 2))
mae  = lambda a, b: np.mean(np.abs(a - b))

res = {}

res['Lineal'] = {
    'RMSE': rmse(y_lin[~idx], true_miss),
    'MAE': mae(y_lin[~idx], true_miss),
    'VarRatio': np.nanvar(y_lin) / np.var(y_true)
}

res['Spline'] = {
    'RMSE': rmse(y_spl[~idx], true_miss),
    'MAE': mae(y_spl[~idx], true_miss),
    'VarRatio': np.nanvar(y_spl) / np.var(y_true)
}

res['Polinómico'] = {
    'RMSE': rmse(y_poly[~idx], true_miss),
    'MAE': mae(y_poly[~idx], true_miss),
    'VarRatio': np.nanvar(y_poly) / np.var(y_true)
}

# ===== ACF y ΔACF =====
def acf(x, max_lag=12):
    x = np.nan_to_num(x, nan=np.nanmean(x))
    x = (x - np.mean(x)) / np.std(x)
    corr = correlate(x, x, mode='full') / len(x)
    mid = len(corr) // 2
    return corr[mid:mid + max_lag + 1]

acf_true = acf(y_true)
acf_lin  = acf(y_lin)
acf_spl  = acf(y_spl)
acf_poly = acf(y_poly)

delta_acf = lambda a, b: np.mean(np.abs(a[1:] - b[1:]))

res['Lineal']['dACF']     = delta_acf(acf_true, acf_lin)
res['Spline']['dACF']     = delta_acf(acf_true, acf_spl)
res['Polinómico']['dACF'] = delta_acf(acf_true, acf_poly)

# =======================
# 5) IMPRIMIR RESULTADOS
# =======================
df = pd.DataFrame(res).T

print("\n==============================")
print(" Resultados de imputación")
print("==============================\n")
print(df.round(4))

# Guardar tabla
df.to_excel("resultados_imputacion.xlsx")

# =======================
# 6) GRÁFICAS
# =======================
plt.figure(figsize=(12, 7))

plt.subplot(2, 1, 1)
plt.plot(t, y_true, 'k-', label='Verdadero')
plt.plot(t, y_obs, 'rx', label='Observado')
plt.title('Serie y datos faltantes')
plt.legend()
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(t, y_true, 'k-', label='Verdadero')
plt.plot(t, y_lin,  'b-', label='Lineal')
plt.plot(t, y_spl,  'g--', label='Spline cúbico')
plt.plot(t, y_poly, 'm-.', label='Polinómico (deg=5)')
plt.title('Comparación de imputaciones')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
