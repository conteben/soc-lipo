"""Étape 4 : marge de sécurité du RTH, justifiée statistiquement par Monte-Carlo.

1. Calibration : N vols sans marge -> distribution de l'erreur de prédiction du SOC d'atterrissage.
2. Marge = quantile à 99 % de l'erreur (prédiction trop optimiste).
3. Validation : N nouveaux vols avec cette marge -> taux d'atterrissages sous la réserve.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from rth import Mission, Incertitudes, simuler_vol

N = 300
m, inc = Mission(), Incertitudes()


def campagne(marge, graine):
    rng = np.random.default_rng(graine)
    r = np.array([simuler_vol(m, inc, marge, rng) for _ in range(N)])
    return r[:, 0], r[:, 1]          # SOC réel à l'atterrissage, SOC prédit


# 1. calibration
reel0, pred0 = campagne(0.0, graine=10)
erreur = (pred0 - reel0) * 100       # > 0 : prédiction trop optimiste (dangereux)
marge = max(0.0, np.quantile(erreur, 0.99)) / 100

# 2. validation sur de nouveaux tirages
reel1, _ = campagne(marge, graine=20)
reel_sans, _ = campagne(0.0, graine=20)

cible = m.soc_reserve * 100
print(f"Erreur de prédiction du SOC d'atterrissage (calibration, {N} vols) :")
print(f"  moyenne {erreur.mean():+.2f} points, écart-type {erreur.std():.2f} points, "
      f"quantile 99 % {np.quantile(erreur, 0.99):+.2f} points")
print(f"Marge de sécurité retenue : {marge*100:.1f} points de SOC\n")
for nom, r in [("Sans marge", reel_sans), (f"Avec marge {marge*100:.1f} pts", reel1)]:
    print(f"{nom:20s} : SOC à l'atterrissage moyen {r.mean()*100:5.1f} %, minimum {r.min()*100:5.1f} %, "
          f"sous la réserve de {cible:.0f} % : {np.mean(r*100 < cible - 0.5)*100:4.1f} % des vols, "
          f"sous 5 % : {np.mean(r < 0.05)*100:4.1f} %")

os.makedirs("figures", exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(erreur, bins=30, alpha=0.8)
ax[0].axvline(np.quantile(erreur, 0.99), c="r", ls="--", label="quantile 99 %")
ax[0].set_xlabel("Prédit − réel (points de SOC)"); ax[0].set_ylabel("Nombre de vols")
ax[0].set_title("Erreur de prédiction du SOC d'atterrissage"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].hist(reel_sans*100, bins=30, alpha=0.6, label="sans marge")
ax[1].hist(reel1*100, bins=30, alpha=0.6, label=f"marge {marge*100:.1f} pts")
ax[1].axvline(cible, c="k", ls="--", label="réserve visée")
ax[1].set_xlabel("SOC réel à l'atterrissage (%)"); ax[1].set_title("Validation sur de nouveaux vols")
ax[1].legend(); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig("figures/rth_marge.png", dpi=150)
print("Figure enregistrée : figures/rth_marge.png")
