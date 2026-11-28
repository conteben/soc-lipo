"""Étape 2 : EKF contre comptage de coulombs, avec une batterie qui n'est pas pleine au décollage."""
import os
import numpy as np
import matplotlib.pyplot as plt
from batterie import ParamsBatterie, simuler, mesurer
from profil_vol import profil_mission
from ekf_soc import ComptageCoulombs, EKFSOC, executer

rng = np.random.default_rng(2)
dt = 0.1
p = ParamsBatterie()

SOC_VRAI_0 = 0.85   # la batterie n'est chargée qu'à 85 %...
SOC_SUPPOSE = 1.00  # ...mais le logiciel la suppose pleine

I = profil_mission(dt, rng, echelle=0.8)   # vol un peu moins gourmand
sim = simuler(I, dt, p, soc0=SOC_VRAI_0)
v_mes, i_mes = mesurer(sim, rng=rng)

soc_cc, _, _ = executer(ComptageCoulombs(p, dt, SOC_SUPPOSE), i_mes, v_mes)
soc_ekf, sig, nis = executer(EKFSOC(p, dt, SOC_SUPPOSE), i_mes, v_mes)

t = sim["t"]; vrai = sim["soc"]
e_cc = (soc_cc - vrai) * 100; e_ekf = (soc_ekf - vrai) * 100
i_conv = np.argmax(np.abs(e_ekf) < 1.0)
apres = t > 120

print(f"Erreur initiale supposée : {(SOC_SUPPOSE - SOC_VRAI_0)*100:+.0f} points de SOC")
print(f"EKF après la première mesure de tension : {e_ekf[0]:+.1f} points")
print(f"Comptage de coulombs : erreur finale {e_cc[-1]:+.1f} points (ne se corrige jamais)")
print(f"EKF : passe sous 1 point d'erreur après {t[i_conv]:.0f} s")
print(f"EKF : erreur RMS après 2 min {np.sqrt(np.mean(e_ekf[apres]**2)):.2f} points, "
      f"maximum {np.max(np.abs(e_ekf[apres])):.2f} points")
print(f"EKF : erreur dans l'intervalle ±3 sigma {np.mean(np.abs(e_ekf[apres]) < 300*sig[apres])*100:.0f} % du temps")
print(f"EKF : NIS moyen après 2 min {np.mean(nis[apres]):.2f} (attendu ≈ 1)")
print(f"SOC réel à l'atterrissage : {vrai[-1]*100:.1f} %, comptage de coulombs : {soc_cc[-1]*100:.1f} %, EKF : {soc_ekf[-1]*100:.1f} %")

os.makedirs("figures", exist_ok=True)
fig, ax = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
ax[0].plot(t/60, vrai*100, "k", lw=1.5, label="vrai")
ax[0].plot(t/60, soc_cc*100, "--", label="comptage de coulombs")
ax[0].plot(t/60, soc_ekf*100, label="EKF")
ax[0].set_ylabel("SOC (%)"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(t/60, e_cc, "--", label="comptage de coulombs")
ax[1].plot(t/60, e_ekf, label="EKF")
ax[1].fill_between(t/60, -300*sig, 300*sig, alpha=0.2, label="EKF ±3σ")
ax[1].set_ylim(-5, 20); ax[1].axhline(0, c="k", lw=0.5)
ax[1].set_ylabel("Erreur (points de SOC)"); ax[1].set_xlabel("Temps (min)"); ax[1].legend(); ax[1].grid(alpha=.3)
fig.suptitle("Batterie chargée à 85 %, supposée pleine : EKF contre comptage de coulombs")
fig.tight_layout(); fig.savefig("figures/ekf_vs_comptage.png", dpi=150)
print("Figure enregistrée : figures/ekf_vs_comptage.png")
