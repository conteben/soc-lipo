"""Étape 1 : simulation d'un vol et des mesures capteurs."""
import os
import numpy as np
import matplotlib.pyplot as plt
from batterie import ParamsBatterie, simuler, mesurer
from profil_vol import profil_mission

rng = np.random.default_rng(1)
dt = 0.1
p = ParamsBatterie()
I = profil_mission(dt, rng)
sim = simuler(I, dt, p, soc0=1.0)
v_mes, i_mes = mesurer(sim, rng=rng)

t = sim["t"]
print(f"Durée du vol : {t[-1]/60:.1f} min")
print(f"Courant moyen : {I.mean():.1f} A, maximum : {I.max():.1f} A")
print(f"Charge consommée : {I.sum()*dt/3.6:.0f} mAh sur {p.Q_Ah*1000:.0f} mAh")
print(f"SOC final : {sim['soc'][-1]*100:.1f} %")
print(f"Tension : {sim['v'][0]:.2f} V au départ, {sim['v'][-1]:.2f} V à l'arrivée")
print(f"Tension minimale : {sim['v'].min():.2f} V ({sim['v'].min()/3:.2f} V par élément)")

os.makedirs("figures", exist_ok=True)
fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
ax[0].plot(t/60, i_mes, lw=0.5, alpha=0.6, label="mesuré"); ax[0].plot(t/60, I, lw=1, label="vrai")
ax[0].set_ylabel("Courant (A)"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(t/60, v_mes, lw=0.5, alpha=0.6, label="mesurée"); ax[1].plot(t/60, sim["v"], lw=1, label="vraie")
ax[1].set_ylabel("Tension (V)"); ax[1].legend(); ax[1].grid(alpha=.3)
ax[2].plot(t/60, sim["soc"]*100); ax[2].set_ylabel("SOC (%)"); ax[2].set_xlabel("Temps (min)"); ax[2].grid(alpha=.3)
fig.suptitle("Vol simulé : batterie LiPo 3S 2300 mAh")
fig.tight_layout(); fig.savefig("figures/vol_simule.png", dpi=150)
print("Figure enregistrée : figures/vol_simule.png")
