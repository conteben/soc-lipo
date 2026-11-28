"""Étape 3 : robustesse des estimateurs aux erreurs de modèle et de capteur.

Le filtre utilise toujours les paramètres nominaux ; c'est la « vraie » batterie qui change.
"""
import os
from dataclasses import replace
import numpy as np
import matplotlib.pyplot as plt
from batterie import ParamsBatterie, OCV_CELL, simuler, mesurer
from profil_vol import profil_mission
from ekf_soc import ComptageCoulombs, EKFSOC, EKFSOCBiais, executer

dt = 0.1
nominal = ParamsBatterie()
SOC0 = 0.95   # état initial connu à 5 points près (supposé 1,00)

scenarios = {
    "Nominal":                              dict(p=nominal, biais=0.0),
    "Biais courant +0,5 A":                 dict(p=nominal, biais=0.5),
    "Capacité réelle 2,0 Ah (usure)":       dict(p=replace(nominal, Q_Ah=2.0), biais=0.0),
    "R0 réelle +50 %":                      dict(p=replace(nominal, R0=0.030), biais=0.0),
    "Courbe OCV décalée de -20 mV/élément": dict(p=replace(nominal, ocv_cell=OCV_CELL - 0.020), biais=0.0),
}

res = {}
print(f"{'Scénario':40s} {'Comptage':>10s} {'EKF':>10s} {'EKF+biais':>10s}   NIS EKF   biais estimé")
for nom, sc in scenarios.items():
    rng = np.random.default_rng(5)
    I = profil_mission(dt, rng, echelle=0.8)
    sim = simuler(I, dt, sc["p"], soc0=SOC0)
    v, i = mesurer(sim, biais_i=sc["biais"], rng=rng)
    vrai = sim["soc"]; apres = sim["t"] > 120
    cc, _, _ = executer(ComptageCoulombs(nominal, dt, 1.0), i, v)
    ekf, _, nis = executer(EKFSOC(nominal, dt, 1.0), i, v)
    eb = EKFSOCBiais(nominal, dt, 1.0)
    ekfb, _, _ = executer(eb, i, v)
    rms = lambda est: np.sqrt(np.mean(((est - vrai)[apres] * 100) ** 2))
    res[nom] = (sim["t"], vrai, cc, ekf, ekfb)
    print(f"{nom:40s} {rms(cc):9.2f}  {rms(ekf):9.2f}  {rms(ekfb):9.2f}   {np.mean(nis[apres]):7.2f}   {eb.biais:+.2f} A")
print("(erreurs RMS en points de SOC, après 2 minutes de vol)")

os.makedirs("figures", exist_ok=True)
fig, axes = plt.subplots(len(res), 1, figsize=(9, 2.2 * len(res)), sharex=True)
for ax, (nom, (t, vrai, cc, ekf, ekfb)) in zip(axes, res.items()):
    ax.plot(t/60, (cc - vrai)*100, "--", label="comptage")
    ax.plot(t/60, (ekf - vrai)*100, label="EKF")
    ax.plot(t/60, (ekfb - vrai)*100, label="EKF + biais")
    ax.axhline(0, c="k", lw=0.5); ax.set_ylim(-8, 12); ax.set_title(nom, fontsize=9); ax.grid(alpha=.3)
axes[0].legend(ncol=3, fontsize=8)
axes[-1].set_xlabel("Temps (min)")
fig.supylabel("Erreur de SOC (points)")
fig.tight_layout(); fig.savefig("figures/robustesse.png", dpi=150)
print("Figure enregistrée : figures/robustesse.png")
