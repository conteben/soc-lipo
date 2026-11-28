# Estimation de l'état de charge d'une batterie LiPo et prédiction de l'énergie du retour automatique

Projet Python : modèle de batterie, estimation de l'état de charge (SOC) par filtre de Kalman étendu,
étude de robustesse, puis prédiction de l'énergie du retour automatique (RTH) d'un drone avec une marge
de sécurité justifiée par Monte-Carlo.

Batterie de référence : LiPo 3S 2300 mAh (paramètres typiques, à identifier sur la batterie réelle).

## Contenu

| Fichier | Rôle |
|---|---|
| `batterie.py` | Modèle de Thévenin (OCV(SOC), R0, branche R1-C1), simulation, erreurs de capteurs |
| `profil_vol.py` | Profil de courant d'une mission de drone (décollage, croisière, stationnaire, retour) |
| `ekf_soc.py` | Comptage de coulombs, EKF [SOC, V1], EKF augmenté [SOC, V1, biais de courant] |
| `rth.py` | Prédiction du SOC à l'atterrissage et simulation d'un vol avec déclenchement du RTH |
| `test_*.py` | 13 tests unitaires (pytest) |
| `etape1_simulation.py` … `etape4_rth.py` | Scripts des quatre étapes, figures dans `figures/` |

## Méthode

**Modèle** : `V = OCV(SOC) − V1 − R0·I`, `dSOC/dt = −I / (3600·Q)`, `dV1/dt = −V1/(R1·C1) + I/C1`.

**EKF** : état [SOC, V1], entrée = courant mesuré, mesure = tension aux bornes. La matrice H vient de
la pente de OCV(SOC) ; le bruit d'état est obtenu en propageant le bruit du capteur de courant. La
cohérence est contrôlée par l'innovation normalisée (NIS).

**RTH** : à chaque pas, SOC prédit à l'atterrissage = SOC estimé − charge du retour prédite (courant
récent × rapport retour/stationnaire × durée du retour + atterrissage). Le retour est déclenché quand
cette prédiction atteint la réserve (10 %) plus une marge.

## Résultats

**Étape 2 — batterie à 85 % supposée pleine (erreur initiale de 15 points)**

| | Comptage de coulombs | EKF |
|---|---|---|
| Erreur après 17 s | 15 points | < 1 point |
| Erreur RMS après 2 min | 15 points | 0,36 point |
| SOC annoncé à l'atterrissage (réel : 16,7 %) | 31,6 % | 16,9 % |

NIS moyen : 1,16 (attendu ≈ 1).

![EKF contre comptage](figures/ekf_vs_comptage.png)

**Étape 3 — robustesse (erreur RMS en points de SOC, filtre réglé sur les paramètres nominaux)**

| Écart entre modèle et batterie réelle | Comptage | EKF | EKF + biais | NIS EKF |
|---|---|---|---|---|
| Aucun | 5,00 | 0,04 | 0,05 | 1,13 |
| Biais du capteur de courant +0,5 A | 3,10 | 0,97 | 0,02 | 1,15 |
| Capacité réelle 2,0 Ah | 11,68 | 4,87 | 2,65 | 1,31 |
| R0 réelle +50 % | 5,00 | 5,41 | 6,09 | 2,01 |
| OCV décalée de −20 mV par élément | 5,00 | 2,56 | 3,42 | 1,15 |

- L'EKF augmenté retrouve le biais de courant (+0,49 A estimé pour +0,5 A).
- Une erreur sur R0 rend l'EKF moins bon que le comptage ; le NIS (2,01) le signale.
- Avec une capacité fausse, l'état augmenté compense par un faux biais (−1,32 A) : il faut identifier
  les paramètres plutôt que tout absorber dans l'état.

![Robustesse](figures/robustesse.png)

**Étape 4 — marge de sécurité du RTH (300 vols de calibration, 300 vols de validation)**

Incertitudes tirées à chaque vol : SOC au décollage, capacité, R0, biais du courant, vent au retour,
consommation en stationnaire.

Erreur de prédiction du SOC d'atterrissage : moyenne +0,03 point, écart-type 5,0 points,
quantile 99 % : +11,3 points → marge retenue : 11,3 points.

| Validation | Sans marge | Avec marge |
|---|---|---|
| SOC moyen à l'atterrissage | 9,6 % | 20,6 % |
| SOC minimal | −2,8 % | 4,8 % |
| Vols sous la réserve de 10 % | 50 % | 1,3 % |
| Vols sous 5 % | 15,7 % | 0,3 % |

![Marge RTH](figures/rth_marge.png)

## Limites et suites

- Paramètres de batterie typiques, non identifiés : prochaine étape, identification de OCV(SOC), R0,
  R1, C1 et de la capacité sur la batterie réelle (essais d'impulsions de courant).
- Température et vieillissement non modélisés.
- Prédiction du retour sans modèle de vent ni de puissance aérodynamique.
- Réduction de la marge par estimation en ligne de la capacité et de R0.

## Utilisation

```bash
pip install -r requirements.txt
python -m pytest -q
python etape2_ekf.py
python etape3_robustesse.py
python etape4_rth.py      # environ 45 s
```
