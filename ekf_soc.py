"""Estimation de l'état de charge (SOC) : comptage de coulombs et filtre de Kalman étendu.

État x = [SOC, V1], entrée u = courant mesuré, mesure y = tension aux bornes.
    SOC_{k+1} = SOC_k - dt/(3600 Q) * I_k
    V1_{k+1}  = a V1_k + R1 (1 - a) I_k,            a = exp(-dt / (R1 C1))
    y_k       = OCV(SOC_k) - V1_k - R0 I_k + v_k
"""
import numpy as np
from batterie import ParamsBatterie, ocv, docv_dsoc


class ComptageCoulombs:
    """Intègre le courant mesuré. Simple, mais ne corrige jamais une erreur initiale
    et dérive avec un biais de courant."""

    def __init__(self, p: ParamsBatterie, dt: float, soc0: float):
        self.k = dt / (3600.0 * p.Q_Ah)
        self.soc = soc0

    def pas(self, i_mes: float, v_mes: float = None) -> float:
        est = self.soc
        self.soc -= self.k * i_mes
        return est


class EKFSOC:
    """Filtre de Kalman étendu sur le modèle de Thévenin.

    sigma_i : écart-type du bruit du capteur de courant (A), propagé dans le bruit d'état
    sigma_v : écart-type du bruit du capteur de tension (V)
    q_modele: variances supplémentaires d'erreur de modèle sur [SOC, V1]
    """

    def __init__(self, p: ParamsBatterie, dt: float, soc0: float, sigma_soc0: float = 0.15,
                 sigma_i: float = 0.20, sigma_v: float = 0.010,
                 q_modele=(1e-10, 1e-6)):
        self.p = p
        a = np.exp(-dt / p.tau)
        self.F = np.array([[1.0, 0.0], [0.0, a]])
        self.B = np.array([-dt / (3600.0 * p.Q_Ah), p.R1 * (1.0 - a)])
        self.Q = np.outer(self.B, self.B) * sigma_i**2 + np.diag(q_modele)
        self.R = sigma_v**2
        self.x = np.array([soc0, 0.0])
        self.P = np.diag([sigma_soc0**2, 0.01**2])
        self.nis = None  # innovation normalisée du dernier pas

    def pas(self, i_mes: float, v_mes: float) -> float:
        """Un pas mise à jour + prédiction. Retourne le SOC estimé à l'instant k."""
        p = self.p
        # --- mise à jour avec la tension mesurée à l'instant k
        H = np.array([docv_dsoc(self.x[0], p), -1.0])
        y_pred = ocv(self.x[0], p) - self.x[1] - p.R0 * i_mes
        innov = v_mes - y_pred
        S = H @ self.P @ H + self.R
        K = self.P @ H / S
        self.x = self.x + K * innov
        self.P = (np.eye(2) - np.outer(K, H)) @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        self.nis = innov**2 / S
        est = self.x[0]
        # --- prédiction vers l'instant k+1
        self.x = self.F @ self.x + self.B * i_mes
        self.P = self.F @ self.P @ self.F.T + self.Q
        return est

    @property
    def sigma_soc(self) -> float:
        return float(np.sqrt(self.P[0, 0]))


def executer(estimateur, i_mes, v_mes):
    """Fait tourner un estimateur sur toute la séquence ; retourne SOC estimé (et sigma, NIS si EKF)."""
    n = len(i_mes)
    soc = np.empty(n); sig = np.full(n, np.nan); nis = np.full(n, np.nan)
    for k in range(n):
        soc[k] = estimateur.pas(i_mes[k], v_mes[k])
        if isinstance(estimateur, EKFSOC):
            sig[k] = estimateur.sigma_soc; nis[k] = estimateur.nis
    return soc, sig, nis


class EKFSOCBiais(EKFSOC):
    """EKF augmenté : estime aussi le biais du capteur de courant.

    État x = [SOC, V1, b], courant réel = I_mes - b, biais modélisé comme une marche aléatoire lente.
    """

    def __init__(self, p: ParamsBatterie, dt: float, soc0: float, sigma_soc0: float = 0.15,
                 sigma_i: float = 0.20, sigma_v: float = 0.010, sigma_b0: float = 1.0,
                 q_biais: float = 1e-7, q_modele=(1e-10, 1e-6)):
        super().__init__(p, dt, soc0, sigma_soc0, sigma_i, sigma_v, q_modele)
        b2 = self.B
        self.F = np.array([[1.0, 0.0, -b2[0]],
                           [0.0, self.F[1, 1], -b2[1]],
                           [0.0, 0.0, 1.0]])
        self.B = np.array([b2[0], b2[1], 0.0])
        Q2 = self.Q
        self.Q = np.zeros((3, 3)); self.Q[:2, :2] = Q2; self.Q[2, 2] = q_biais
        self.x = np.array([soc0, 0.0, 0.0])
        self.P = np.diag([sigma_soc0**2, 0.01**2, sigma_b0**2])

    def pas(self, i_mes: float, v_mes: float) -> float:
        p = self.p
        i_corr = i_mes - self.x[2]
        H = np.array([docv_dsoc(self.x[0], p), -1.0, p.R0])   # dy/db = +R0 car I = I_mes - b
        y_pred = ocv(self.x[0], p) - self.x[1] - p.R0 * i_corr
        innov = v_mes - y_pred
        S = H @ self.P @ H + self.R
        K = self.P @ H / S
        self.x = self.x + K * innov
        self.P = (np.eye(3) - np.outer(K, H)) @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        self.nis = innov**2 / S
        est = self.x[0]
        self.x = self.F @ self.x + self.B * i_mes
        self.P = self.F @ self.P @ self.F.T + self.Q
        return est

    @property
    def biais(self) -> float:
        return float(self.x[2])
