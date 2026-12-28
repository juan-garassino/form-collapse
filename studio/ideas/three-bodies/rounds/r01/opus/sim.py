"""Planar three-body problem, equal masses, G = 1. DOP853, tolerance 1e-11."""
import numpy as np
from scipy.integrate import solve_ivp
P1 = np.array([0.97000436, -0.24308753]); V3 = np.array([-0.93240737, -0.86473146]); T8 = 6.32591398
EIGHT = np.r_[P1, -P1, 0, 0, -V3 / 2, -V3 / 2, V3]

def rate(t, u):
    r = u[:6].reshape(3, 2); d = r[None] - r[:, None]; q = (d ** 2).sum(-1) + np.eye(3)
    return np.r_[u[6:], (d * (q ** -1.5 - np.eye(3))[..., None]).sum(1).ravel()]

def energy(u):
    r = u[:6].reshape(3, 2); v = u[6:]
    return v @ v / 2 - sum(1 / np.hypot(*(r[i] - r[j])) for i, j in ((0, 1), (0, 2), (1, 2)))

def run(u0, T, n=800, tol=1e-11):
    s = solve_ivp(rate, (0, T), u0, method="DOP853", rtol=tol, atol=tol, t_eval=np.linspace(0, T, n))
    return s.y.T

def centred(u):
    u = np.array(u, float); u[:6] -= np.tile(u[:6].reshape(3, 2).mean(0), 3); u[6:] -= np.tile(u[6:].reshape(3, 2).mean(0), 3); return u
