"""One trip round the ring of mirrors: the Ikeda map z -> 1 + U z exp(i(0.4 - 6/(1+|z|^2))), z the light's complex amplitude."""
import numpy as np
U = 0.9

def trip(z, u=U):
    return 1 + u * z * np.exp(1j * (0.4 - 6 / (1 + np.abs(z) ** 2)))

def back(z, u=U):
    w = (z - 1) / u
    return w * np.exp(-1j * (0.4 - 6 / (1 + np.abs(w) ** 2)))

def jac(z, u=U):
    t = 0.4 - 6 / (1 + abs(z) ** 2); e = u * np.exp(1j * t); s = 12 / (1 + abs(z) ** 2) ** 2      # dt = s (x dx + y dy)
    a = e * (1 + 1j * z * s * z.real); b = e * (1j + 1j * z * s * z.imag)
    return np.array([[a.real, b.real], [a.imag, b.imag]])

def still(z=0.53 + 0.25j, u=U):
    for _ in range(50):
        r = trip(z, u) - z; d = np.linalg.solve(jac(z, u) - np.eye(2), [-r.real, -r.imag]); z += d[0] + 1j * d[1]
    return z

def loose(z, u=U):
    """Unstable and stable eigenvalue and direction (angle) at a still point."""
    w, v = np.linalg.eig(jac(z, u)); k = np.argsort(-abs(w)); return w[k], np.angle(v[0, k] + 1j * v[1, k])
