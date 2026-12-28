"""Undertow. Nested dye fronts after a sequence of alternating vortex pulses."""
import numpy as np
from page import RED, BLACK, BLUE

def piece():
    t = np.linspace(0, 2*np.pi, 3201)
    groups = [[], [], []]
    for i, r in enumerate(np.linspace(0.06,1,86)):
        z = r*(114*np.cos(t)+50j*np.sin(t))*np.exp(.17j)
        for c, radius, angle in [(-40+4j,33,3.8),(39-3j,32,-4.6),(-40+4j,33,1.9)]:
            z = c + (z-c)*np.exp(1j*angle/(1+abs((z-c)/radius)**2))
        groups[1 if 20<=i<=30 or 65<=i<=68 else 2 if 46<=i<=57 else 0].append(np.c_[z.real,z.imag])
    return {'layers':list(zip(['Dye fronts','Inner and outer tracers','Middle tracers'],[BLACK, RED, BLUE],groups))}
