"""Undertow. Nested dye fronts after a sequence of alternating vortex pulses."""
import numpy as np
from page import RED, BLACK, BLUE

def piece():
    t = np.linspace(0, 2*np.pi, 3201)
    groups = [[], [], []]
    for i, r in enumerate(np.linspace(0.06,1,29)):
        z = r*(114*np.cos(t)+50j*np.sin(t))*np.exp(.17j)
        for c, radius, angle in [(-40+4j,33,3.8),(39-3j,32,-4.6),(-40+4j,33,1.9)]:
            z = c + (z-c)*np.exp(.72j*angle/(1+abs((z-c)/radius)**2))
        groups[1 if 6<=i<=9 or 22<=i<=23 else 2 if 15<=i<=18 else 0].append(np.c_[z.real,z.imag])
    p=np.vstack(sum(groups,[])); return {'bounds':(*p.min(0)-.5,*p.max(0)+.5),'layers':list(zip(['Dye fronts','Inner and outer tracers','Middle tracers'],[BLACK, RED, BLUE],groups))}
