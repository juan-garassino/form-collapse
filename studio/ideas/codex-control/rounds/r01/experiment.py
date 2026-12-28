import numpy as np
from page import RED, BLACK, BLUE
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
import json

def experiment(dest):
    a=1.4; b=.3; x0=(-(1-b)+np.sqrt((1-b)**2+4*a))/(2*a)
    t=np.linspace(0,2*np.pi,8192,endpoint=False)
    xx=x0+.003*np.cos(t); yy=b*x0+.001*np.sin(t)
    paths=[]
    for controlled in (False,True):
        x,y=xx.copy(),yy.copy()
        q=[]; pushes=[]
        for i in range(56):
            q.append(np.stack([x-x0,y-b*x0],axis=1))
            push=(2*a*x0*(x-x0)) if controlled else np.zeros_like(x)
            pushes.append(np.max(abs(push)))
            x,y=1-a*x*x+y+push,b*x
        paths.append(np.asarray(q))
    f,h=paths
    assert np.isfinite(f).all() and max(pushes)<.006 and abs(h[-1]).max()<1e-14
    data={'target':[x0,b*x0],'max_push':max(pushes),'free_final_rms':np.sqrt(np.mean(np.sum(f[-1]**2,axis=1))),'held_final_rms':np.sqrt(np.mean(np.sum(h[-1]**2,axis=1))),'free_eigenvalues':np.linalg.eigvals([[-2*a*x0,1],[b,0]]).real.tolist(),'held_eigenvalues':np.linalg.eigvals([[0,1],[b,0]]).real.tolist()}
    (dest/'verification.json').write_text(json.dumps(data,indent=2))
    return f,h

def layer(f,h):
    return {'layers':[('Free',BLACK,f),('Held',RED,h)]}

def piece(dest):
    f,h=experiment(dest)
    free=[]; held=[]
    if dest.name=='estuary':
        # Ordered ensemble of cumulative x displacements.
        for ar,out,qs in [(f,free,np.linspace(.008,.992,53)),(h,held,[.5])]:
            u=np.cumsum(ar[:,:,0],axis=0)
            for q in qs:
                s=np.linspace(0,46,1600)
                v=PchipInterpolator(np.arange(56),gaussian_filter1d(np.quantile(u,q,axis=1),1.25))(s)
                y=7*v+16*np.sin(s*.13-.4)
                out.append(np.c_[5.45*s,y])
        from field import merge
        free=merge(free,.85)
    elif dest.name=='pendant':
        # RMS shell over time (logarithmic radial scale).
        for ar,out in [(f,free),(h,held)]:
            for i in range(25):
                s=np.linspace(0,27,1200)
                v=np.quantile(np.linalg.norm(ar,axis=2),.04+i*.038,axis=1)
                r=70+6.6*PchipInterpolator(np.arange(56),gaussian_filter1d(np.log(v/.003),.72))(s)
                ang=.19+s*.183
                out.append(np.c_[1.36*r*np.cos(ang),r*np.sin(ang)])
        from field import merge
        free=merge(free,1.3); held=merge(held,1.3)
    else:
        from field import level_lines,grid
        X,Y=grid((-2.08,-.67,.88,.67),900)
        from scipy.ndimage import gaussian_filter
        for ar,out,n,bw in [(f,free,26,15),(h,held,13,12)]:
            q=ar[15:].reshape(-1,2)
            hist=np.histogram2d(q[:,1],q[:,0],bins=X.shape,range=[[-.67,.67],[-2.08,.88]])[0]
            rho=gaussian_filter(hist,bw)
            out.extend(level_lines(rho,X,Y,rho.max()*np.geomspace(.0001,.96,n),.06))
    p=np.vstack(free+held)
    return {**layer(free,held),'bounds':(*p.min(0)-.001,*p.max(0)+.001)}
