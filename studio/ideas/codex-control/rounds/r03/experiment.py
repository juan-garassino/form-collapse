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
        for ar,out,qs in [(f,free,np.linspace(.001,.999,23)),(h,held,[.5])]:
            u=np.cumsum(ar[:,:,0],axis=0)
            for q in qs:
                s=np.linspace(0,39,1600)
                v=PchipInterpolator(np.arange(56),gaussian_filter1d(np.quantile(u,q,axis=1),1.2))(s)
                y=8.5*v+21*np.sin(s*.15-.4)
                out.append(np.c_[6.45*s,y])
        from field import merge
        free=merge(free,2.3,ease=21,minlen=53)
    elif dest.name=='pendant':
        for ar,out in [(f,free),(h,held)]:
            v=np.linalg.norm(ar,axis=2)
            for i in range(10):
                s=np.linspace(0,23,1200)
                z=np.quantile(v,.005+i*.11,axis=1)
                r=64+6*PchipInterpolator(np.arange(56),gaussian_filter1d(np.log(np.maximum(z,1e-16)/.003),1.2))(s)
                ang=.19+s*.23
                out.append(np.c_[1.36*r*np.cos(ang),r*np.sin(ang)])
        from field import merge
        free=merge(free,3.5,ease=21,minlen=45); held=merge(held,3.5,ease=21,minlen=45)
    else:
        from field import level_lines,grid
        X,Y=grid((-2.5,-1.15,1.28,.86),970)
        from scipy.ndimage import gaussian_filter
        for ar,out,n,bw in [(f,free,21,17),(h,held,14,11)]:
            q=ar[15:].reshape(-1,2)
            hist=np.histogram2d(q[:,1],q[:,0],bins=X.shape,range=[[-1.15,.86],[-2.5,1.28]])[0]
            rho=gaussian_filter(hist,bw,truncate=6)
            if out is free:
                rho*=1-np.exp(-(np.hypot(X,Y)/.22)**2)
                levels=np.exp(-.5*np.linspace(.35,4.1,n)**2)
            else:
                levels=np.exp(-.5*np.linspace(.25,3.8,n)**2)
            for path in level_lines(rho,X,Y,rho.max()*levels,.06):
                x,y=path.T
                if out is free:
                    r=np.hypot(x,y)
                    rr=(r**2+.19**2)**.5
                    x,y=x*rr/r,y*rr/r
                out.append(np.c_[x-.36*y,.32*x+1.38*y])
    p=np.vstack(free+held)
    return {**layer(free,held),'bounds':(*p.min(0)-.001,*p.max(0)+.001)}
