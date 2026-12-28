from page import RED, BLACK, BLUE
from scipy.interpolate import PchipInterpolator
import numpy as np
import json

def piece(dest):
    # The logistic map at r=4 has a period-four orbit given by angle doubling.
    target=np.sin(np.array([1,2,4,8])*np.pi/15)**2
    assert np.max(np.abs(4*target*(1-target)-np.roll(target,-1))) < 1e-14
    x=target[0]+.00175
    pre=[x]
    for branch in [1,-1,1,1,-1,-1,1]:
        pre.insert(0,(1+branch*np.sqrt(1-pre[0]))/2)
    f=[x]; h=[x]; pushes=[]
    for i in range(192):
        f.append(4*f[-1]*(1-f[-1]))
        new=4*h[-1]*(1-h[-1])
        u=target[(i+1)%4]+.62*(h[-1]-target[i%4])-new
        h.append(new+u); pushes.append(u)
    assert max(np.abs(pushes))<.006 and abs(h[-1]-target[0])<1e-9
    info=dict(target=target.tolist(),pre=pre,free=f,held=h,pushes=pushes,max_push=max(np.abs(pushes)),free_return_rms=np.mean((np.array(f[12:])-f[8:-4])**2)**.5,held_return_rms=np.mean((np.array(h[12:])-h[8:-4])**2)**.5)
    (dest/'verification.json').write_text(json.dumps(info,indent=2))
    t=np.linspace(0,24,2401); s=np.linspace(-7,0,701)
    def interp(arr,t):
        return PchipInterpolator(np.arange(len(arr)),arr)(t)
    a=interp(f,t)-.5; b=interp(h,t)-.5; pre_y=interp(pre,s+7)-.5
    k=np.clip(t/4,0,1); gate=k*k*(3-2*k)
    free=[]; hold=[]; kicks=[]
    if dest.name=='fork':
        def xy(time,y):
            return np.c_[8.25*time,49*y]
        free=[xy(s,pre_y)]
        # The value of each trace sets the local width of its amplitude band.
        # Only the outer edge is drawn at full scale.
        for j in np.linspace(.25,1,13):
            free.append(xy(t,a*(1-gate+j*gate)+.91*gate))
            hold.append(xy(t,b*(1-gate+j*gate)-.91*gate))
        for i,u in enumerate(pushes[:11]):
            x=8.25*(i+3.75); height=3500*u
            if abs(height)>1:
                kicks.append(np.array([[x,0],[x,height]]))
    elif dest.name=='clock':
        def polar(ang,r,cx):
            return np.c_[cx+r*np.cos(ang),r*np.sin(ang)]
        s=np.linspace(0,144,14401)
        ang=np.pi*s/12
        for arr,out,sign in [(f,free,-1),(h,hold,1)]:
            v=interp(arr,s)
            r=64-.212*s-27*(v-x)
            out.append(polar(ang if sign==-1 else np.pi-ang,r,64*sign))
        for i,u in enumerate(pushes[:10]):
            if abs(u)>0.0002: kicks.append(polar(np.pi-(i+.5)*np.pi/12,np.array([8,8+1250*u]),64))
    else:
        def xy(time,y):
            return np.c_[8.25*time,61*y]
        free=[xy(s,pre_y)]
        free.append(xy(t,a+.24*gate))
        hold.append(xy(t,b-.24*gate))
        for i,u in enumerate(pushes[:12]):
            x=8.25*(i+.5)
            if abs(u)>0.00015:kicks.append(np.array([[x,-54],[x,-54+3500*u]]))
    p=np.vstack(free+hold+kicks)
    return {'layers':[('Free',BLACK,free),('Held',BLUE,hold),('Correction',RED,kicks)],'bounds':(*p.min(0)-.5,*p.max(0)+.5)}
