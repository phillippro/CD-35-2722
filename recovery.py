import epoch_fit as m
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import f
rng=np.random.default_rng(2722)
N=20000
A=m.A
Y=A@m.y
H=A@m.X
Z=m.Z # reconstruct below at adopted period
phi=2*np.pi*m.d/171.11
Z=A@np.column_stack([m.x*np.cos(phi),m.z*np.cos(phi),m.x*np.sin(phi),m.z*np.sin(phi)])
n=len(Y)
def residual(B):return np.eye(n)-B@np.linalg.pinv(B)
R=residual(H)
sigma=np.linalg.norm(R@Y)/np.sqrt(n-6)
print('noise scale',sigma)
a,b=rng.uniform(0,2*np.pi,(2,N))
ca,sa,cb,sb=np.cos(a),np.sin(a),np.cos(b),np.sin(b)
eps=rng.normal(size=(n,N))*sigma
grid=np.array([0,.224,.5,1,2,4,6,8,12,16,24,32,48,64])
out=[]
fig,ax=plt.subplots(figsize=(7.5,3.1))
for acc in [0,1]:
 B=np.column_stack([H,A@(m.t**2*m.x),A@(m.t**2*m.z)]) if acc else H
 T=np.column_stack([B,Z])
 D=residual(B);E=residual(T)
 df=n-T.shape[1]
 def score(v):
  return ((D@v)**2).sum(0)/((E@v)**2).sum(0)*df/4-df/4
 cut=f.ppf(.99,4,df)
 for ci,label,color in [(0,'Edge-on','#08796c'),(rng.choice([-1,1],N),'Face-on','#ad512a')]:
  L=Z@np.array([ca*cb-ci*sa*sb,sa*cb+ci*ca*sb,-ca*sb-ci*sa*cb,-sa*sb+ci*ca*cb])
  vals=[np.mean(score(eps+amp*L)>cut) for amp in grid]
  print(acc,label,np.round(vals,4))
  out.extend([[acc,label,g,v,cut] for g,v in zip(grid,vals)])
  ax.plot(grid[1:],np.array(vals[1:])*100,'--' if acc else '-',color=color,label=label+(' + curvature' if acc else ''))
ax.set(xscale='log',xlabel='Reflex semimajor axis (mas)',ylabel='Recovery (%)',ylim=(-2,103))
ax.set_xticks(grid[[1,3,5,7,9,11,13]],['0.224','1','4','8','16','32','64'])
ax.grid(alpha=.22);ax.legend(fontsize=8,frameon=False);fig.tight_layout();fig.savefig('power.png',dpi=200)
np.savetxt('power.csv',out,fmt='%s',delimiter=',',header='curvature,orientation,mas,recovery,F_threshold',comments='')
