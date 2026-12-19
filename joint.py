import numpy as np
from scipy.optimize import least_squares
from scipy.special import logsumexp
from scipy.stats import multivariate_t
from astropy.time import Time
from astropy.table import Table
rng=np.random.default_rng(42)
rtime,rv,err=np.loadtxt('rv.dat').T
ref=2460400
def orbit(t,p):
 P,K,e,w,M,v,j=p
 l=M+(t-ref)*(2*np.pi/P)
 E=l.copy()
 for _ in range(9):E-=(E-e*np.sin(E)-l)/(1-e*np.cos(E))
 X=np.cos(E)-e;Y=np.sqrt(1-e**2)*np.sin(E)
 return X*np.cos(w)-Y*np.sin(w),X*np.sin(w)+Y*np.cos(w),1-e*np.cos(E)
def res(p):
 P,K,e,w,M,v,j=p
 X,Y,D=orbit(rtime,p)
 return (rv-v-K*(X/D+e*np.cos(w)))/np.hypot(err,j)
best=None
for m in np.arange(0,6,.5):
 b=least_squares(lambda q:res([*q,35]),[171,310,.3,3.5,m,0],bounds=([155,0,0,-10,-10,-500],[185,900,.85,12,15,500]))
 if best is None or b.cost<best.cost:best=b
print(best.x,2*best.cost)
# Importance sampling in the local one-companion RV mode
cov=np.linalg.inv(best.jac.T@best.jac)
proposal=multivariate_t(best.x,cov,df=5)
q=proposal.rvs(size=120000,random_state=rng)
q=q[(q[:,0]>155)&(q[:,0]<185)&(q[:,1]>0)&(q[:,1]<900)&(q[:,2]>0)&(q[:,2]<.85)]
j=rng.uniform(0,150,len(q))
p=np.column_stack([q,j])
logw=-.5*(res(p.T[:,:,None])**2+np.log(err**2+j[:,None]**2)).sum(1)-proposal.logpdf(q)
w=np.exp(logw-logsumexp(logw))
print('ESS',1/(w@w))
n=400000
p=p[rng.choice(len(p),n,p=w)]
print('rv posterior',np.percentile(p,[16,50,84],axis=0))
# 16 transit means
al=[]
for r in Table.read('B_epoch.xml',format='votable'):
 i=np.where(r['used_by_agis_al'].filled(False))[0]
 if not len(i):continue
 def mean(k):return np.average(r[k][i],weights=r['centroid_pos_error_al'][i].astype(float)**-2)
 al.append([mean('obs_time_tcb')/864e11,mean('scan_pos_angle'),r['parallax_factor_al'],mean('colour_factor_al'),mean('centroid_pos_al'),r['obs_time_bary_corr']/864e11])
d,a,f,c,y,bc=np.array(al).T
t=(d-2739.875)/365.25
jd=Time(d+2455197.5+bc,format='jd',scale='tcb').tdb.jd
x,z=np.sin(np.deg2rad(a)),np.cos(np.deg2rad(a))
H=np.column_stack([x,z,t*x,t*z,f,c])
# Uniform folded angle proposal; both signs and uniform node
inc=rng.uniform(.0001,np.pi/2,n)
si=np.sin(inc)
ci=np.cos(inc)*rng.choice([-1,1],n)
node=rng.uniform(0,2*np.pi,n)
P,K,e=p.T[:3]
alpha=K*P*86400*np.sqrt(1-e**2)/(2*np.pi*149597870700)*44.654/si
mf=P*86400*K**3*(1-e**2)**1.5/(2*np.pi*1.26686534e17)
def mass(M):
 m=(mf*M**2)**(1/3)/si
 for _ in range(22):m=(mf*(M+m)**2)**(1/3)/si
 return m
m=mass(37)
m30=mass(30)
o=np.empty((n,len(y)))
for k in range(0,n,10000):
 i=slice(k,k+10000)
 U,V,_=orbit(jd,p[i].T[:,:,None])
 angle=np.deg2rad(a)-node[i,None]
 o[i]=alpha[i,None]*(U*np.cos(angle)+V*ci[i,None]*np.sin(angle))
def like(H,keep,sigma=None):
 B=H[keep]
 R=np.eye(len(B))-B@np.linalg.pinv(B)
 ss=np.sum(((y[keep]-o[:,keep])@R)**2,axis=1)
 base=np.sum((y[keep]@R)**2)
 if sigma:return np.exp((base-ss)/(2*sigma**2))
 return (ss/base)**(-.5*(len(B)-B.shape[1]))
def quant(v,w,probs):
 i=np.argsort(v);s=np.cumsum(w[i]);return np.interp(probs,s/s[-1],v[i])
def report(label,L):
 w=L*si
 print(label,'i05,m50,m95,m99,M30_95,flat_i05,flat_m95,Pr>13',np.round([*quant(np.degrees(inc),w,[.05]),*quant(m,w,[.5,.95,.99]),*quant(m30,w,[.95]),*quant(np.degrees(inc),L,[.05]),*quant(m,L,[.95]),w[m>13].sum()/w.sum()],5))
allrows=np.ones(len(y),bool)
L=like(H,allrows)
L2=like(np.column_stack([H,x*t*t,z*t*t]),allrows)
for name,l in [('RV',np.ones(n)),('joint',L),('curve',L2),('fixed',like(H,allrows,2.59)),('drop2015',like(H,d>2000))]:report(name,l)
for lo,hi in zip([.5,1,2,3,5,10,15,20,30,60],[1,2,3,5,10,15,20,30,60,90]):
 i=(np.degrees(inc)>lo)&(np.degrees(inc)<hi)
 print(lo,hi,L[i].mean(),L2[i].mean())
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(9,3.8))
for ax,val,grid,title in [(axs[0],np.degrees(inc),np.linspace(0,32,161),'Folded inclination (deg)'),(axs[1],m,np.geomspace(.6,25,180),'Companion mass (Jupiter masses)')]:
 for label,weight,color in [('RV + isotropic',si,'#536475'),('Joint + isotropic',si*L,'#007668'),('Joint + uniform angle',L,'#ba501f')]:
  idx=np.argsort(val);cdf=np.cumsum(weight[idx])/weight.sum()
  yy=np.interp(grid,val[idx],cdf)
  ax.plot(grid,100*(yy if ax==axs[0] else 1-yy),label=label,color=color,lw=2)
 ax.axhline(5,color='k',ls=':',lw=1);ax.set_xlabel(title);ax.set_ylim(0,25);ax.grid(alpha=.18)
axs[1].set_xscale('log');axs[1].set_xticks([1,2,4,8,16],[1,2,4,8,16])
axs[0].set_ylabel('Probability below (%)');axs[1].set_ylabel('Probability above (%)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
fig.tight_layout(rect=[0,.1,1,1]);fig.savefig('limits.pdf')
