from astropy.table import Table
import numpy as np
data=[]
for j,r in enumerate(Table.read('B_epoch.xml',format='votable')):
 for k in np.where(r['used_by_agis_al'].filled(False))[0]:
  data.append([j,r['obs_time_tcb'][k]/864e11,r['scan_pos_angle'][k],r['parallax_factor_al'],r['colour_factor_al'][k],r['centroid_pos_al'][k],r['centroid_pos_error_al'][k]])
g,d,a,f,c,y,s=np.array(data).T
t=(d-2739.875)/365.25
x,z=np.sin(np.deg2rad(a)),np.cos(np.deg2rad(a))
X=np.column_stack([x,z,t*x,t*z,f,c])
b=np.linalg.lstsq(X/s[:,None],y/s,rcond=None)[0]
print(b,len(y),np.median(s),np.ptp(d),np.std(y-X@b))
for j in np.unique(g):
 i=g==j;print(int(j),round(d[i].mean(),1), round(a[i].mean(),1),sum(i),round(y[i].mean(),2),round((y-X@b)[i].mean(),2),round(sum(s[i]**-2)**-.5,2))
from astropy.time import Time
from scipy.stats import chi2
print(Time([d.min()+2455197.5,d.max()+2455197.5],format='jd',scale='tcb').iso)
print('single transit median',np.median([sum(s[g==j]**-2)**-.5 for j in np.unique(g)]))
print('absolute bound',np.sqrt(sum(.248**2/s**2)))
np.savetxt('accepted.csv',np.array(data)[np.argsort(d)],delimiter=',',header='row_index,tcb_days_since_JD2455197.5,scan_deg,pf_al,colour_factor_al,al_mas,sigma_mas',comments='')
for noise in [0,2.74858]:
 C=np.diag(s**2+noise**2)
 if noise:C+=4*(g[:,None]==g)
 W=np.linalg.inv(np.linalg.cholesky(C))
 for acc in [False,True]:
  H=np.column_stack([X,x*t*t,z*t*t]) if acc else X
  R=W-W@H@np.linalg.pinv(W@H)@W
  print('noise,acc,null chi2',noise,acc,np.linalg.norm(R@y)**2)
  for P in [171.11,170.05]:
   a1=2*np.pi*d/P
   Z=np.stack([x*np.cos(a1),z*np.cos(a1),x*np.sin(a1),z*np.sin(a1)],1)
   Q=np.linalg.qr(R@Z)[0]
   D=np.linalg.norm(Q.T@R@y)**2
   u=np.arange(100)*np.pi/100
   V=np.outer(np.cos(u),np.cos(u))
   F=np.stack([V,np.outer(np.sin(u),np.cos(u)),np.outer(np.cos(u),np.sin(u)),np.outer(np.sin(u),np.sin(u))]).reshape(4,-1)
   sn=.248*np.linalg.norm(np.linalg.qr(R@Z)[1]@F,axis=0)
   print(P,'SNR med/max',np.median(sn),sn.max(),'dchi2',D,'nominal p',chi2.sf(D,4))
from scipy.stats import f as fdist
A=np.array([(g==j)/s**2/sum(s[g==j]**-2) for j in np.unique(g)])
for acc in [False,True]:
 H=A@(np.column_stack([X,x*t*t,z*t*t]) if acc else X)
 Y=A@y
 R=np.eye(len(Y))-H@np.linalg.pinv(H)
 for P in [171.11,170.05]:
  a1=2*np.pi*d/P
  Z=A@np.stack([x*np.cos(a1),z*np.cos(a1),x*np.sin(a1),z*np.sin(a1)],1)
  def fit(H,Y,Z):
   T=np.column_stack([H,Z])
   B=np.linalg.lstsq(T,Y,rcond=None)[0]
   r=Y-T@B
   rss0=sum((Y-H@np.linalg.lstsq(H,Y,rcond=None)[0])**2)
   df=len(Y)-len(B)
   return np.linalg.svd(B[-4:].reshape(2,2),compute_uv=False),fdist.sf((rss0/sum(r*r)-1)*df/4,4,df),np.sqrt(rss0/len(Y)),np.std(r)
  print(acc,P,fit(H,Y,Z))
  print('leave one out',np.percentile([fit(np.delete(H,i,0),np.delete(Y,i),np.delete(Z,i,0))[0][0] for i in range(16)],[0,50,100]))
# RV projected size and sensitivity versus assumed eccentricity
for e in [0,.3,.5]:
 alpha=318.48*171.11*86400*np.sqrt(1-e**2)/(2*np.pi*149597870700)*44.654
 M=2*np.pi*(d[:,None]/171.11+np.arange(128)/128)
 E=M.copy()
 for _ in range(10):E-=(E-e*np.sin(E)-M)/(1-e*np.cos(E))
 w=np.deg2rad(198)
 L=(np.cos(E)-e)*np.cos(w)-np.sqrt(1-e**2)*np.sin(E)*np.sin(w)
 for H in [X,np.column_stack([X,t*t*x,t*t*z])]:
  W=np.diag(1/s)
  R=W-W@H@np.linalg.pinv(W@H)@W
  U=R@(x[:,None]*L);V=R@(z[:,None]*L)
  sn=alpha*np.sqrt((U**2).sum(0)[:,None]*np.cos(u)**2+(V**2).sum(0)[:,None]*np.sin(u)**2+(U*V).sum(0)[:,None]*np.sin(2*u))
  print('e,alpha,params,median,max',e,alpha,H.shape[1],np.median(sn),sn.max())
