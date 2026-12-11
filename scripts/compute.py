import numpy as np, json, warnings
warnings.filterwarnings("ignore")
import itur.models.itu676 as m676, itur.models.itu838 as m838
from scipy.optimize import brentq
c=299792458.0; k=1.380649e-23
def gam(f,P,T,rho):  # dB/km, ITU-R P.676 Annex 1 line-by-line (exact)
    return float(m676.gamma0_exact(f,P,rho,T).value)+float(m676.gammaw_exact(f,P,rho,T).value)
def fspl(f_GHz,d): return 20*np.log10(4*np.pi*d*f_GHz*1e9/c)
def eirp_from_E(EdBuV,d=3): return EdBuV+20*np.log10(d)-104.77   # dBm
def eirp_from_S(pW_cm2,d=3):
    S=pW_cm2*1e-12*1e4; return 10*np.log10(S*4*np.pi*d**2*1e3)  # dBm
L={'15.209 avg (500 uV/m @3 m)':eirp_from_E(54.0),
   '15.209 peak (+20 dB)':eirp_from_E(74.0),
   '90 pW/cm2 @3 m (15.255/15.258 spurious)':eirp_from_S(90),
   '600 pW/cm2 @3 m (95.3379, 40-200 GHz)':eirp_from_S(600),
   '1000 pW/cm2 @3 m (95.3379, >200 GHz)':eirp_from_S(1000),
   'ETSI EN 305 550 spurious (-30 dBm)':-30.0}
out={'limits_dBm_per_MHz':{a:round(b,2) for a,b in L.items()}}
# --- specific attenuation table
atm={'sea level std (1013 hPa,15C,7.5 g/m3)':(1013.25,288.15,7.5),
     'sea level humid (1013 hPa,30C,20 g/m3)':(1013.25,303.15,20.0),
     'mid-alt site ~1.9 km (810 hPa,10C,3 g/m3)':(810.0,283.15,3.0),
     'high dry site ~4-5 km (560 hPa,-5C,1 g/m3)':(560.0,268.15,1.0),
     'very dry ~5 km (550 hPa,-10C,0.3 g/m3)':(550.0,263.15,0.3)}
fr=[60,100,115,119,140,150,170,183,200,230,245,275,300,325,345,380,450]
out['gamma']={a:{f:round(gam(f,*v),4) for f in fr} for a,v in atm.items()}
out['rain25']={f:round(float(m838.rain_specific_attenuation(25,f,0,0).value),2) for f in [100,140,200,300]}
# --- terrestrial victim link budgets
NF={100:10,140:10,200:12,300:15}
rows=[]
for lim in ['15.209 avg (500 uV/m @3 m)','90 pW/cm2 @3 m (15.255/15.258 spurious)']:
  for f in [100,140,200,300]:
    g=gam(f,1013.25,288.15,7.5)
    for d in [3,10,100]:
      for Gr in [0,20,40]:
        Pr=L[lim]-fspl(f,d)-g*d/1000+Gr
        N=-174+60+NF[f]
        rows.append(dict(limit=lim,f=f,d=d,Gr=Gr,FSPL=round(fspl(f,d),1),gas=round(g*d/1000,3),Pr=round(Pr,1),N=N,IN=round(Pr-N,1)))
out['linkbudget']=rows
# distance where I/N=-6 dB
dist=[]
for lim in ['15.209 avg (500 uV/m @3 m)','90 pW/cm2 @3 m (15.255/15.258 spurious)']:
  for f in [100,140,200,300]:
    g=gam(f,1013.25,288.15,7.5)
    for Gr in [0,20,40,50]:
      N=-174+60+NF[f]
      fn=lambda d: L[lim]-fspl(f,d)-g*d/1000+Gr-(N-6)
      d=brentq(fn,1e-3,1e7) if fn(1e-3)>0 else 0.0
      dist.append(dict(limit=lim,f=f,Gr=Gr,d_m=round(d,2)))
out['IN_distance']=dist
# --- RA.769 thresholds (method of RA.769-2 eqs 1-5), spectral line 1 MHz and continuum
def ra_thr(f,TA,TR,df,t=2000):
    dT=(TA+TR)/np.sqrt(df*t); dP=10*np.log10(k*dT); dPH=dP-10+10*np.log10(df)
    SHdf=dPH+20*np.log10(f*1e9)-158.5; return dPH,SHdf,SHdf-10*np.log10(df)
ra={}
for f,TA,TR,note in [(115,14,30,'TA/TR from RA.769 150 GHz row'),(150,14,30,'RA.769 Table 2 check (-144)'),(230,20,43,'TA/TR from RA.769 220 GHz row'),(265,25,50,'RA.769 Table 2 check (-137)'),(345,30,60,'TA/TR extrapolated (author assumption)')]:
    a=ra_thr(f,TA,TR,1e6); b=ra_thr(f,TA,TR,8e9)
    ra[f]=dict(note=note,line_pfd_1MHz=round(a[1],1),line_spfd=round(a[2],1),cont_pfd_8GHz=round(b[1],1),cont_spfd=round(b[2],1),cont_pfd_per_MHz=round(b[2]+60,1))
out['RA769']=ra
# separation distances: single emitter, 0 dBi telescope sidelobe, horizontal path in given atmosphere
def sepdist(eirp_dBm_MHz,thr_pfd_dBW_m2_MHz,g_dBkm):
    e=eirp_dBm_MHz-30
    fn=lambda d: e-10*np.log10(4*np.pi*d**2)-g_dBkm*d/1000-thr_pfd_dBW_m2_MHz
    return brentq(fn,1e-2,5e7) if fn(1e-2)>0 else 0.0
sep=[]
for f in [115,230,345]:
  for an,v in atm.items():
    g=gam(f,*v)
    for lim in ['15.209 avg (500 uV/m @3 m)','90 pW/cm2 @3 m (15.255/15.258 spurious)','1000 pW/cm2 @3 m (95.3379, >200 GHz)']:
      for crit,thr in [('line, 2000 s',ra[f]['line_pfd_1MHz']),('line, 10 h (-6 dB)',ra[f]['line_pfd_1MHz']-6),('continuum (per MHz)',ra[f]['cont_pfd_per_MHz'])]:
        d=sepdist(L[lim],thr,g)
        sep.append(dict(f=f,atm=an,gamma=round(g,3),limit=lim,criterion=crit,d_km=round(d/1000,2)))
out['RAsep']=sep
# free-space only reference
out['RAsep_freespace']={f:{lim:round(sepdist(L[lim],ra[f]['line_pfd_1MHz'],0)/1000,2) for lim in ['15.209 avg (500 uV/m @3 m)','90 pW/cm2 @3 m (15.255/15.258 spurious)']} for f in [115,230,345]}
# radio horizon 4.12 sqrt(h)
out['horizon_km']={h:round(4.12*np.sqrt(h),0) for h in [1900,4200,5000]}
# number of co-located emitters at 15.209 level tolerable at distance D (aggregate = N x single, same bearing)
agg=[]
for f in [115,230,345]:
  for an in ['sea level std (1013 hPa,15C,7.5 g/m3)','high dry site ~4-5 km (560 hPa,-5C,1 g/m3)','very dry ~5 km (550 hPa,-10C,0.3 g/m3)']:
    g=gam(f,*atm[an])
    for D in [10e3,30e3,50e3]:
      pf=L['15.209 avg (500 uV/m @3 m)']-30-10*np.log10(4*np.pi*D**2)-g*D/1000
      agg.append(dict(f=f,atm=an,D_km=D/1000,margin_dB=round(ra[f]['line_pfd_1MHz']-pf,1),Nmax=float('%.3g'%10**((ra[f]['line_pfd_1MHz']-pf)/10))))
out['RAagg']=agg
# --- EESS aggregate: I = rho*EIRP*L_atm*lambda^2/4pi*eta  (eta=1), RS.2017 nadir thresholds
eess=[(118.75,-166,200,'115.25-122.25 (N)'),(150,-159,500,'148.5-151.5 (N)'),(157,-163,200,'155.5-158.5 (N)'),(165.5,-163,200,'164-167 (N)'),(176,-163,200,'174.8-191.8 (N), wing'),(183.31,-163,200,'174.8-191.8 (N), line centre'),(190,-163,200,'174.8-191.8 (N), wing'),(229,-160,200,'226-231.5 (N)')]
er=[]
for f,thr,bw,band in eess:
  for rho in [7.5,2.0]:
    A=float(m676.gaseous_attenuation_slant_path(f,90,rho,1013.25,288.15,mode='exact').value)
    for lim in ['15.209 avg (500 uV/m @3 m)','90 pW/cm2 @3 m (15.255/15.258 spurious)']:
      eirp=L[lim]-30+10*np.log10(bw)   # dBW in ref BW, flat fill assumed
      lam=c/(f*1e9); ae=10*np.log10(lam**2/(4*np.pi))
      rho_max=thr-(eirp+ae-A)   # dB(devices/m2)
      er.append(dict(f=f,band=band,rho_surf=rho,zenith_att_dB=round(A,1),limit=lim,ref_bw=bw,thr=thr,dev_per_km2=float('%.3g'%(10**((rho_max+60)/10)))))
out['EESS']=er
# --- measurement feasibility: VDI SAX DANL (dBm/Hz) & 24 dBi horn; max distance to see limit-6 dB
danl={100:-150,140:-150,200:-150,300:-149,450:-148,600:-145,750:-145}
mf=[]
for f,dn in danl.items():
  N=dn+60
  for lim in ['15.209 avg (500 uV/m @3 m)','90 pW/cm2 @3 m (15.255/15.258 spurious)']:
    G=24.0; lam=c/(f*1e9)
    # aperture for 24 dBi, 51% ap. eff: G=e(pi D/lam)^2
    D=lam/np.pi*np.sqrt(10**(G/10)/0.51); ff=2*D**2/lam
    # need Pr(d)=E(3m)->extrap: Pr = EIRP - FSPL(d) + G >= N+6
    fn=lambda d: L[lim]-fspl(f,d)+G-(N+6)
    dmax=brentq(fn,1e-4,1e6) if fn(1e-4)>0 else 0
    mf.append(dict(f=f,limit=lim,DANL=dn,N_1MHz=N,horn_D_mm=round(D*1e3,1),farfield_m=round(ff,3),dmax_m=round(dmax,3),Pr_at3m=round(L[lim]-fspl(f,3)+G,1)))
out['measure']=mf
json.dump(out,open('results.json','w'),indent=1)
print(json.dumps({k:out[k] for k in ['limits_dBm_per_MHz','RA769','RAsep_freespace','horizon_km','rain25']},indent=1))
for r in sep: 
  if r['criterion']=='line, 2000 s': print(r)
for r in er: print(r)
for r in mf: print(r)
for r in dist: print(r)
