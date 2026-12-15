import numpy as np, json, glob, os
T7 = {  # paper Table 7 (live main text): A, E100, E110, E111, Eexp
 'ZFS_Ni':(2.85,117.5,214.0,299.7,199.5),'Zhou_Ag':(2.97,36.6,60.4,96.4,82.7),'Zhou_Al':(1.33,45.1,52.1,56.1,70.6),
 'Zhou_Au':(3.41,28.8,53.2,84.1,78.5),'Zhou_Cu':(3.15,57.8,121.6,192.6,129.8),'Zhou_Ni':(2.45,146.1,236.0,314.6,199.5),
 'Zhou_Pb':(2.72,11.8,20.1,26.7,16.1),'Zhou_Pd':(2.72,72.9,131.9,186.1,121),'Zhou_Pt':(1.86,110.0,167.2,198.8,170),
 'ZFS_Cr':(0.68,344.2,259.7,239.5,279),'ZFS_Fe':(2.33,145.1,225.1,284.0,211.4),'Zhou_Fe':(2.32,160.1,240.8,285.7,211.4),
 'Zhou_Mo':(0.90,350.0,339.2,318.1,324.8),'Zhou_Ta':(1.57,103.2,164.0,188.8,185.7),'Zhou_W':(1.05,377.1,393.1,387.5,411)}
HCP = {'Zhou_Mg':48.8,'Zhou_Ti':124.7,'Zhou_Co':300.9,'Zhou_Zr':107.2}
VROW = {'ZFS_Cr':'ZFS_Cr__new','ZFS_Fe':'ZFS_Fe__ship','ZFS_Ni':'ZFS_Ni__ship','Zhou_Ag':'Zhou_Ag__ship','Zhou_Al':'Zhou_Al__ship',
 'Zhou_Au':'Zhou_Au__ship','Zhou_Co':'Zhou_Co__new','Zhou_Cu':'Zhou_Cu__ctrl','Zhou_Fe':'Zhou_Fe__ctrl','Zhou_Mg':'Zhou_Mg__U',
 'Zhou_Mo':'Zhou_Mo__new','Zhou_Ni':'Zhou_Ni__ship','Zhou_Pb':'Zhou_Pb__new','Zhou_Pd':'Zhou_Pd__ship','Zhou_Pt':'Zhou_Pt__new',
 'Zhou_Ta':'Zhou_Ta__ship','Zhou_Ti':'Zhou_Ti__new','Zhou_W':'Zhou_W__new','Zhou_Zr':'Zhou_Zr__new'}
def load(f):
    return np.array([[float(x) for x in l.split()] for l in open(f) if l.strip() and not l.startswith('#')])
def fit(e,s,hi=0.0100001,lo=-1): m=(e<=hi)&(e>=lo); return np.polyfit(e[m],s[m],1)[0], int(m.sum())
def bot(sys,ax):
    f=f'../stress_strain_best_of_trails/{sys}_{ax}.txt'
    if not os.path.exists(f) or sys=='Zhou_Pb': return None
    B=load(f); return B[:,0],B[:,1]
def botblock(sys,ax):
    r=bot(sys,ax)
    if r is None: return None
    e,s=r; n=len(e)//6*6; return e[:n].reshape(-1,6).mean(1), s[:n].reshape(-1,6).mean(1)
def val(sys,ax):
    V=load(f'../stress_strain_valrep1009/{VROW[sys]}_{ax}.txt'); return V[:,1],V[:,2]
rows=[]; out={}
print(f"{'sys':8s}{'ax':5s}{'paper':>7s}{'BoTraw':>8s}{'BoTblk':>8s}{'val1%':>8s}{'val2%':>8s}{'BoT2%':>8s}  n_val")
for sys in list(T7)+list(HCP):
    axes=['100','110','111'] if sys in T7 else ['0001']
    for i,ax in enumerate(axes):
        p = T7[sys][1+i] if sys in T7 else HCP[sys]
        b=bot(sys,ax); bb=botblock(sys,ax); v=val(sys,ax)
        Eb=fit(*b)[0] if b else np.nan; Ebb=fit(*bb)[0] if bb else np.nan; Ev,nv=fit(*v); Ev2=fit(*v,hi=0.0200001)[0]; Eb2=fit(*b,hi=0.0200001)[0] if b else np.nan
        out[f'{sys}_{ax}']=dict(paper=p,bot_raw=Eb,bot_block=Ebb,val_1pct=Ev,val_2pct=Ev2,bot_2pct=Eb2,n_val=nv)
        print(f"{sys:8s}{ax:5s}{p:7.1f}{Eb:8.1f}{Ebb:8.1f}{Ev:8.1f}{Ev2:8.1f}{Eb2:8.1f}  {nv}")
json.dump(out,open('../refit_results_rerun.json','w'),indent=1)
