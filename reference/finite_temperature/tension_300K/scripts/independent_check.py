import numpy as np, glob, os, sys
d=sys.argv[1]
def fit(f,m):
    a=np.loadtxt(f,comments='#',ndmin=2)
    k=a[:,1]<=m
    p=np.polyfit(a[k,1],a[k,2],1)
    return p[0],int(k.sum())
R={}
for f in sorted(glob.glob(d+'/*.txt')):
    n=os.path.basename(f)[:-4]; row,ax=n.rsplit('_',1)
    if ax not in('100','110','111','0001'): continue
    R[(row,ax)]=[fit(f,m) for m in (0.0100001,0.0050001,0.0200001)]
for (row,ax),v in R.items():
    print(f"{row:16s}{ax:5s} E={v[0][0]:8.1f} n={v[0][1]} | 0.5%:{v[1][0]:8.1f}(n{v[1][1]}) 2%:{v[2][0]:8.1f}(n{v[2][1]})")
cub=[(k,v) for k,v in R.items() if k[1]!='0001']
print(len(cub))
for j,nm in((1,'0-0.5'),(2,'0-2')):
    ch=[(abs(v[j][0]/v[0][0]-1)*100,k) for k,v in cub]
    print(nm,'median',np.median([c for c,_ in ch]),'max',max(ch))
exp={'ZFS_Ni':199.5,'Zhou_Ni':199.5,'Zhou_Ag':82.7,'Zhou_Al':70.6,'Zhou_Au':78.5,'Zhou_Cu':129.8,'Zhou_Pb':16.1,'Zhou_Pd':121,'Zhou_Pt':170,'ZFS_Cr':279,'ZFS_Fe':211.4,'Zhou_Fe':211.4,'Zhou_Mo':324.8,'Zhou_Ta':185.7,'Zhou_W':411}
c=0
for r,e in exp.items():
    rows=[k for k in R if k[0].startswith(r+'__') and k[1]!='0001']
    es=[R[k][0][0] for k in rows]; ok=min(es)<=e<=max(es); c+=ok
    print(r,e,[round(x,1) for x in es],f"[{min(es):.1f},{max(es):.1f}]",ok)
print('count',c)
for r,e in {'Zhou_Mg':[44.7],'Zhou_Ti':[120.2],'Zhou_Co':[211,328.5],'Zhou_Zr':[99.1,125.4]}.items():
    k=[k for k in R if k[0].startswith(r+'__') and k[1]=='0001'][0]; E=R[k][0][0]
    print(k,round(E,1),[(x,round((E/x-1)*100,1)) for x in e])
