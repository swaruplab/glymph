"""Sex truth that resists doublets, for any number of tools.
Foreign = Xist in male nuclei, Y genes in female nuclei. Per depth fifth of the group:
  obs   foreign counts per nucleus / the gene's share in the empty wells = background counts per nucleus (soup equivalents)
  rem_t counts per nucleus that tool t removed
The summary uses the four lower depth fifths: the deepest one holds male-female doublets.
Xist and Y RNA sit in nuclei, so background that looks like an average nucleus weighs chi/soup times; the ratio is printed."""
import argparse,numpy as np,pandas as pd,scipy.sparse as sp
from glymph.io import read_counts
a=argparse.ArgumentParser();a.add_argument('--name');a.add_argument('--raw');a.add_argument('--nuclei');a.add_argument('--tool',action='append');a.add_argument('--out');a.add_argument('--mode',type=float);a=a.parse_args()
raw=read_counts(a.raw);X=sp.csr_matrix(raw.X).astype(float);bc=pd.Index(raw.obs_names.astype(str));gn=raw.var['gene_name'].astype(str).to_numpy();gid=pd.Index(raw.var['gene_id'].astype(str))
t=np.asarray(X.sum(1)).ravel();up=np.char.upper(gn.astype(str));xi=np.flatnonzero(up=='XIST');yi=np.flatnonzero(np.isin(up,['DDX3Y','EIF2S3Y','UTY','KDM5D']));S=lambda M,c:np.asarray(M[:,c].sum(1)).ravel()
T={}
for s in a.tool:
    n,p=s.split('=',1);o=read_counts(p,integer=False);gi=gid.get_indexer(o.var['gene_id'].astype(str));ok=gi>=0
    P=sp.csr_matrix((np.ones(ok.sum()),(np.flatnonzero(ok),gi[ok])),shape=(o.n_vars,raw.n_vars));T[n]=(pd.Index(o.obs_names.astype(str)),(sp.csr_matrix(o.X).astype(float)@P).tocsr())
ids=list(T.values())[0][0]
if a.nuclei: q=pd.read_csv(a.nuclei,sep='\t',dtype=str).set_index('barcode');base=q.index
else: base=ids
called=np.zeros(len(bc),bool);called[bc.get_indexer(base)]=True
v=np.log10(t[(~called)&(t>=20)]);e=np.arange(np.log10(20),v.max()+.05,.05);h=np.convolve(np.histogram(v,e)[0],np.ones(3)/3,'same');k=int(np.argmax(h));mo=10**((e[k]+e[k+1])/2)
if a.mode: mo=a.mode
soup=(~called)&(t>=mo*10**-.2)&(t<=mo*10**.2);pr=np.asarray(X[soup].sum(0)).ravel();pr/=pr.sum()
ev=base[base.isin(bc)]
for n,(i,_) in T.items(): print(a.name,n,'cells returned',len(i),'evaluation nuclei returned',int(ev.isin(i).sum()),'of',len(ev))
for i,_ in T.values(): ev=ev[ev.isin(i)]
ev=ev[t[bc.get_indexer(ev)]>=500];ri=bc.get_indexer(ev);E=X[ri];n=t[ri];x,y=S(E,xi),S(E,yi);chi=np.asarray(E.sum(0)).ravel();chi/=chi.sum()
if a.nuclei: sex=q.loc[ev,'sex'].to_numpy()
else: hx=np.quantile(x/n,.75);sex=np.where((x/n>=.4*hx)&(y<3),'F',np.where((y>=2)&(x/n<.4*hx),'M',''))
M,F=sex=='M',sex=='F';lx,ly=x[F].sum()/n[F].sum(),y[M].sum()/n[M].sum()
sw=(M&(x>=3)&(x/n>=.3*lx))|(F&(y>=3)&(y/n>=.3*ly))
print(a.name,'plateau mode %.0f'%mo,'nuclei scored M',(M&~sw).sum(),'F',(F&~sw).sum(),'set aside M',(M&sw).sum(),'F',(F&sw).sum())
R=[]
for lab,G,ii,c in(('Xist_in_male',M&~sw,xi,x),('Y_in_female',F&~sw,yi,y)):
    g=np.flatnonzero(G);b=pd.qcut(n[g],5,labels=False,duplicates='drop');sh=pr[ii].sum()
    for lo in (*range(5),'lower4'):
        j=g[b==lo] if lo!='lower4' else g[b<4]
        r=dict(library=a.name,truth=lab,fifth=lo if lo=='lower4' else lo+1,nuclei=len(j),median_depth=np.median(n[j]),foreign=int(c[j].sum()),chi_over_soup=chi[ii].sum()/sh,obs=c[j].mean()/sh,obs_share=c[j].sum()/n[j].sum()/sh)
        for tn,(i,Z) in T.items():
            z=Z[i.get_indexer(ev[j])];rm=(n[j]-np.asarray(z.sum(1)).ravel());r['rem_'+tn]=rm.mean();r['ratio_'+tn]=rm.mean()/r['obs'];r['foreign_removed_'+tn]=1-S(z,ii).sum()/max(c[j].sum(),1)
        R.append(r)
d=pd.DataFrame(R);d.to_csv(a.out,sep='\t',index=False,float_format='%.5g');pd.set_option('display.width',250);print(d.drop(columns='library').to_string(index=False,float_format=lambda v:f'{v:.3g}'))
