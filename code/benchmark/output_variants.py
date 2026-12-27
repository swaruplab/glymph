"""One fit per library, many output settings. Mixtures: ARS and ERS of Cargnelli et al. 2026 (cells >= 75% one species, mito <= 15%).
usage: variants.py out.tsv lib.h5ad[:genes?] ... ; settings in SETS (name -> Config overrides)."""
import sys,os,re,json,copy,dataclasses,time,numpy as np,scipy.sparse as sp,torch,warnings
from glymph import api;from glymph.io import read_counts
SETS=json.loads(os.environ.get('SETS','{}')) or {'rc3':dict(gene_limit=0.)}
FIT=json.loads(os.environ.get('FIT','{}'))
out=open(sys.argv[1],'a');orig=api.denoise
def score(res,X,sp_h,sp_m,H,cells):
    Y=X.copy();Y.data=res['data'][KEEPIDX] if KEEPIDX is not None else res['data']
    A,E,pa,pe=[],[],[0,0],[0,0]
    for rows,own in((sp_h,H),(sp_m,~H)):
        r=np.asarray(X[rows].sum(0)).ravel();c=np.asarray(Y[rows].sum(0)).ravel()
        g=~own&(r>0);A.append(np.minimum(1,(r[g]-c[g])/r[g]).mean());pa[0]+=(r-c)[g].sum();pa[1]+=r[g].sum()
        g=own&(r>0);E.append((c[g]/r[g]).mean());pe[0]+=c[g].sum();pe[1]+=r[g].sum()
    return np.mean(A),np.mean(E),pa[0]/pa[1],pe[0]/pe[1]
KEEPIDX=None
def patched(model,csr,unit,pool,prior,cfg,t_cell=0.,u=None):
    X=sp.csr_matrix((csr.data.cpu().numpy(),csr.indices.cpu().numpy(),csr.indptr.cpu().numpy()),shape=csr.shape);ref=None
    H=GENEH[LASTGENES[0]] if GENEH is not None else None
    for nm,o in SETS.items():
        r=orig(model,csr,unit,pool,prior,dataclasses.replace(cfg,**o),t_cell,u=u)
        if ref is None:
            ref=r;t=np.asarray(X.sum(1)).ravel();cells=(r['cell_prob']>=.5)&(t>=500)
            if H is not None:
                f=np.asarray(X[:,~H].sum(1)).ravel()/np.maximum(t,1);mt=np.asarray(X[:,MT[LASTGENES[0]]].sum(1)).ravel()/np.maximum(t,1);ok=cells&(mt<=.15);h=ok&(f<=.25);m=ok&(f>=.75)
        rem=1-r['data'][np.repeat(cells,np.diff(X.indptr))].sum()/X[cells].sum()
        row=[NAME,TAG,nm,int(cells.sum()),round(rem,4)]
        if H is not None: row+=[round(float(q),4) for q in score(r,X,h,m,H,cells)]
        print('\t'.join(map(str,row)),flush=True);out.write('\t'.join(map(str,row))+'\n');out.flush()
        if os.environ.get('SAVE'):
            d=os.environ['SAVE']+f'/{TAG}_{nm}';os.makedirs(d,exist_ok=True);Y=X.copy();Y.data=r['data'];k=r['cell_prob']>=.5;Y=Y[k];Y.eliminate_zeros()
            import anndata as ad,pandas as pd
            v=ADATA.var.iloc[LASTGENES[0]].copy();ad.AnnData(Y,obs=pd.DataFrame(index=ADATA.obs_names[LASTAN[0]][k]),var=v).write_h5ad(f'{d}/{NAME}.h5ad')
    return ref
api.denoise=patched
oe=api.estimate_priors;LASTGENES=[None];LASTAN=[None]
def pe(*a,**k):
    p=oe(*a,**k);LASTGENES[0]=p.genes;LASTAN[0]=p.analyzed;return p
api.estimate_priors=pe
TAG=os.environ.get('TAG','fit0')
for f in sys.argv[2:]:
    NAME=os.path.basename(f).split('.')[0];ADATA=read_counts(f)
    nm=np.array([str(a)+'|'+'|'.join(map(str,b)) for a,b in zip(ADATA.var_names,ADATA.var.astype(str).values)])
    H=np.array([bool(re.search('GRCh38|hg19',a)) for a in nm]);Mm=np.array([bool(re.search('mm10|GRCm39',a)) for a in nm])
    GENEH=H if H.any() and Mm.any() else None;MT=np.array([bool(re.search('_mt-',a.lower())) for a in nm])
    t0=time.time();r=api.remove_background(ADATA,unit_key='unit' if 'unit' in ADATA.obs else None,pool_key='pool' if 'pool' in ADATA.obs else None,config=api.Config(**FIT),log=lambda *a:print(*[str(x)[:300] for x in a]) if os.environ.get('LOG') else None);print(NAME,TAG,'done %.0fs'%(time.time()-t0),flush=True)
