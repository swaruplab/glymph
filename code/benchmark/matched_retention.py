import pandas as pd,numpy as np
held="hgmm_20k_5pv2_HT hgmm_10k_5p_gemx hgmm_10k_3p_chromX hgmm_5k_3p_multiplex hgmm_1k_3p_LT hgmm_10k_v3_DI hgmm_1k_v2 xeno_noHSC_1 xeno_noHSC_2 xeno_noHSC_3 xeno_HSC_2 bd_hgmm_mix2".split()
d=pd.read_csv('res/strength_sweep.tsv',sep='\t');out=[]
for lib,q in d.groupby('library'):
    q=q.set_index('tool');row=dict(library=lib,held=lib in held)
    for a,e in (('ARS','ERS'),('ARS_pooled','ERS_pooled')):
        c=q[q.index.str.startswith('cb_')].sort_values(e);x=q.loc['glymph_0.003',e];lo,hi=c[e].min(),c[e].max()
        row[a+'_glymph']=q.loc['glymph_0.003',a];row[a+'_cb_matched']=np.interp(x,c[e],c[a]);row[a+'_inside']=lo<=x<=hi
    out.append(row)
m=pd.DataFrame(out);m['d']=m.ARS_glymph-m.ARS_cb_matched;m['dp']=m.ARS_pooled_glymph-m.ARS_pooled_cb_matched;m.to_csv('res/matched_retention.tsv',sep='\t',index=False)
print(m.round(3).to_string())
from scipy.stats import wilcoxon
for n,q in (('held',m[m.held]),('all',m)): print(n,q[['ARS_glymph','ARS_cb_matched','ARS_pooled_glymph','ARS_pooled_cb_matched']].mean().round(4).to_dict(),'glymph ahead',(q.d>0).sum(),(q.dp>0).sum(),'of',len(q),'p',round(wilcoxon(q.d).pvalue,4),round(wilcoxon(q.dp).pvalue,4))
