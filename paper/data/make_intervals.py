"""95% percentile intervals of pooled F1, coverage and selective risk (full system, standard condition),
resampling whole timetables. Descriptive: uses only the per-timetable counts already saved. Post hoc addition."""
import json, sys, numpy as np
R='stair-auto/results/'; B=10000
def units(f,arm='M4',c='normal'):
    t=json.load(open(R+f,encoding='utf8'))[c]['timetables'][arm]
    return {k:(np.array([v[x] for x in('TP','FP','FN')]) if isinstance(v,dict) else np.array(v[:3])) for k,v in t.items()}
def m(s): tp,fp,fn=s.T; return 200*tp/(2*tp+fp+fn),100*(tp+fp)/(tp+fn),100*fp/(tp+fp)
def run(a,b=None):
    K=sorted(a);A=np.array([a[k] for k in K],float);rng=np.random.default_rng(20261224)
    ix=rng.integers(0,len(K),(B,len(K)));bs=m(A[ix].sum(1));o={n:[float(x[0]),*map(float,np.percentile(y,[2.5,97.5]))] for n,x,y in zip(('F1','coverage','risk'),m(A.sum(0,keepdims=True)),bs)}
    if b is not None:
        assert sorted(b)==K; Bm=np.array([b[k] for k in K],float); fb=m(Bm[ix].sum(1))[0]; f=m(Bm.sum(0,keepdims=True))[0][0]
        o['given_minus_run_F1']=[float(f-o['F1'][0]),*map(float,np.percentile(fb-bs[0],[2.5,97.5]))]
        g=(fb-bs[0])/(100-bs[0])*100; o['gap_closed_percent']=[float((f-o['F1'][0])/(100-o['F1'][0])*100),*map(float,np.percentile(g,[2.5,97.5]))]
    o['n']=len(K); return o
out={}
for n,f,g in(('bahria','results_EXT_bahria2026_i8.json','results_EXT_e1a_bahria.json'),('tarumt','results_EXT_tarumt202601_i8.json','results_EXT_e1a_tarumt.json')):
    a,b=units(f),units(g); out[n]=run(a,b); out[n+'_layout_given']=run(b)
def byfile(u):
    o={}
    for k,v in u.items(): f=k.rsplit(':',1)[0]; o[f]=o.get(f,0)+v
    return o
a,b=units('results_EXT_bahria2026_i8.json'),units('results_EXT_e1a_bahria.json')
out['bahria_by_file']=run(byfile(a),byfile(b))
json.dump(out,open('paper/data/intervals.json','w'),indent=1)
for k,v in out.items(): print(k,{a:(b if isinstance(b,int) else [round(x,2) for x in b]) for a,b in v.items()})
