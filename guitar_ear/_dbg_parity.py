import numpy as np, importlib.util, sys
import mir_eval, mir_eval.transcription as t, mir_eval.util as u
spec=importlib.util.spec_from_file_location('st','guitar_ear/score_transcription.py'); st=importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
src=open('guitar_ear/test_eval_scoring.py').read()
fn=src[src.index('def _random_case'):src.index('def test_fallback_matcher_parity')]
ns={'np':np,'st':st}; exec(fn, ns)
print('NDEC', t.N_DECIMALS); print('numpy',np.__version__,'py',sys.version.split()[0],'mir_eval',mir_eval.__version__)
rng=np.random.default_rng(7)
for case in range(300):
    args=ns['_random_case'](rng,int(rng.integers(1,25)),int(rng.integers(1,25)))
    k=dict(onset_tolerance=0.05,pitch_tolerance=50.0,strict=False,offset_ratio=None)
    e=t.match_notes(*args,**k); g=st.fallback_match_notes(*args,**k)
    if [tuple(map(int,x)) for x in e]!=[tuple(map(int,x)) for x in g]:
        r,rh,ei,eh=args
        od=np.around(np.abs(np.subtract.outer(r[:,0],ei[:,0])),7)
        pd=np.abs(1200*np.subtract.outer(np.log2(rh),np.log2(eh)))
        H=np.where((od<=0.05)*(pd<=50))
        G={}
        for a,b in zip(*H): G.setdefault(b,[]).append(a)
        print('case',case,'len e/g',len(e),len(g))
        print('G',{int(k):[int(x) for x in v] for k,v in G.items()})
        m1=u._bipartite_match({k:list(v) for k,v in G.items()}); m2=st._bipartite_match({k:list(v) for k,v in G.items()})
        print('util',sorted((int(a),int(b)) for a,b in m1.items())); print('port',sorted((int(a),int(b)) for a,b in m2.items()))
        print('types',type(next(iter(G))), [type(x) for x in list(G.values())[0][:1]])
        print('od',repr(od[13,12]),'raw',repr(abs(r[13,0]-ei[12,0])),'pd',repr(pd[13,12]))
        print('r13',repr(r[13,0]),'e12',repr(ei[12,0]),'rh',repr(rh[13]),'eh',repr(eh[12]))
        e2=t.match_notes(*args,**k); print('again',len(e2))
        import inspect; print('SRC0', inspect.getsource(t.match_notes).split('# set the comparison')[0][-600:])
        break
