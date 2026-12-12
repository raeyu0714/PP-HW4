"""CPU model of tile and split semantics plus register and memory layout checks."""
import numpy as np

def model(q,k,v,scale,causal,tile,splits):
    nq,d = q.shape
    nk = len(k)
    blocks = (nk+tile-1)//tile
    pieces = []
    for z in range(splits):
        m = np.full((nq,1), -np.inf)
        den = np.zeros_like(m)
        out = np.zeros_like(q)
        for start in range((blocks*z//splits)*tile, (blocks*(z+1)//splits)*tile, tile):
            end = min(nk,start+tile)
            x = (q @ k[start:end].T)*scale
            if causal:
                x[np.arange(start,end)[None,:]>np.arange(nq)[:,None]+nk-nq] = -np.inf
            top = np.maximum(m,x.max(axis=1,keepdims=True))
            safe = np.where(np.isfinite(top),top,0)
            alpha = np.exp(m-safe)
            p = np.exp(x-safe)
            out = alpha*out + p @ v[start:end]
            den = alpha*den + p.sum(axis=1,keepdims=True)
            m = top
        pieces.append((m,den,out))
    top = np.maximum.reduce([x[0] for x in pieces])
    den = sum(np.exp(m-top)*l for m,l,_ in pieces)
    return sum(np.exp(m-top)*o for m,_,o in pieces)/den

rng = np.random.default_rng(412)
tests = 0
for d in (64,128):
    for nq,nk in [(1,1),(1,8193),(15,17),(64,64),(65,71),(31,7),(127,129),(3,1025)]:
        q,k,v = [rng.normal(size=(n,d)) for n in (nq,nk,nk)]
        for causal in ([False,True] if nq<=nk else [False]):
            for scale in [0.,d**-.5,300.]:
                score = (q@k.T)*scale
                if causal:
                    for i in range(nq):
                        score[i,i+nk-nq+1:] = -np.inf
                p = np.exp(score-score.max(axis=1,keepdims=True))
                ref = (p/p.sum(axis=1,keepdims=True))@v
                for tile in (16,32,64):
                    for splits in sorted({1,min(128,(nk+tile-1)//tile)}):
                        got = model(q,k,v,scale,causal,tile,splits)
                        np.testing.assert_allclose(got,ref,atol=2e-11,rtol=2e-11)
                        tests += 1
    for r in range(64):
        assert sorted(c^((r&7)*8) for c in range(d))==list(range(d))
    # Every 16xD output coordinate has a single lane and register owner.
    owners = [(lane//4+8*(z//2),8*n+2*(lane%4)+z%2)
              for lane in range(32) for n in range(d//8) for z in range(4)]
    assert len(set(owners))==16*d and max(owners)==(15,d-1)
    # Direct P -> A register mapping, including both halves of the K dimension.
    for lane in range(32):
        for j in range(4):
            for u in range(2):
                z = 2*(j&1)+u
                assert owners[(lane*(d//8)+(j>>1))*4+z] == (
                    lane//4+(j%2)*8,(j//2)*8+(lane%4)*2+u)
print(tests,'online/split comparisons passed. Register and swizzle checks passed.')
