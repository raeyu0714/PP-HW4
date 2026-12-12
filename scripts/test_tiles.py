"""Index checks for the wide GEMM CTAs and both x4 attention loads."""
from itertools import product

for width in (32,64,128):
    wn = width//16
    writes = set()
    for warp,lane,a,n,z in product(range(8),range(32),range(2),range(wn),range(4)):
        i = warp//2*32 + a*16 + lane//4 + (z//2)*8
        j = warp%2*(width//2) + 8*n + lane%4*2 + z%2
        assert (i,j) not in writes and i<128 and j<width
        writes.add((i,j))
    assert len(writes)==128*width

for d,n in [(64,64),(128,32),(128,64)]:
    def offset(r,c):
        return r*d+(c^((r&7)*8))
    # Model 32 row addresses issued by an x4 collective. The two pairs
    # must reproduce the old x2 collectives, including V's transpose.
    for v in [False,True]:
        rows,cols = (n,d) if v else (d,n)
        for k,j in product(range(0,rows,16),range(0,cols,16)):
            x4 = [offset(k+lane%16,j+8*(lane//16)) if v else
                  offset(j+lane%8+8*(lane//16),k+8*((lane//8)%2)) for lane in range(32)]
            x2 = [offset(k+lane,j+8*half) if v else
                  offset(j+8*half+lane%8,k+8*(lane//8))
                  for half in range(2) for lane in range(16)]
            assert x4==x2 and len(set(x4))==32
            assert all(0<=idx<=n*d-8 and idx%8==0 for idx in x4)
    for warps in (1,4,8):
        for nq in (1,16,31,64,129,2049):
            groups=(nq+16*warps-1)//(16*warps)
            starts=[(groups-1-i)*16*warps for i in range(groups)]
            assert sorted(x for start in starts for x in range(start,min(nq,start+16*warps)))==list(range(nq))
print("CTA coverage and x4 vs x2 addresses passed")
