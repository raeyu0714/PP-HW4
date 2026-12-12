"""CPU models of R4's memory layout and R15's accumulation order."""
from math import fsum
from random import Random
from struct import pack, unpack

for d in [64,128]:
    # Model the TMA destination independently using byte addresses.
    sm=[None]*(64*d)
    for stripe in range(d//64):
        for row in range(64):
            for col in range(64):
                addr=(stripe*4096+row*64+col)*2
                physical=addr^(((addr>>7)&7)<<4)
                sm[physical//2]=(row,col+stripe*64)
    for row in range(64):
        for col in range(d):
            idx=(col//64)*4096+row*64+((col%64)^((row&7)*8))
            assert sm[idx]==(row,col)

for nq,nk in [(128,192),(256,2048),(4096,4096),(16384,16384),(32768,32768)]:
    for causal in [False,True]:
        for first in range(0,nq,128):
            end=first+128+nk-nq if causal else nk
            assert end%64==0 and end<=nk
            for warp in range(8):
                q0=first+16*warp
                limit=q0+16+nk-nq if causal else nk
                last=(limit-1)//64*64
                assert last+64<=end
                for key in {0,max(0,last-64),last,last+64,end-64}:
                    skip=key>=end or (causal and key>=q0+16+nk-nq)
                    full=not causal or key+64<=q0+nk-nq+1
                    assert skip==(key>=limit)
                    if not skip:
                        assert full==(key+63<=(q0+nk-nq if causal else nk-1))
            # One wait retires both K and V. Opposite slots never alias.
            pending=[0,None]
            for i in range(end//64):
                slot=i%2
                assert pending[slot]==i
                pending[slot]=None
                if (i+1)*64<end:
                    assert pending[1-slot] is None
                    pending[1-slot]=i+1
            assert pending==[None,None]

def fp(x):
    return unpack('f',pack('f',x))[0]

rng=Random(15)
for k in range(64,16385,32):
    for sign in (1,-1):
        ref=[]
        local=total=cross=0.
        for pos in range(0,k,64):
            hi=fp(sign**(pos//64)*rng.uniform(.5,1))
            lo=fp(rng.uniform(-.001,.001))
            ref.extend((hi,lo))
            cross=fp(cross+1024*lo)
            local=fp(local+hi)
            if pos+64>=k or (pos+64)%512==0:
                v=fp(cross/1024+local)
                t=fp(total+v)
                local=fp(v-fp(t-total))
                total=t
                cross=0.
        assert cross==0 and abs(total-fsum(ref))<1e-6*fsum(map(abs,ref))
print('SW128, causal tiles, double buffering and 1022 mixed schedules passed')
