"""CPU checks of R17 queue ownership and R6 staggered attention schedules."""
from math import isclose, fsum, ldexp
from random import Random
from struct import pack, unpack

# One leader publishes the next completed tile before recycling the old one.
for count in range(1,129):
    slots=[0,1 if count>1 else None,None]
    for step in range(count):
        assert slots[step%3]==step
        if step+2<count:
            ahead=(step+2)%3
            assert slots[ahead] is None
            slots[ahead]=step+2
        slots[step%3]=None
        if step+1<count:
            assert slots[(step+1)%3]==step+1
    assert slots==[None]*3

# Check fast scaling for every exponent pair possible after frexp(FP32).
for e in range(-296,257):
    x=unpack('>d',pack('>Q',(1023+e)<<52))[0]
    assert x==ldexp(1.,e)

for d in (64,128):
    stripes=d//16
    qk=[]
    pv=[]
    for k in range(stripes):
        for n in range(4):
            qk.append((k,n))
            pv.append(divmod(k*4+n,stripes))
    assert qk==[(k,n) for k in range(stripes) for n in range(4)]
    assert pv==[(i,j) for i in range(4) for j in range(stripes)]

rng=Random(17)
for causal in (False,True):
    for tiles in (2,3,4,9,64,256,512):
        end=tiles*64
        # An early warp may finish before the CTA's last K panel.
        for warp in range(8):
            visible=end-128+16*(warp+1) if causal else end
            row_limit=visible-rng.randrange(16) if causal else visible
            logits=[rng.uniform(-3,3)+10*(i//256%4) for i in range(row_limit)]
            vals=[rng.uniform(-1,1) for i in range(row_limit)]
            pivot=-float('inf')
            den=out=0.
            retained=None
            for t in range(tiles+1):
                key=t*64
                # TMA loads K[t] and V[t-1], including a V-only drain.
                loaded_k=t if t<tiles else None
                loaded_v=t-1 if t else None
                if t and key-64<visible:
                    idx,probs=retained
                    assert idx==loaded_v
                    out+=fsum(w*z for w,z in zip(probs,vals[idx*64:idx*64+64]))
                    retained=None
                if key>=visible:
                    continue
                assert loaded_k==t and retained is None
                scores=logits[key:key+64]
                peak=max(scores)
                if peak-pivot>6:
                    adj=2.**(pivot-peak)
                    out*=adj
                    den*=adj
                    pivot=peak
                probs=[2.**(x-pivot) for x in scores]
                den+=fsum(probs)
                retained=t,probs
            assert retained is None
            best=max(logits)
            weights=[2.**(x-best) for x in logits]
            ref=fsum(w*z for w,z in zip(weights,vals))/fsum(weights)
            assert isclose(out/den,ref,abs_tol=1e-12)
print('Three-slot TMA, 553 scales, MMA order and 112 staggered schedules passed')
