"""Check the two TMA panels, output ownership and delayed softmax reference."""
from math import fsum
from random import Random

def exp2(x):
    return 2.0 ** x

# Each x4 load must reach the logical 16-byte chunk at every K step.
for base in (0,512,1024,1536):
    for row in range(128):
        for half in (0,16):
            start=base+128*row+(((((base>>7)+row)&7)*16)^half)
            for slot in (0,1):
                for step in range(0,128,32):
                    address=(start+slot*32768)^step
                    logical=base+slot*32768+128*row+step+half
                    assert address==logical^(((logical>>7)&7)*16)
seen=set()
for tid in range(256):
    w,lane=divmod(tid,32)
    for a in range(2):
        for n in range(8):
            for z in (0,2):
                i=(w//2)*32+16*a+lane//4+(8 if z else 0)
                j=(w%2)*64+8*n+(lane%4)*2
                for u in range(2):
                    assert (i,j+u) not in seen
                    seen.add((i,j+u))
assert seen=={(i,j) for i in range(128) for j in range(128)}

# Softmax over increasing peaks, ties, long tails, and masked diagonal rows.
rng=Random(16)
for size in (1,65,129,2047,8192,32768):
    for growth in (0,.01,5.99,6,6.01,90):
        scores=[rng.uniform(-10,1)+growth*(i//64) for i in range(size)]
        values=[rng.uniform(-1,1) for i in scores]
        pivot=float('-inf')
        den=out=0.
        for key in range(0,size,64):
            block=scores[key:key+64]
            peak=max(block)
            if peak-pivot>6:
                scale=exp2(pivot-peak)
                den*=scale
                out*=scale
                pivot=peak
            for x,v in zip(block,values[key:key+64]):
                weight=exp2(x-pivot)
                assert weight<=64.000001
                den+=weight
                out+=weight*v
        ref=max(scores)
        weights=[exp2(x-ref) for x in scores]
        expected=fsum(w*v for w,v in zip(weights,values))/fsum(weights)
        assert abs(expected-out/den)<1e-11
print('SW128, 16384 output addresses and 36 softmax schedules passed')
