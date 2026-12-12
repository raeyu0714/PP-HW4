"""CPU models for the R14 layouts and grouped accumulation boundaries."""
from random import Random
from struct import pack, unpack
from math import fsum

rng = Random(14)
for k,n in [(32,64),(96,128),(512,192)]:
    ld=n+7
    src=list(range(k*ld))
    dst=[None]*(n*k)
    for i in range(0,k,32):
        for j in range(0,n,32):
            tile=[[None]*33 for _ in range(32)]
            for tid in range(256):
                y,x=divmod(tid,32)
                for t in range(0,32,8):
                    tile[y+t][x]=src[(i+y+t)*ld+j+x]
            for tid in range(256):
                y,x=divmod(tid,32)
                for t in range(0,32,8):
                    dst[(j+y+t)*k+i+x]=tile[x][y+t]
    assert dst==[src[i*ld+j] for j in range(n) for i in range(k)]

m,k=32,1056
lda,ldb,ldc=k+5,23,19
a=[rng.randrange(-10,11) for _ in range(m*lda)]
b=[rng.randrange(-10,11) for _ in range(k*ldb)]
c=[7.]*(m*ldc)
for block in range(m//16):
    acc=[[0]*16 for _ in range(16)]
    for start in range(0,k,32):
        panel=[[None]*17 for _ in range(32)]
        for tid in range(256):
            for u in range(2):
                i=tid//16+16*u
                panel[i][tid%16]=b[(start+i)*ldb+tid%16]
        for tid in range(256):
            warp,lane=divmod(tid,32)
            for r in (2*warp,2*warp+1):
                x=a[(16*block+r)*lda+start+lane]
                for j in range(16):
                    acc[r][j]+=x*panel[lane][j]
    for r,row in enumerate(acc):
        for j,x in enumerate(row):
            idx=(16*block+r)*ldc+j
            c[idx]=1.5*x-.25*c[idx]
for r in range(m):
    for j in range(16):
        assert c[r*ldc+j]==1.5*sum(a[r*lda+t]*b[t*ldb+j] for t in range(k))-1.75
    assert c[r*ldc+16:(r+1)*ldc]==[7.]*3

def fp(x):
    return unpack('f',pack('f',x))[0]

for k in range(64,16385,32):
    values=[fp(rng.uniform(-1,1)) for _ in range((k+63)//64)]
    local=total=comp=0.
    idx=0
    for end in range(64,2*k+1,64):
        if end%128==0 or end==2*k:
            local=fp(local+values[idx])
            idx+=1
            if end%1024==0 or end==2*k:
                y=fp(local-comp)
                t=fp(total+y)
                comp=fp(fp(t-total)-y)
                total=t
                local=0.
    assert idx==len(values) and local==0
    assert abs(total-fsum(values))<=1e-6*fsum(map(abs,values))
print("Transpose, skinny FP64 indexing and all 511 mixed lengths passed")
