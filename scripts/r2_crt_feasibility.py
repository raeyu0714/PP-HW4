#!/usr/bin/env python3
"""Offline centered-residue CRT feasibility, NOT a GPU GEMM or Ozaki-II implementation.

Model: x in [-1,1], round x*2**q to signed integers. For arbitrary
K-term dot products, product of coprime moduli must exceed 2*K*Q*Q.
Each centered residue dot must fit signed int32. Exact CRT reconstructs
a signed integer dot. FP64 scaling/roundoff, dynamic range, GPU packing
and reconstruction costs still require independent analysis.
"""
import argparse
import json
import math
import random
from fractions import Fraction

def primes():
    return [p for p in range(127,2,-2) if all(p%d for d in range(3,math.isqrt(p)+1,2))]
def plan(k,q):
    limit=2*k*(1<<q)**2
    m=1;mods=[]
    for p in primes():
        if k*(p//2)**2>2**31-1:continue
        mods.append(p);m*=p
        if m>limit:break
    return mods,m,m>limit
def center(x,p):return (x+p//2)%p-p//2
def crt(res,mods,m):
    s=sum((r%p)*(m//p)*pow(m//p,-1,p) for r,p in zip(res,mods))%m
    return s-m if s>m//2 else s
def test(k,q,n,seed):
    mods,m,ok=plan(k,q)
    if not ok:return {"supported":False,"moduli":mods,"product_bits":m.bit_length()}
    rng=random.Random(seed);Q=1<<q;err=0.0
    for trial in range(n):
        # Use exact rational input values to check quantization separately.
        # Bounded samples only; no claim about arbitrary FP64 vector norms.
        a=[Fraction(rng.randint(-2**55,2**55),2**55) for _ in range(k)]
        b=[Fraction(rng.randint(-2**55,2**55),2**55) for _ in range(k)]
        qa=[round(x*Q) for x in a];qb=[round(x*Q) for x in b]
        ref=sum(x*y for x,y in zip(qa,qb))
        res=[sum(center(x,p)*center(y,p) for x,y in zip(qa,qb)) for p in mods]
        assert all(-2**31<=x<=2**31-1 for x in res)
        assert crt(res,mods,m)==ref
        den=math.sqrt(float(sum(x*x for x in a)*sum(y*y for y in b)))
        real=sum(x*y for x,y in zip(a,b))
        if den:err=max(err,abs(float(Fraction(ref,Q*Q)-real))/den)
    return {"supported":True,"moduli":mods,"product_bits":m.bit_length(),"tests":n,"max_normalized_quant_error_sample":err,
        "int8_dot_products":len(mods),"p8_triangular_products":36,"note":"exact CPU reconstruction only; not full FP64 error guarantee or GPU cost"}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--k",type=int,default=8192);p.add_argument("--qbits",type=int,nargs="+",default=[40,44,48,52])
    p.add_argument("--samples",type=int,default=3);p.add_argument("--seed",type=int,default=123)
    a=p.parse_args()
    if not 1<=a.k<=1048576 or not 1<=a.samples<=10 or any(not 1<=q<=60 for q in a.qbits):p.error("bounded test limits")
    if a.k*a.samples*len(a.qbits)>500000:p.error("offline sample budget exceeded")
    print(json.dumps([dict(k=a.k,qbits=q,**test(a.k,q,a.samples,a.seed)) for q in a.qbits],indent=2))
if __name__=="__main__":main()
