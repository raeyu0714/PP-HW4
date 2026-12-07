#!/usr/bin/env python3
"""Independent host check of the R3 CRT formula and four-limb arithmetic.
Not the GPU implementation or driver correctness test. No course input files.
"""
import argparse,json,math,random,re
from pathlib import Path
from fractions import Fraction
P=[251,241,239,233,229,227,223,211,199,197,193,191,181,179,173,167]
MASK=(1<<32)-1
def limbs(x):return [(x>>(32*i))&MASK for i in range(4)]
def value(x):return sum(v<<(32*i) for i,v in enumerate(x))
def sub(a,b):
    out=[];borrow=0
    for ai,bi in zip(a,b):
        bi+=borrow;out.append((ai-bi)&MASK);borrow=int(ai<bi)
    return out
def add_term(x,dot,p,inv,coeff,M):
    t=(dot%p)*inv%p
    out=[];carry=addcarry=0
    for ai,ci in zip(x,limbs(coeff)):
        prod=ci*t+carry;carry=prod>>32
        s=ai+(prod&MASK)+addcarry;out.append(s&MASK);addcarry=s>>32
    assert carry==addcarry==0
    if value(out)>=M:out=sub(out,limbs(M))
    return out
def plan(k,q):
    bound=1+(k-1).bit_length()+2*q
    for n in range(1,17):
        m=math.prod(P[:n])
        if m.bit_length()>bound:return P[:n],m
    return [],0
def reconstruct(raw,ps,m):
    x=[0]*4
    for dot,p in zip(raw,ps):
        coeff=m//p;x=add_term(x,dot,p,pow(coeff,-1,p),coeff,m)
    u=value(x)
    return -value(sub(limbs(m),x)) if u>m//2 else u
def center(x,p):return (x+p//2)%p-p//2
def residue_code(x,p):
    a=abs(x);r=(((a>>32)%p)*((1<<32)%p)+(a&MASK)%p)%p
    s=-r if x<0 else r
    if s>p//2:s-=p
    if s<-(p//2):s+=p
    return s
def check_source():
    s=(Path(__file__).resolve().parents[1]/"gemm_r3.cuh").read_text()
    table=s.split("static const Plan plans[16]={",1)[1].split("\n};",1)[0]
    rows=[l.strip().rstrip(",") for l in table.splitlines() if l.strip()]
    assert len(rows)==16
    for n,row in enumerate(rows,1):
        # Extract first four scalar/array fields, then all uint32 limbs.
        r=re.match(r"\{(\d+),0,\{([^}]*)\},\{([^}]*)\},",row);assert r
        ps=P[:n];m=math.prod(ps)
        assert int(r[1])==n and list(map(int,r[2].split(",")))==ps
        assert list(map(int,r[3].split(",")))==[pow(m//p,-1,p) for p in ps]
        words=[int(x,16) for x in re.findall(r"0x([0-9a-f]+)u",row)]
        assert words==limbs(m)+limbs(m//2)+sum((limbs(m//p) for p in ps),[])
    print("CUDA plan constants matched independent Python exact integers")
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path);a=p.parse_args()
    check_source()
    rng=random.Random(20261207);trials=0
    for n in range(1,17):
        ps=P[:n];m=math.prod(ps)
        for z in [0,1,-1,m//2,-(m//2)]+[rng.randrange(-(m//2),m//2+1) for _ in range(100)]:
            assert reconstruct([center(z,p) for p in ps],ps,m)==z;trials+=1
    for p in P:
        for z in [0,1,-1,2**52,-2**52]+[rng.randrange(-2**52,2**52) for _ in range(1000)]:
            assert residue_code(z,p)==center(z,p)
    rows=[]
    for k in (8192,16384,65536):
        for tol in (.01,.001,1e-5,1e-11,1e-12):
            q=max(8,math.ceil(-math.log2(tol))+4)
            ps,m=plan(k,q)
            assert ps and m>2*k*(1<<q)**2
            assert k*max(p//2 for p in ps)**2<2**31
            # Bounded exact integer dot including cancellation and max bound.
            for u,v in [(1,1),(1,-1)]:
                qa=[u*(1<<q)]*k;qb=[v*(1<<q)]*k
                raw=[k*center(qa[0],p)*center(qb[0],p) for p in ps]
                assert reconstruct(raw,ps,m)==u*v*k*(1<<q)**2
            # Small exact rational adversarial vectors check the L2 guard.
            Q=1<<q
            vals=[[Fraction(1,2)]+[Fraction(1,2*Q)]*255,
                  [Fraction(-1)**i*Fraction(rng.randint(1,2**30),2**31) for i in range(256)],
                  [Fraction(0)]*256]
            errors=[]
            for v in vals:
                norm=sum(x*x for x in v);loss=sum((x-Fraction(round(x*Q),Q))**2 for x in v)
                errors.append(math.sqrt(float(loss/norm)) if norm else 0.)
            rows.append(dict(k=k,tol=tol,q=q,moduli=len(ps),product_bits=m.bit_length(),
                max_int32_dot=k*max(p//2 for p in ps)**2,
                operand_relative_errors=errors,guard_accept=[x<=tol/16 for x in errors]))
    result={"exact_centered_crt_tests":trials,"constant_tables":"pass","rows":rows,
            "limitation":"CPU exact arithmetic only; GPU floating point, end-to-end tolerance, arbitrary exponents and performance not established"}
    s=json.dumps(result,indent=2)
    if a.out:a.out.write_text(s+"\n")
    else:print(s)
if __name__=="__main__":main()
