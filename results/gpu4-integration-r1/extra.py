#!/usr/bin/env python3
from pathlib import Path
r=Path.home()/'hw4-integration-r1-8a8da77';d=r/'independent-cases';d.mkdir(exist_ok=True)
cases={
'ind-native':dict(M=1024,N=1056,K=1024,typeAB='bf16',typeC='fp32',tol='0.01',opA='T',lda=1037,ldb=1069,ldc=1073,alpha=0.5,beta=0.25,distA='normal(0,1)',distB='uniform(-1,1)',distC='normal(0,1)'),
'ind-fp32':dict(M=1024,N=1032,K=1024,typeAB='fp32',typeC='fp32',tol='1e-5',opB='T',ldb=1037,ldc=1040,alpha=0.5,beta=-0.25,distA='uniform(-1,1)',distB='normal(0,1)',distC='uniform(-1,1)'),
'ind-mixed64':dict(M=1024,N=1024,K=1024,typeAB='fp64',typeC='fp64',tol='1e-5',opA='T',lda=1031,alpha=-0.5,beta=0.25,distA='uniform(-1,1)',distB='normal(0,1)',distC='normal(0,1)'),
'ind-strict':dict(M=1024,N=1024,K=1024,typeAB='fp64',typeC='fp64',tol='1e-12',opB='T',ldb=1031,alpha=1.0,beta=0.5,distA='normal(0,1)',distB='uniform(-1,1)',distC='uniform(-1,1)'),
'ind-wide':dict(M=1024,N=1024,K=1024,typeAB='fp64',typeC='fp64',tol='1e-12',distA='outer(normal(0,1),30)',distB='inner(normal(0,1),10)'),
'ind-skinny':dict(M=4096,N=16,K=4096,typeAB='fp64',typeC='fp64',tol='1e-12',opA='T',lda=4103,ldc=19,distA='normal(0,1)',distB='normal(0,1)'),
'ind-batch':dict(M=128,N=128,K=64,typeAB='fp16',typeC='fp32',tol='0.01',opA='T',lda=135,ldc=139,batch=64,alpha=0.125,beta=0.25,distA='normal(0,1)',distB='normal(0,1)',distC='uniform(-1,1)')}
for i,(name,vals) in enumerate(cases.items()):
 vals={'kind':'gemm',**vals,'seed':70817651+i,'time_limit_ms':10000,'category':'independent'}
 (d/(name+'.case')).write_text(''.join(f'{k}={v}\n' for k,v in vals.items()))
print('created',len(cases),'new independent inputs with official driver oracle',flush=True)
