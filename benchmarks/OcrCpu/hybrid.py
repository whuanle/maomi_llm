"""Verify thread choices without setting affinity globally on the host."""
import json, psutil
from run import run,A
topo=json.loads((A/'topology.json').read_text())['sets']
fast=max(x['efficiency'] for x in topo)
cores=[x['cpu'] for x in topo if x['efficiency']==fast]
slow=[x['cpu'] for x in topo if x['efficiency']!=fast]
physical=sorted({x['core']:x['cpu'] for x in reversed(topo) if x['efficiency']==fast}.values())
all_cpus=psutil.Process().cpu_affinity()
for r in range(3):
    for key,cpus,w in [('pcore',physical,len(physical)),('smt',cores,len(cores)),('p',physical[:1],1),
                       ('e',slow[:1],1),('any',all_cpus,1)]:
        if not cpus: continue
        run('scheduler/'+key,'crop','compact',w,1,r,'tune',cpus)
    for key,cpus in [('pcore',physical),('smt',cores)]:
        run('hybrid', 'crop','compact',len(cpus),1,r,'test',cpus)

