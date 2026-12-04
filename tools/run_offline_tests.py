"""Discover the full unittest suite with no real secrets, network, or private data.

Private historical-data integration tests are explicitly skipped by the read guard;
all public fixture tests run. No provider runner or training job is launched here.
"""
import os
# Read only non-secret OS settings; never copy/inspect the ambient credential mapping.
os.environ={k:os.environ[k] for k in ('SystemRoot','PATH','TEMP','TMP','USERPROFILE','COMSPEC','PATHEXT','LOCALAPPDATA') if k in os.environ}
import sys
import json
import unittest
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/openrouter-model-pilot-offline'
OUT.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
blocked=[]
protected=[ROOT/'private-data',ROOT/'local-config',ROOT/'configs',ROOT.parent/'data',ROOT.parent/'artifacts']
protected.extend(p.resolve() for p in (ROOT/'artifacts').iterdir() if p.is_dir() and p.resolve()!=OUT.resolve())

def guard(event,args):
    if event in ('socket.connect','socket.getaddrinfo'):
        raise PermissionError('Network prohibited during offline tests')
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    path=Path(os.fsdecode(args[0])).resolve();mode=args[1]
    reading=(mode is None and not args[2]&os.O_WRONLY) or (isinstance(mode,str) and ('r' in mode or '+' in mode))
    if reading and (any(path.is_relative_to(p.resolve()) for p in protected) or
        (path.is_relative_to(ROOT) and path.name=='.env')):
        blocked.append(str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else 'external_private_source')
        raise unittest.SkipTest('Private historical/credential data prohibited in offline test run')
sys.addaudithook(guard)
native_popen=subprocess.Popen
class SafePopen(native_popen):
    def __init__(self,*args,**kwargs):
        if kwargs.get('env') is None:kwargs['env']=dict(os.environ)
        super().__init__(*args,**kwargs)
subprocess.Popen=SafePopen

suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
with (OUT/'tests.log').open('w',encoding='utf-8') as log:
    result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
summary=dict(status='passed' if result.wasSuccessful() else 'failed',tests_run=result.testsRun,
    failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
    skipped_tests=[{'test':t.id(),'reason':reason} for t,reason in result.skipped],
    failed_tests=[t.id() for t,_ in result.failures+result.errors],private_reads_blocked=len(blocked),
    real_api_calls=0,credential_source='only artificial fixtures; process environment allowlisted before discovery')
(OUT/'results.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k!='skipped_tests'},indent=2))
raise SystemExit(0 if result.wasSuccessful() else 1)
