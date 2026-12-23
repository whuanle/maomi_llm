"""Record Windows CPU set layout and the machine load during the default scheduler run."""
import ctypes as c
import json, pathlib, time, psutil, platform, subprocess
from ctypes import wintypes as w
k=c.WinDLL('kernel32',use_last_error=True)
get=k.GetSystemCpuSetInformation
get.argtypes=[w.LPVOID,w.ULONG,c.POINTER(w.ULONG),w.HANDLE,w.ULONG]
n=w.ULONG()
get(None,0,c.byref(n),None,0)
buf=c.create_string_buffer(n.value)
if not get(buf,n,c.byref(n),None,0): raise c.WinError()
offset=0
sets=[]
while offset<n.value:
    size=int.from_bytes(buf.raw[offset:offset+4],'little')
    if size<20: raise ValueError(size)
    p=buf.raw[offset:offset+size]
    if not int.from_bytes(p[4:8],'little'):
        sets.append(dict(id=int.from_bytes(p[8:12],'little'),cpu=p[14],core=p[15],cache=p[16],efficiency=p[18]))
    offset+=size
samples=[]
for i in range(5):
    for proc in psutil.process_iter(['name','pid']):
        try:
            if proc.name().lower()=='dotnet.exe' and any('Runner.dll' in s for s in proc.cmdline()):
                samples.append(dict(time=time.time(),args=proc.cmdline(),affinity=proc.cpu_affinity(),
                    load=psutil.cpu_percent(1,percpu=True)))
        except (psutil.NoSuchProcess,psutil.AccessDenied): pass
out=pathlib.Path('artifacts/ocr-cpu')
(out/'topology.json').write_text(json.dumps(dict(os=platform.platform(),cpu=platform.processor(),
    cores=psutil.cpu_count(logical=False),threads=psutil.cpu_count(),sets=sets,samples=samples),indent=1))
(out/'dotnet.txt').write_bytes(subprocess.check_output(['dotnet','--info']))
