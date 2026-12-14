"""Fail-closed Windows private-commit Job + one allowed CPU launcher (Python stdlib)."""
import argparse, ctypes as C, ctypes.wintypes as W, json, os, pathlib, subprocess, sys, time
from datetime import datetime, timezone

CAP = 256 * 1024 * 1024
SIZE = C.c_size_t
class BASIC(C.Structure):
    _fields_ = [('PerProcessUserTimeLimit',C.c_longlong),('PerJobUserTimeLimit',C.c_longlong),('LimitFlags',W.DWORD),('MinimumWorkingSetSize',SIZE),('MaximumWorkingSetSize',SIZE),('ActiveProcessLimit',W.DWORD),('Affinity',SIZE),('PriorityClass',W.DWORD),('SchedulingClass',W.DWORD)]
class IO(C.Structure):
    _fields_=[(n,C.c_ulonglong) for n in ['ReadOperationCount','WriteOperationCount','OtherOperationCount','ReadTransferCount','WriteTransferCount','OtherTransferCount']]
class EXT(C.Structure):
    _fields_=[('BasicLimitInformation',BASIC),('IoInfo',IO),('ProcessMemoryLimit',SIZE),('JobMemoryLimit',SIZE),('PeakProcessMemoryUsed',SIZE),('PeakJobMemoryUsed',SIZE)]
class STARTUP(C.Structure):
    _fields_=[('cb',W.DWORD),('lpReserved',W.LPWSTR),('lpDesktop',W.LPWSTR),('lpTitle',W.LPWSTR),('dwX',W.DWORD),('dwY',W.DWORD),('dwXSize',W.DWORD),('dwYSize',W.DWORD),('dwXCountChars',W.DWORD),('dwYCountChars',W.DWORD),('dwFillAttribute',W.DWORD),('dwFlags',W.DWORD),('wShowWindow',W.WORD),('cbReserved2',W.WORD),('lpReserved2',C.POINTER(C.c_byte)),('hStdInput',W.HANDLE),('hStdOutput',W.HANDLE),('hStdError',W.HANDLE)]
class PROCESS(C.Structure):
    _fields_=[('hProcess',W.HANDLE),('hThread',W.HANDLE),('dwProcessId',W.DWORD),('dwThreadId',W.DWORD)]
class MEMORY(C.Structure):
    _fields_=[('cb',W.DWORD),('PageFaultCount',W.DWORD)]+[(n,SIZE) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage','PrivateUsage']]

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--stdout',required=True);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
    command=a.command[1:] if a.command[:1]==['--'] else a.command
    if os.name!='nt' or not command: p.error('Windows and a command are required')
    k=C.WinDLL('kernel32',use_last_error=True);ps=C.WinDLL('psapi',use_last_error=True)
    signatures={'CreateJobObjectW':([C.c_void_p,W.LPCWSTR],W.HANDLE),'GetCurrentProcess':([],W.HANDLE),'GetProcessAffinityMask':([W.HANDLE,C.POINTER(SIZE),C.POINTER(SIZE)],W.BOOL),'SetInformationJobObject':([W.HANDLE,C.c_int,C.c_void_p,W.DWORD],W.BOOL),'QueryInformationJobObject':([W.HANDLE,C.c_int,C.c_void_p,W.DWORD,C.c_void_p],W.BOOL),'CreateProcessW':([W.LPCWSTR,W.LPWSTR,C.c_void_p,C.c_void_p,W.BOOL,W.DWORD,C.c_void_p,W.LPCWSTR,C.POINTER(STARTUP),C.POINTER(PROCESS)],W.BOOL),'AssignProcessToJobObject':([W.HANDLE,W.HANDLE],W.BOOL),'ResumeThread':([W.HANDLE],W.DWORD),'WaitForSingleObject':([W.HANDLE,W.DWORD],W.DWORD),'GetExitCodeProcess':([W.HANDLE,C.POINTER(W.DWORD)],W.BOOL),'CloseHandle':([W.HANDLE],W.BOOL),'TerminateProcess':([W.HANDLE,W.UINT],W.BOOL),'SetHandleInformation':([W.HANDLE,W.DWORD,W.DWORD],W.BOOL),'GetProcessHandleCount':([W.HANDLE,C.POINTER(W.DWORD)],W.BOOL)}
    for name,(args,result) in signatures.items():f=getattr(k,name);f.argtypes=args;f.restype=result
    ps.GetProcessMemoryInfo.argtypes=[W.HANDLE,C.POINTER(MEMORY),W.DWORD];ps.GetProcessMemoryInfo.restype=W.BOOL
    def check(ok):
        if not ok:raise C.WinError(C.get_last_error())
    out=pathlib.Path(a.output).open('x',encoding='utf-8');process=PROCESS();job=None;resumed=False
    def emit(event,**fields):out.write(json.dumps(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),**fields))+'\n');out.flush()
    try:
        allowed=SIZE();system=SIZE();check(k.GetProcessAffinityMask(k.GetCurrentProcess(),C.byref(allowed),C.byref(system)))
        affinity=allowed.value & -allowed.value
        if not affinity:raise RuntimeError('No allowed CPU')
        job=k.CreateJobObjectW(None,None);check(job)
        limits=EXT();limits.BasicLimitInformation.LimitFlags=0x100|0x10|0x2000;limits.BasicLimitInformation.Affinity=affinity;limits.ProcessMemoryLimit=CAP
        check(k.SetInformationJobObject(job,9,C.byref(limits),C.sizeof(limits)))
        queried=EXT();check(k.QueryInformationJobObject(job,9,C.byref(queried),C.sizeof(queried),None))
        if queried.ProcessMemoryLimit!=CAP or queried.BasicLimitInformation.Affinity!=affinity or queried.BasicLimitInformation.LimitFlags!=limits.BasicLimitInformation.LimitFlags:raise RuntimeError('Job gate readback mismatch')
        import msvcrt
        with open(a.stdout,'xb',buffering=0) as stream,open(os.devnull,'rb') as null:
            std=msvcrt.get_osfhandle(stream.fileno());inp=msvcrt.get_osfhandle(null.fileno())
            check(k.SetHandleInformation(std,1,1));check(k.SetHandleInformation(inp,1,1))
            startup=STARTUP();startup.cb=C.sizeof(startup);startup.dwFlags=0x100;startup.hStdInput=inp;startup.hStdOutput=std;startup.hStdError=std
            check(k.CreateProcessW(None,C.create_unicode_buffer(subprocess.list2cmdline(command)),None,None,True,0x4|0x08000000,None,None,C.byref(startup),C.byref(process)))
            check(k.AssignProcessToJobObject(job,process.hProcess))
            actual=SIZE();actualsystem=SIZE();check(k.GetProcessAffinityMask(process.hProcess,C.byref(actual),C.byref(actualsystem)))
            if actual.value!=affinity:raise RuntimeError('Suspended child affinity mismatch')
            emit('gate_verified_before_resume',pid=process.dwProcessId,command=command,private_commit_cap=CAP,limit_flags=queried.BasicLimitInformation.LimitFlags,allowed_mask=allowed.value,affinity_mask=actual.value,affinity_cpus=actual.value.bit_count(),rss_cap=False)
            if k.ResumeThread(process.hThread)==0xffffffff:raise C.WinError(C.get_last_error())
            resumed=True;begin=time.monotonic();next_sample=0
            while True:
                elapsed=time.monotonic()-begin
                if elapsed>=next_sample:
                    memory=MEMORY();memory.cb=C.sizeof(memory)
                    if not ps.GetProcessMemoryInfo(process.hProcess,C.byref(memory),C.sizeof(memory)):
                        if k.WaitForSingleObject(process.hProcess,0)==0:
                            emit('process_exited_at_sample',pid=process.dwProcessId,elapsed_seconds=elapsed)
                            break
                        raise C.WinError(C.get_last_error())
                    check(k.GetProcessAffinityMask(process.hProcess,C.byref(actual),C.byref(actualsystem)))
                    if actual.value!=affinity:raise RuntimeError('Running child affinity drift')
                    emit('process_sample',pid=process.dwProcessId,elapsed_seconds=elapsed,private_bytes=memory.PrivateUsage,working_set=memory.WorkingSetSize,peak_working_set=memory.PeakWorkingSetSize,peak_private_commit=memory.PeakPagefileUsage,affinity_mask=actual.value)
                    next_sample+=60
                wait=k.WaitForSingleObject(process.hProcess,1000)
                if wait==0:break
                if wait!=258:raise RuntimeError('Wait failed')
            exitcode=W.DWORD();check(k.GetExitCodeProcess(process.hProcess,C.byref(exitcode)))
            check(k.QueryInformationJobObject(job,9,C.byref(queried),C.sizeof(queried),None))
            emit('final',pid=process.dwProcessId,elapsed_seconds=time.monotonic()-begin,exit_code=exitcode.value,private_commit_cap=queried.ProcessMemoryLimit,affinity_mask=queried.BasicLimitInformation.Affinity,job_peak_process_private_commit=queried.PeakProcessMemoryUsed,job_peak_private_commit=queried.PeakJobMemoryUsed)
            return exitcode.value
    except BaseException as error:
        emit('launcher_failure',error=repr(error),resumed=resumed)
        if process.hProcess:k.TerminateProcess(process.hProcess,125)
        raise
    finally:
        for handle in [process.hThread,process.hProcess,job]:
            if handle:k.CloseHandle(handle)
        out.close()
if __name__=='__main__':sys.exit(main())
