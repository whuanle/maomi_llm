"""Development-only Windows console/pipe test; run in a terminal (ConPTY is sufficient).

python tests/cli_signal_test.py --cli <JIT dll or NativeAOT exe>
Only the child process group receives CTRL_BREAK_EVENT. The server writes one event,
keeps its pipe open, and proves cancellation unblocks an outstanding asynchronous read.
"""
import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import signal
import subprocess
import threading
import uuid

parser = argparse.ArgumentParser()
parser.add_argument('--cli', required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parent.parent
cli = Path(args.cli).resolve()
kernel = ctypes.WinDLL('kernel32', use_last_error=True)
kernel.CreateNamedPipeW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
    wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID]
kernel.CreateNamedPipeW.restype = wintypes.HANDLE
kernel.ConnectNamedPipe.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
kernel.WriteFile.argtypes = [wintypes.HANDLE, wintypes.LPCVOID, wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
kernel.DisconnectNamedPipe.argtypes = [wintypes.HANDLE]
kernel.CloseHandle.argtypes = [wintypes.HANDLE]
pipe = r'\\.\pipe\maomi-cli-test-' + uuid.uuid4().hex
handle = kernel.CreateNamedPipeW(pipe, 2, 0, 1, 4096, 4096, 0, None)
if handle == wintypes.HANDLE(-1).value:
    raise ctypes.WinError(ctypes.get_last_error())
errors = []
def server():
    try:
        if not kernel.ConnectNamedPipe(handle, None) and ctypes.get_last_error() != 535:
            raise ctypes.WinError(ctypes.get_last_error())
        event = json.dumps({'features': [0]*16, 'name': 'abc'}).encode() + b'\n'
        written = wintypes.DWORD()
        if not kernel.WriteFile(handle, event, len(event), ctypes.byref(written), None):
            raise ctypes.WinError(ctypes.get_last_error())
    except Exception as error:
        errors.append(str(error))
thread = threading.Thread(target=server, daemon=True)
thread.start()
command = (['dotnet', str(cli)] if cli.suffix == '.dll' else [str(cli)]) + [
    'run-jev', str(root/'tests/fixtures/jev/maomi-jev-reference.gguf'), '--events', pipe]
child = None
try:
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP, text=True, encoding='utf-8')
    received = []
    ready = threading.Event()
    def read_first():
        received.append(child.stdout.readline())
        ready.set()
    threading.Thread(target=read_first, daemon=True).start()
    if not ready.wait(15) or not received[0]:
        raise RuntimeError('No first committed event: ' + str(errors))
    first = json.loads(received[0])
    assert len(first['scores']) == 4
    assert child.poll() is None, 'Child did not block waiting for next event'
    child.send_signal(signal.CTRL_BREAK_EVENT)
    remaining, stderr = child.communicate(timeout=15)
    assert child.returncode == 5, (child.returncode, stderr)
    assert not remaining, remaining
    assert json.loads(stderr)['code'] == 'Cancelled', stderr
    assert not errors, errors
    print(f'PASS real CTRL_BREAK_EVENT: child exit=5; committed lines=1; blocked pipe read cancelled; {cli}')
finally:
    if child is not None and child.poll() is None:
        child.kill()
        child.wait()
    kernel.DisconnectNamedPipe(handle)
    kernel.CloseHandle(handle)
    thread.join(timeout=2)
