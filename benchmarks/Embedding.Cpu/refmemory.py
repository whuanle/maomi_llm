"""Windows working set in bytes. The high-water mark spans the life of the process."""
import ctypes as c
def working_set():
    class Counters(c.Structure):
        _fields_=[('cb',c.c_uint32),('faults',c.c_uint32),('peak',c.c_size_t),('rss',c.c_size_t),('other',c.c_size_t*6)]
    buf=Counters()
    if not c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1),c.byref(buf),c.sizeof(buf)):raise c.WinError()
    return buf.rss,buf.peak
