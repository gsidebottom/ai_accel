"""ctypes binding of build/libioenergy.dylib (ioenergy.c): the component energy estimates of IOReport and the
measured system power telemetry of an Apple silicon Mac, read without root.

    m = Meter()
    e0 = m.read(); work(); e1 = m.read()      # joules of MAIN's channels, as a numpy vector
    print(dict(zip(m.MAIN, e1 - e0)))

    sw, per, cw, calls = minutes(m, work, 3)  # measured watts of work() repeated for three published minutes

Build the library first: `make -C energy`."""
import ctypes
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class Meter:
    # CPU Energy, GPU Energy: the processor cores and the GPU; DRAM, AMCC, DCS: the memory, its controller and its
    # interface (the energy of memory traffic)
    MAIN = ("CPU Energy", "GPU Energy", "DRAM", "AMCC", "DCS")
    SHORT = ("CPU", "GPU", "DRAM", "AMCC", "DCS")

    def __init__(self, lib=os.path.join(HERE, "build", "libioenergy.dylib")):
        self.lib = ctypes.CDLL(lib)
        self.lib.ioenergy_name.restype = ctypes.c_char_p
        n = self.lib.ioenergy_open(0)
        if n < 0:
            raise RuntimeError(f"ioenergy_open failed ({n})")
        self.names = [self.lib.ioenergy_name(i).decode() for i in range(n)]
        self.idx = [self.names.index(c) for c in self.MAIN]
        self.buf = (ctypes.c_double * n)()
        self.sysbuf = (ctypes.c_double * 3)()

    def read(self):
        """cumulative joules of MAIN's channels (estimates of the chip's power model)"""
        if self.lib.ioenergy_read(self.buf) < 0:
            raise RuntimeError("ioenergy_read failed")
        return np.array([self.buf[i] for i in self.idx])

    def system(self):
        """(cumulative joules into the machine, number of one-second samples in it, last sample in watts):
        measured; the registry publishes new samples about once a minute"""
        if self.lib.ioenergy_system(self.sysbuf) < 0:
            raise RuntimeError("ioenergy_system failed")
        return tuple(self.sysbuf)


def minutes(meter, work, n):
    """The measured power of a repeated piece of work.  Calls work() back to back until n publications of the
    system telemetry follow the first one seen (a publication carries about 60 one-second samples).  Returns
    (system watts: the mean of the samples between the first and the last publication; the watts of each
    publication; component watts as a vector, between the two detections; the seconds of every call after the
    first detection).  The component estimates can misjudge a program (README.md): the system watts decide."""
    last, first, per, calls = meter.system(), None, [], []
    while len(per) < n:
        t = time.perf_counter()
        work()
        now = time.perf_counter()
        if first is not None:
            calls.append(now - t)
        cur = meter.system()
        if cur[1] != last[1]:
            comp = meter.read()
            if first is None:
                first = (cur, now, comp)
            else:
                per.append((cur[0] - last[0]) / (cur[1] - last[1]))
            last = cur
    return (cur[0] - first[0][0]) / (cur[1] - first[0][1]), per, (comp - first[2]) / (now - first[1]), calls
