"""単独実行中のCPUとMac全体のGPU使用率を記録する。"""

import ctypes
from functools import lru_cache
import os
import re
from statistics import mean
import subprocess
from threading import Event, Thread
from time import perf_counter, time

import psutil


def cpu_usage(samples, cores):
    intervals = [(after_time - before_time, after_cpu - before_cpu)
                 for (before_time, before_cpu), (after_time, after_cpu) in zip(samples, samples[1:])
                 if after_time > before_time]
    if not intervals:
        return None, None
    wall, cpu = map(sum, zip(*intervals))
    return (100 * cpu / (cores * wall),
            max(100 * usage / (cores * span) for span, usage in intervals))


def gpu_utilization(ioreg_output):
    value = re.search(r'"Device Utilization %"\s*=\s*(\d+)', ioreg_output)
    return int(value[1]) if value else None


def read_gpu():
    try:
        result = subprocess.run(["/usr/sbin/ioreg", "-r", "-c", "IOAccelerator", "-d", "1", "-w", "0"],
                                capture_output=True, text=True, timeout=0.5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return gpu_utilization(result.stdout)


def gpu_driver_reader(device):
    if device == "cpu":
        return lambda: 0
    if device == "mps":
        from torch import mps

        return mps.driver_allocated_memory
    if device == "metal":
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        mtl_device = metal.MTLCreateSystemDefaultDevice()
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        objc.sel_registerName.argtypes = (ctypes.c_char_p,)
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.objc_msgSend.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
        objc.objc_msgSend.restype = ctypes.c_size_t
        selector = objc.sel_registerName(b"currentAllocatedSize")
        if mtl_device:
            return lambda: objc.objc_msgSend(mtl_device, selector)
    return None


class RUsage(ctypes.Structure):
    # Darwin sys/resource.h の rusage_info_v0。
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64) for name in (
            "user_time", "system_time", "idle_wkups", "interrupt_wkups", "pageins",
            "wired_size", "resident_size", "phys_footprint", "start", "exit",
        )
    ]


@lru_cache(maxsize=1)
def footprint_reader():
    read = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True).proc_pid_rusage
    read.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.POINTER(RUsage))
    read.restype = ctypes.c_int
    return read


def physical_footprint(pid):
    usage = RUsage()
    if footprint_reader()(pid, 0, ctypes.byref(usage)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage")
    return usage.phys_footprint


class Activity:
    def __init__(self, pid=None, gpu_bytes=None, related_process=None):
        self.process = psutil.Process(pid or os.getpid())
        self.gpu_reader = gpu_bytes
        self.related_process = related_process
        self.helper_samples = []
        self.last_cpu = {}
        self.total_cpu = 0.0
        self.wall_to_perf = perf_counter() - time()
        self.cpu_samples, self.gpu_samples, self.memory_samples = [], [], []
        self.next_gpu = 0.0
        self.stop = Event()
        self.thread = Thread(target=self.poll, daemon=True)

    def sample(self):
        now = perf_counter()
        try:
            processes = [self.process, *self.process.children(recursive=True)]
        except psutil.Error:
            processes = []
        helper = self.related_process() if self.related_process else None
        if helper and not any(process.pid == helper.pid for process in processes):
            processes.append(helper)
            try:
                self.helper_samples.append((now, physical_footprint(helper.pid)))
            except OSError:
                pass
        current = {}
        for process in processes:
            try:
                times = process.cpu_times()
                current[process.pid] = times.user + times.system
            except psutil.Error:
                continue
        if self.cpu_samples:
            self.total_cpu += sum(max(0.0, value - self.last_cpu.get(pid, 0.0)) for pid, value in current.items())
        self.last_cpu = current
        self.cpu_samples.append((now, self.total_cpu))
        if self.gpu_reader:
            memory = self.gpu_reader()
            if memory is not None:
                self.memory_samples.append(int(memory))
        if now >= self.next_gpu:
            utilization = read_gpu()
            if utilization is not None:
                self.gpu_samples.append((now, utilization))
            self.next_gpu = now + 1

    def poll(self):
        while not self.stop.wait(0.25):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        if perf_counter() - self.cpu_samples[-1][0] >= 0.10:
            self.sample()

    def metrics(self, since_wall=None):
        begin = -float("inf") if since_wall is None else since_wall + self.wall_to_perf
        samples = [sample for sample in self.cpu_samples if sample[0] >= begin]
        utilization = [value for timestamp, value in self.gpu_samples if timestamp >= begin]
        avg, peak = cpu_usage(samples, psutil.cpu_count(logical=True))
        return {
            "cpu_avg_percent": avg, "cpu_peak_percent": peak,
            "cpu_activity_s": samples[-1][0] - samples[0][0] if samples else 0,
            "gpu_util_avg_percent": mean(utilization) if utilization else None,
            "gpu_util_peak_percent": max(utilization) if utilization else None,
            "gpu_util_samples": len(utilization),
            "gpu_peak_bytes": max(self.memory_samples) if self.memory_samples else None,
            "helper_observed": any(timestamp >= begin for timestamp, _ in self.helper_samples),
            "helper_peak_bytes": max((value for _, value in self.helper_samples), default=None),
        }
