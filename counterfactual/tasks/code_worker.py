"""HumanEval test worker. Invoked by the task adapter via Python -I -S."""
import collections, collections.abc, copy, datetime, decimal, fractions, functools
import heapq, itertools, math, operator, random, re, statistics, string, typing
import array, bisect, cmath, enum, hashlib, json, resource, sys, os, ctypes

source = sys.stdin.read()
random.seed(0)
resource.setrlimit(resource.RLIMIT_CPU, (3, 4))
resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
lib = ctypes.CDLL("libseccomp.so.2")
lib.seccomp_init.restype = ctypes.c_void_p
ctx = ctypes.c_void_p(lib.seccomp_init(0x00050001))  # EPERM by default
if not ctx:
    raise RuntimeError("seccomp_init")
for syscall in "exit exit_group brk mmap munmap mremap madvise clock_gettime gettimeofday futex rt_sigreturn".split():
    nr = lib.seccomp_syscall_resolve_name(syscall.encode())
    if nr < 0 or lib.seccomp_rule_add(ctx, 0x7fff0000, nr, 0):
        raise RuntimeError(syscall)
if lib.seccomp_load(ctx):
    raise RuntimeError("seccomp_load")
try:
    exec(compile(source, "<candidate>", "exec"), {"__name__":"__main__"})
except BaseException:
    os._exit(1)
os._exit(0)
