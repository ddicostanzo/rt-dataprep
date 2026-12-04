"""A lock holder in its own process: a POSIX record lock never conflicts with the process that holds it, so a test cannot hold one itself."""
import contextlib
import subprocess
import sys

HOLDER = (
    'import fcntl, sys, time\n'
    'handle = open(sys.argv[1], "a")\n'
    'fcntl.lockf(handle, fcntl.LOCK_EX)\n'
    'print("locked", flush=True)\n'
    'time.sleep(600)\n'
)
PROBE = (
    'import fcntl, sys\n'
    'handle = open(sys.argv[1], "a")\n'
    'try:\n'
    '    fcntl.lockf(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
    'except OSError:\n'
    '    sys.exit(1)\n'
)


def start(path):
    """The holder process, once it has printed `locked`. Stop it with `stop`, in a finally."""
    holder = subprocess.Popen([sys.executable, '-c', HOLDER, str(path)], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == 'locked'
    except BaseException:
        stop(holder)
        raise
    return holder


def stop(holder):
    holder.terminate()
    holder.wait()
    holder.stdout.close()


@contextlib.contextmanager
def holding(path):
    holder = start(path)
    try:
        yield holder
    finally:
        stop(holder)


def is_free(path):
    """True when a separate process can take the lock on `path` now."""
    return subprocess.run([sys.executable, '-c', PROBE, str(path)]).returncode == 0
