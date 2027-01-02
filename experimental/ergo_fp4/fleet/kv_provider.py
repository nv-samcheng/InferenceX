"""Hold one DRAM segment of the shared Mooncake KV store on a serving host.

Usage: kv_provider.py IP MASTER GIB PROTOCOL DEVICES READY_FILE
"""
import sys
import time
from pathlib import Path

from mooncake.store import MooncakeDistributedStore

ip, master, gib, protocol, devices, ready = sys.argv[1:7]
store = MooncakeDistributedStore()
status = store.setup(ip, "P2PHANDSHAKE", int(float(gib) * (1 << 30)), 16 << 20, protocol, devices, master)
print("setup", status, flush=True)
if status:
    sys.exit(3)
Path(ready).touch()
while True:
    time.sleep(3600)
