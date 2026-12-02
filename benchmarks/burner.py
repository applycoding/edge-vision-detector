"""Single-thread integer-math CPU burner (stand-in for stress-ng --cpu 1). Author: Arpan Bom.
Runs until killed or until --max-s elapses. No affinity is set."""
import sys, time
max_s = float(sys.argv[1]) if len(sys.argv) > 1 else 7200.0
t_end = time.monotonic() + max_s
x = 1
while time.monotonic() < t_end:
    for i in range(200000):
        x = (x * 1103515245 + 12345 + i) & 0xFFFFFFFF
