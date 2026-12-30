#!/usr/bin/env python3
"""
link_loss.py — frame loss on the DroneBridge radio link of one mission.

Puts `tc netem` on the sending interfaces of the vehicle and the ground
station: independent loss per frame, plus outages in which both directions
lose every frame. Outage durations are exponential (mean 1 s) and capped; the
cap keeps the heartbeat gap below the 5 s GCS failsafe. The attacker's
interface is not touched. Every outage is written to --log.

Started and stopped (SIGTERM) by the orchestrator; needs iproute2 and
CAP_NET_ADMIN.
"""

import argparse
import math
import random
import signal
import subprocess
import sys
import time

OUTAGE_MEAN_S = 1.0


def tc(lines: list, force: bool = False):
    subprocess.run(["tc"] + (["-force"] if force else []) + ["-batch", "-"],
                   input="\n".join(lines) + "\n", text=True, check=not force,
                   stderr=subprocess.DEVNULL if force else None)


def main():
    parser = argparse.ArgumentParser(description="Frame loss on the radio link")
    parser.add_argument("--interfaces", required=True, help="comma separated")
    parser.add_argument("--iid-pct", type=float, required=True)
    parser.add_argument("--outage-pct", type=float, required=True,
                        help="share of time in outage")
    parser.add_argument("--cap-s", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--log", required=True)
    args = parser.parse_args()
    ifaces = args.interfaces.split(",")
    rng = random.Random(args.seed)
    log = open(args.log, "w", buffering=1)
    log.write("time,event,value\n")

    def set_loss(op: str, pct: float):
        tc([f"qdisc {op} dev {i} root netem loss {pct}%" for i in ifaces])

    def stop(*_):
        tc([f"qdisc del dev {i} root" for i in ifaces], force=True)
        log.write(f"{time.time():.3f},stop,\n")
        sys.exit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    set_loss("replace", args.iid_pct)
    log.write(f"{time.time():.3f},start,{args.iid_pct}\n")

    share = args.outage_pct / 100
    if share <= 0:
        while True:
            time.sleep(1)
    # mean of an exponential duration capped at cap_s
    mean = OUTAGE_MEAN_S * (1 - math.exp(-args.cap_s / OUTAGE_MEAN_S))
    while True:
        time.sleep(rng.expovariate(share / (mean * (1 - share))))
        duration = min(rng.expovariate(1 / OUTAGE_MEAN_S), args.cap_s)
        start = time.time()
        set_loss("change", 100)
        time.sleep(max(0.0, start + duration - time.time()))
        set_loss("change", args.iid_pct)
        log.write(f"{start:.3f},outage,{time.time() - start:.3f}\n")


if __name__ == "__main__":
    main()
