#!/usr/bin/env python3
"""
pcap_commands_to_csv.py — Extract NAV_CONTROLLER_OUTPUT from pcap_onboard captures.

Reads the DroneBridge downlink frames of pcap_onboard captures, parses the
MAVLink payload (v1 and v2 framing), and writes one CSV per mission that holds
the NAV_CONTROLLER_OUTPUT messages on the same 4 Hz host-timestamp grid as the
existing telemetry CSVs. Only NAV_CONTROLLER_OUTPUT is extracted: it is the
only command type with a measurable contribution to prediction quality at patch
level (+0.10 R² on IMU and attitude, Vault Training/entwurf_mts_jepa_ac 17.8).

Clock alignment: the pcap timestamps are epoch time, the telemetry CSVs use
host_timestamp_ns = time.monotonic_ns() of the capture host. The per-mission
offset (epoch - monotonic) is taken from the network CSV of the same pcap
(pcap_to_csv.py output: timestamp_s and host_timestamp_ns per frame). The
RAW_IMU CSV is the grid reference; each grid tick holds the most recent
NAV_CONTROLLER_OUTPUT message at or before it (last-value hold).

Validity check: NAV_CONTROLLER_OUTPUT packets must pass the MAVLink X.25
checksum (CRC_EXTRA 183, computed from the message definition and confirmed on
captured packets); garbled packets with plausible-looking values otherwise
reach the data (e.g. wp_dist 65290, target_bearing -17360). Float fields with
|value| >= 1e6 or non-finite values are dropped as well.

Output columns (unprefixed; preprocessing.py adds the message-type prefix
as for the other telemetry CSVs):
  host_timestamp_ns, nav_roll, nav_pitch, alt_error, aspd_error,
  xtrack_error, nav_bearing, target_bearing, wp_dist

Usage:
    # single mission
    python3 data/pcap_commands_to_csv.py \\
        --pcap dataset/pcap_onboard/mission_40001.pcap \\
        --ref  dataset/telemetry_onboard/mission_40001_RAW_IMU.csv \\
        --net  dataset/network_onboard/mission_40001_network.csv \\
        --out  dataset/telemetry_onboard/mission_40001_NAV_CONTROLLER_OUTPUT.csv

    # batch over a manifest
    python3 data/pcap_commands_to_csv.py \\
        --manifest dataset/missions_manifest_ekf3_tr0.csv \\
        --pcap-dir  dataset/pcap_onboard \\
        --ref-dir   dataset/telemetry_onboard \\
        --net-dir   dataset/network_onboard \\
        --out-dir   dataset/telemetry_onboard \\
        [--workers N] [--skip-existing]
"""

import argparse
import csv
import struct
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# ---------------------------------------------------------------------------
# MAVLink framing (X.25 checksum checked for the extracted message types)
# ---------------------------------------------------------------------------

MAVLINK_V2_MAGIC = 0xFD
MAVLINK_V1_MAGIC = 0xFE
MSGID_NAV = 62  # NAV_CONTROLLER_OUTPUT
NAV_FMT = "<fffffhhH"  # nav_roll, nav_pitch, alt_error, aspd_error, xtrack_error,
                        # nav_bearing (int16), target_bearing (int16), wp_dist (uint16)
NAV_FIELDS = ["nav_roll", "nav_pitch", "alt_error", "aspd_error", "xtrack_error",
              "nav_bearing", "target_bearing", "wp_dist"]
FLOAT_LIMIT = 1e6  # frames with any |float| >= this are dropped (garbled payload)
CRC_EXTRA = {MSGID_NAV: 183}  # MAVLink CRC_EXTRA of the checked message types


def _x25(data: bytes, crc: int = 0xFFFF) -> int:
    for b in data:
        t = b ^ (crc & 0xFF)
        t = (t ^ (t << 4)) & 0xFF
        crc = ((crc >> 8) ^ (t << 8) ^ (t << 3) ^ (t >> 4)) & 0xFFFF
    return crc


def _crc_ok(buf: bytes, start: int, end: int, msgid: int) -> bool:
    """Checksum of the packet bytes buf[start:end] (after the magic byte, up to the end of the payload); True for
    message types without a known CRC_EXTRA (not checked)."""
    if msgid not in CRC_EXTRA:
        return True
    crc = _x25(bytes([CRC_EXTRA[msgid]]), _x25(bytes(buf[start:end])))
    return crc == (buf[end] | (buf[end + 1] << 8))


def _parse_mavlink_packets(buf: bytes) -> tuple[list, bytes]:
    """Parse MAVLink bytes (v1 and v2). Returns ([(msgid, payload, crc_ok), ...], remainder).

    The remainder is the trailing bytes that could not form a complete packet;
    prepend it to the next chunk for correct stream reassembly across DroneBridge
    frame boundaries (mirrors radio_content_lib.packets logic).
    """
    i, out = 0, []
    while i < len(buf):
        b = buf[i]
        if b == MAVLINK_V2_MAGIC and i + 10 <= len(buf):
            ln = buf[i + 1]
            inc = buf[i + 2]
            signed = bool(inc & 1)
            tot = 12 + ln + (13 if signed else 0)
            if i + tot > len(buf):
                break
            msgid = buf[i + 7] | (buf[i + 8] << 8) | (buf[i + 9] << 16)
            out.append((msgid, bytes(buf[i + 10: i + 10 + ln]), _crc_ok(buf, i + 1, i + 10 + ln, msgid)))
            i += tot
        elif b == MAVLINK_V1_MAGIC and i + 6 <= len(buf):
            ln = buf[i + 1]
            tot = 8 + ln
            if i + tot > len(buf):
                break
            msgid = buf[i + 5]
            out.append((msgid, bytes(buf[i + 6: i + 6 + ln]), _crc_ok(buf, i + 1, i + 6 + ln, msgid)))
            i += tot
        else:
            i += 1
    return out, buf[i:]


# ---------------------------------------------------------------------------
# DroneBridge / pcap helpers (mirrors pcap_to_csv.py internals)
# ---------------------------------------------------------------------------

def _read_pcap_frames(pcap_path: Path):
    """Yield (timestamp_s, frame_bytes, radiotap_len) from a pcap file."""
    sys.path.insert(0, str(Path(__file__).parent))
    import pcap_to_csv as P
    for ts, fb, ol in P.parse_pcap_frames(pcap_path):
        yield ts, fb, ol


def _extract_nav_from_pcap(pcap_path: Path):
    """Return list of (host_timestamp_s, nav_values) from a pcap_onboard file.

    Only downlink frames (direction=3) on the control port (port=1) carrying
    NAV_CONTROLLER_OUTPUT (msgid=62) are returned. Garbled frames are dropped.
    """
    sys.path.insert(0, str(Path(__file__).parent))
    import pcap_to_csv as P

    _extract_nav_from_pcap.crc_dropped = 0
    results = []
    rest = b""
    seen: dict[bytes, float] = {}  # dedup: wlan0 records each own frame twice

    for ts, fb, ol in P.parse_pcap_frames(pcap_path):
        d = P.extract_db_fields(fb, ol, True)
        if d is None or d["direction"] != 3 or d["port"] != 1:
            continue

        # Remove own-frame duplicates (wlan0 records transmitted frames twice)
        h = struct.unpack_from("<H", fb, 2)[0]
        body = fb[h:]
        seen = {k: t for k, t in seen.items() if ts - t < 0.05}
        if body in seen:
            del seen[body]
            continue
        seen[body] = ts

        payload_start = h + P.DB_HEADER_LEN
        payload_end = payload_start + d["payload_len"]
        chunk = fb[payload_start:payload_end]
        packets, rest = _parse_mavlink_packets(rest + chunk)

        for msgid, payload, crc_ok in packets:
            if msgid != MSGID_NAV:
                continue
            if not crc_ok:
                _extract_nav_from_pcap.crc_dropped += 1
                continue
            n = struct.calcsize(NAV_FMT)
            padded = bytes(payload[:n]).ljust(n, b"\x00")
            vals = struct.unpack(NAV_FMT, padded)
            # Drop garbled frames: any float field out of plausible range
            if any(isinstance(v, float) and not (abs(v) < FLOAT_LIMIT) for v in vals):
                continue
            results.append((ts, vals))

    return results


# ---------------------------------------------------------------------------
# Grid alignment and CSV writing
# ---------------------------------------------------------------------------

def _read_grid_timestamps(ref_csv: Path) -> list[int]:
    """Return host_timestamp_ns list from a telemetry CSV (the 4 Hz grid)."""
    with open(ref_csv, newline="") as f:
        return [int(r["host_timestamp_ns"]) for r in csv.DictReader(f)]


def _clock_offset_ns(net_csv: Path) -> int:
    """epoch - monotonic (ns) of the capture host, from the network CSV of the same pcap."""
    d = []
    with open(net_csv, newline="") as f:
        for r in csv.DictReader(f):
            sec, _, frac = r["timestamp_s"].partition(".")
            d.append(int(sec) * 10**9 + int((frac + "000000000")[:9]) - int(r["host_timestamp_ns"]))
    if not d:
        raise ValueError(f"empty network CSV {net_csv}")
    d.sort()
    if d[-1] - d[0] > 1_000_000:
        raise ValueError(f"clock offset not constant in {net_csv.name}: spread {d[-1] - d[0]} ns")
    return d[len(d) // 2]


def _align_to_grid(nav_msgs: list, grid_ns: list[int], offset_ns: int) -> list[tuple]:
    """Last-value hold: for each grid tick, use the most recent NAV message.
    Ticks before the first NAV message hold the first message."""
    if not nav_msgs or not grid_ns:
        return []
    # pcap epoch seconds -> host monotonic nanoseconds
    nav_ns = [(round(ts * 1e9) - offset_ns, vals) for ts, vals in nav_msgs]
    nav_ns.sort(key=lambda x: x[0])

    out = []
    j = 0  # pointer into nav_ns
    last_vals = nav_ns[0][1] if nav_ns else None

    for tick_ns in grid_ns:
        # Advance pointer to consume all NAV messages up to this tick
        while j < len(nav_ns) and nav_ns[j][0] <= tick_ns:
            last_vals = nav_ns[j][1]
            j += 1
        if last_vals is not None:
            out.append((tick_ns, last_vals))
        else:
            out.append((tick_ns, (0.0,) * len(NAV_FIELDS)))

    return out


def process_mission(pcap_path: Path, ref_csv: Path, out_csv: Path, net_csv: Path,
                    skip_existing: bool = False) -> str:
    if skip_existing and out_csv.exists():
        return f"skip {pcap_path.stem}"
    try:
        grid = _read_grid_timestamps(ref_csv)
        if not grid:
            return f"empty ref {pcap_path.stem}"
        nav_msgs = _extract_nav_from_pcap(pcap_path)
        if not nav_msgs:
            return f"no nav {pcap_path.stem}"
        offset = _clock_offset_ns(net_csv)
        first, last = round(nav_msgs[0][0] * 1e9) - offset, round(nav_msgs[-1][0] * 1e9) - offset
        if first > grid[-1] or last < grid[0]:
            return f"error {pcap_path.stem}: NAV time range does not overlap the telemetry grid"
        rows = _align_to_grid(nav_msgs, grid, offset)
        prefix = ""
        cols = ["host_timestamp_ns"] + [prefix + f for f in NAV_FIELDS]
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for ts_ns, vals in rows:
                w.writerow([ts_ns] + list(vals))
        return (f"ok {pcap_path.stem} ({len(rows)} rows, {len(nav_msgs)} msgs, "
                f"{_extract_nav_from_pcap.crc_dropped} dropped by checksum)")
    except Exception as e:
        return f"error {pcap_path.stem}: {e}"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pcap", type=Path, help="single pcap_onboard file")
    mode.add_argument("--manifest", type=Path, help="CSV manifest with mission_id column")
    ap.add_argument("--ref", type=Path, help="single RAW_IMU CSV (single-file mode)")
    ap.add_argument("--out", type=Path, help="output CSV (single-file mode)")
    ap.add_argument("--net", type=Path, help="network CSV of the same pcap (single-file mode, clock offset)")
    ap.add_argument("--pcap-dir", type=Path, help="pcap_onboard directory (batch mode)")
    ap.add_argument("--ref-dir", type=Path, help="telemetry_onboard directory (batch mode)")
    ap.add_argument("--out-dir", type=Path, help="output directory (batch mode)")
    ap.add_argument("--net-dir", type=Path, help="network_onboard directory (batch mode, clock offset)")
    ap.add_argument("--workers", type=int, default=4, help="parallel workers (batch)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip missions whose output CSV already exists")
    args = ap.parse_args()

    if args.pcap:
        if not args.ref or not args.out or not args.net:
            ap.error("--pcap requires --ref, --out and --net")
        result = process_mission(args.pcap, args.ref, args.out, args.net, args.skip_existing)
        print(result)
        return

    # Batch mode
    if not args.pcap_dir or not args.ref_dir or not args.out_dir or not args.net_dir:
        ap.error("--manifest requires --pcap-dir, --ref-dir, --out-dir and --net-dir")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.manifest, newline="") as f:
        missions = [r["mission_id"] for r in csv.DictReader(f)
                    if r.get("status", "") == "completed"]

    tasks = []
    for mid in missions:
        pcap = args.pcap_dir / f"{mid}.pcap"
        ref = args.ref_dir / f"{mid}_RAW_IMU.csv"
        out = args.out_dir / f"{mid}_NAV_CONTROLLER_OUTPUT.csv"
        net = args.net_dir / f"{mid}_network.csv"
        if pcap.exists() and ref.exists() and net.exists():
            tasks.append((pcap, ref, out, net))

    print(f"{len(tasks)} missions to process", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_mission, p, r, o, n, args.skip_existing): p
                for p, r, o, n in tasks}
        for fut in as_completed(futs):
            done += 1
            msg = fut.result()
            if done % 100 == 0 or "error" in msg or "no nav" in msg or not msg.endswith(" 0 dropped by checksum)"):
                print(f"[{done}/{len(tasks)}] {msg}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
