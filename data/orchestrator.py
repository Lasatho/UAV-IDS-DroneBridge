#!/usr/bin/env python3
"""
orchestrator.py — Automated dataset generation.

Coordinates tcpdump, telemetry_logger, and ArduPilot SITL to generate
labeled dataset runs. Each run produces:
  - data/pcap/<mission_id>.pcap
  - data/telemetry/<mission_id>_<MSG_TYPE>.csv
  - data/phase_labels/<mission_id>.json
  - data/wind/<mission_id>_wind.csv (commanded wind series)

Usage:
    python3 orchestrator.py --manifest ./dataset/missions_manifest.csv --output ./dataset
"""

import argparse
import json
import logging
import signal
import subprocess
import time
import csv
import os
from pathlib import Path
from datetime import datetime
import math
import random
import re
import threading

from pymavlink import mavutil

from wind_model import WindModel
from split_manifest import estimate_s, OVERHEAD_S

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Push notifications via ntfy.sh (optional)
# Set env var NTFY_TOPIC to enable. Install ntfy app on phone,
# subscribe to the same topic.
# ---------------------------------------------------------------------------
NTFY_TOPIC = os.environ.get("NTFY_TOPIC")

# Attack runs keep recording this long after the attack has ended, even if
# the vehicle disarmed (landed, crashed, terminated) during the attack: the
# post-attack phase is part of the attack sample. 30 s covers a LAND descent
# from 15 m and holds at least one full 16 s window (64 samples at 4 Hz).
ATTACK_POST_WINDOW_S = 30.0

# Gazebo model and its spawn pose from the world SDF (iris_runway.sdf:
# <pose degrees="true">0 0 0.195 0 0 90</pose>); yaw 90 deg as quaternion.
GZ_WORLD = "iris_runway"
GZ_MODEL = "iris_with_gimbal"
GZ_SPAWN_POSE = ("position: {x: 0, y: 0, z: 0.195}, "
                 "orientation: {x: 0, y: 0, z: 0.7071068, w: 0.7071068}")

# Wind: the orchestrator publishes a time-varying mean wind vector
# (wind_model.py) at WIND_RATE_HZ during the flight and zero wind before and
# after it. The WindEffects low-pass (time_for_rise in the world SDF) is set
# to one update period so the published series reaches the model unchanged.
WIND_TOPIC = f"/world/{GZ_WORLD}/wind"
WIND_RATE_HZ = 4.0

# A normal flight that crashes (ArduCopter "Crash: Disarming", e.g. tipped
# over by a gust at touchdown) is no benign data, and with the fixed wind seed
# every retry crashes the same way. It is flown once more with the seed
# offset by WIND_RESEED_OFFSET; the crashed run is moved to CRASHED_RUNS_DIR.
WIND_RESEED_OFFSET = 100000
CRASHED_RUNS_DIR = "_crashed_runs"

# Gazebo degrades over hours; it shows first in the ground phase before
# takeoff (sim time runs at a fraction of wall time, telemetry gaps, no GPS
# fix), long before the watchdog's 2-min RTF samples see it. The ground phase
# is timed (vehicle sim clock vs. wall clock); below GROUND_RTF_MIN the run is
# aborted before arming, moved to DEGRADED_RUNS_DIR, a gazebo restart is
# requested via the pause flag and the mission is flown once more.
# Healthy ground phases measure 0.81-0.88 (HP) and 0.92-0.99 (TR); at the
# onset of a degradation runs passed 0.6 with 0.61/0.70 and lost GPS fix.
# Short windows (~2.7 s, first mission after a gazebo restart) read lower on
# HP (0.79-0.83) and are not judged; a degraded ground phase stretches the
# window anyway (all degradations so far >= 8 s).
GROUND_RTF_MIN = 0.75
GROUND_RTF_MIN_WALL_S = 4.0
DEGRADED_RUNS_DIR = "_degraded_runs"


class SimDegraded(RuntimeError):
    pass

# Between missions the orchestrator holds while this flag exists, so the
# watchdog can restart gazebo+ardupilot without hitting a pose reset or SITL
# reboot. After the flag is removed the SITL is rebooted again.
PAUSE_FLAG = ".pause_orchestrator"

# WORKAROUND (2026-10-08): with Gazebo wind the landed model keeps being
# pushed, ArduCopter's land detector never triggers and the vehicle stays
# armed on the ground until the mission timeout.
# The orchestrator treats the vehicle as landed after LANDED_HOLD_S of
# relative altitude < LANDED_ALT_M and near-zero velocity (after having been
# above AIRBORNE_ALT_M), force-disarms it and marks this in the label.
LANDED_ALT_M = 0.5
LANDED_VH_MS = 0.3
LANDED_VZ_MS = 0.2
LANDED_HOLD_S = 10.0
AIRBORNE_ALT_M = 5.0

# A model that tips over on touchdown in LAND (yaw spin from 100 m, Befund
# 35) lies on its back with the motors running, slides faster than
# LANDED_VH_MS and ArduCopter's crash check does not fire: it stayed armed
# until the mission timeout (8 missions, ~450 s of a vehicle on its back).
# The orchestrator force-disarms after FLIPPED_HOLD_S of relative altitude
# < LANDED_ALT_M with RAW_IMU zacc above FLIPPED_ZACC_MIN (tilt > 90 deg).
FLIPPED_ZACC_MIN = 0
FLIPPED_HOLD_S = 3.0

# Normal-run timeout per mission: flight time of the split_manifest time
# model (no wind) times the largest actual/model ratio measured for its wind
# profile and preset on the v2 run (HP and TR, 2026-10-13), times
# TIMEOUT_MARGIN. A fixed 75 min cut off the long missions in wind
# (moderate wind slows the fast presets up to 6x against the model).
TIMEOUT_FACTOR = {
    "calm":     {"conservative": 0.99, "standard": 0.99, "dynamic": 1.34, "fast": 1.49},
    "light":    {"conservative": 1.00, "standard": 1.08, "dynamic": 1.60, "fast": 1.80},
    "gusty":    {"conservative": 1.80, "standard": 2.22, "dynamic": 3.60, "fast": 4.28},
    "moderate": {"conservative": 2.05, "standard": 3.17, "dynamic": 5.38, "fast": 6.20},
}
TIMEOUT_MARGIN = 1.25
TIMEOUT_MIN_S = 900
TIMEOUT_FALLBACK_S = 4500   # wind profile or preset not in the table

# While waiting for the mission end the orchestrator logs a progress line
# every PROGRESS_LOG_S; otherwise a long leg in wind can stay silent longer
# than the watchdog's STALL_S and trigger a full restart mid-flight.
PROGRESS_LOG_S = 300

# Gazebo drifts with age: the vehicle starts away from the spawn point
# although the pose reset reports success, and takeoffs fail from ~8 m on
# (TR, 2026-10-12/13). Beyond START_OFFSET_MAX_M the run is handled like a
# degraded ground phase (abort before arming, gazebo restart, fly again).
SPAWN_LAT, SPAWN_LON = -35.3632621, 149.1652374
START_OFFSET_MAX_M = 5.0

# Pose reset only once the force-disarmed model lies still: set_pose keeps
# the model's velocity, a vehicle disarmed in the air and teleported while
# still falling or tumbling ended up on its back or tilted and the next
# takeoff failed (Befund 34, reproduced on HP 2026-10-26: at rest after 5-6
# s from 15 m). Upright means RAW_IMU zacc below UPRIGHT_ZACC_MAX
# (-1000 mG level, -430 mG tilted ~65 deg, +1000 mG on its back).
REST_RATE_MAX = 0.05     # rad/s
REST_VEL_MAX = 0.2       # m/s
REST_HOLD_S = 2.0
REST_TIMEOUT_S = 30.0
UPRIGHT_ZACC_MAX = -900

# Sends of a command, parameter or mission request until the vehicle confirms
# it. At 5 % frame loss in each direction one exchange fails with ~10 %, all
# five with ~1e-5.
LINK_ATTEMPTS = 5

# Child processes (tcpdump, telemetry logger, attack scripts) get this long
# to exit after SIGTERM before they are killed.
CHILD_STOP_TIMEOUT_S = 15.0

# GNSS attacks act on the simulated receiver via SITL parameters. They talk
# to SITL directly (SERIAL1, TCP 5762), not through MAVProxy and the
# DroneBridge link: a real GNSS attack sends nothing over the radio, but the
# PARAM_SETs of gnss_spoofing doubled the uplink frame rate (Befund 32).
SITL_DIRECT_ATTACKS = {"gnss_spoofing", "gnss_jamming"}
SITL_DIRECT_CONNECTION = "tcp:127.0.0.1:5762"

# The IDS is meant to run on board, where telemetry comes straight from the
# flight controller and never over the radio. A second logger records this
# on-board view from SITL SERIAL2 (TCP 5763) into telemetry_onboard/; the
# GCS view over DroneBridge and MAVProxy stays in telemetry/. 4 Hz like the
# stream MAVProxy sets on the GCS link.
ONBOARD_TELEMETRY_CONNECTION = "tcp:127.0.0.1:5763"
ONBOARD_TELEMETRY_DIR = "telemetry_onboard"
ONBOARD_TELEMETRY_RATE_HZ = 4
# On-board radio view: what the vehicle's own interface (wlan0, db_uav)
# sends and receives, with the received signal strength. pcap/ (hwsim0)
# stays the medium-wide capture that sees every frame regardless of
# reception.
ONBOARD_PCAP_IFACE = "wlan0"

# Parallel simulation instances on one host (simulation/docker-compose.instance.yml,
# Vault simulation_parallelisierung): each instance has its own SITL ports, its
# own three radios on its own channel, its own MAVProxy outputs and flag files.
# Configured through the environment; the defaults are the single-instance
# values, so without these variables nothing changes.
INSTANCE = os.environ.get("UAV_IDS_INSTANCE", "")
SITL_DIRECT_CONNECTION = os.environ.get("SITL_DIRECT_CONNECTION", SITL_DIRECT_CONNECTION)
ONBOARD_TELEMETRY_CONNECTION = os.environ.get("ONBOARD_TELEMETRY_CONNECTION",
                                              ONBOARD_TELEMETRY_CONNECTION)
ONBOARD_PCAP_IFACE = os.environ.get("ONBOARD_PCAP_IFACE", ONBOARD_PCAP_IFACE)
# hwsim0 carries the frames of every channel; with parallel instances the
# GCS-view pcap/ is separated afterwards by the radiotap channel
# (pcap_to_csv.py --freq-mhz), whose value is written into the phase label.
GCS_PCAP_IFACE = os.environ.get("GCS_PCAP_IFACE", "hwsim0")
GCS_TELEMETRY_CONNECTION = os.environ.get("GCS_TELEMETRY_CONNECTION", "udpin:127.0.0.1:14553")
ATTACK_IFACE = os.environ.get("ATTACK_IFACE", "")
# Sending interfaces of vehicle and ground station: link_loss.py acts on them
# if the mission's meta file has a "link_loss" entry.
LINK_IFACES = os.environ.get(
    "LINK_IFACES", f"{ONBOARD_PCAP_IFACE},{ONBOARD_PCAP_IFACE[:-1]}1")
LINK_LOSS_DIR = "link_loss"
RADIO_FREQ_MHZ = int(os.environ.get("RADIO_FREQ_MHZ", "2437"))
FLAG_SUFFIX = f"_{INSTANCE}" if INSTANCE else ""
PAUSE_FLAG = ".pause_orchestrator" + FLAG_SUFFIX
STOP_FLAG = ".stop_orchestrator" + FLAG_SUFFIX
ONBOARD_PCAP_DIR = "pcap_onboard"

# ArduCopter reports a reached mission item twice: MISSION_ITEM_REACHED and
# STATUSTEXT "Reached command #N".
REACHED_RE = re.compile(r"Reached command #(\d+)")

# With no pending mission left the orchestrator stays up and polls the
# manifest instead of exiting: on exit Docker (restart: unless-stopped)
# restarted it every ~26 s, each time with a pose reset and SITL reboot
# (2026-10-24/25). The idle line keeps the watchdog's STALL_S check quiet.
IDLE_POLL_S = 60
IDLE_LOG_S = 600


def notify(message: str):
    """Send push notification via ntfy.sh. Fails silently."""
    if not NTFY_TOPIC:
        return
    try:
        import urllib.request
        urllib.request.urlopen(
            urllib.request.Request(
                f"https://ntfy.sh/{NTFY_TOPIC}",
                data=message.encode(),
                method="POST"
            ), timeout=5
        )
    except Exception:
        pass


def stop_process(proc: subprocess.Popen, name: str):
    """SIGTERM, then SIGKILL if the process does not exit in time.

    A child that hangs (e.g. blocked waiting for a MAVLink link that is
    gone) must not block the whole dataset run.
    """
    proc.terminate()
    try:
        proc.wait(timeout=CHILD_STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        log.warning(f"  {name} did not exit after SIGTERM — killing")
        proc.kill()
        proc.wait()


class Orchestrator:
    def __init__(self, output_dir: Path, manifest_path: Path,
                 connection: str):
        self.output_dir = output_dir
        self.manifest_path = manifest_path
        self.connection = connection
        self.conn = None
        self.keep_running = True
        self.consecutive_failures = 0

        # Directories created by generate_missions.py already,
        # but ensure pcap/telemetry/phase_labels exist
        (output_dir / "pcap").mkdir(parents=True, exist_ok=True)
        (output_dir / "telemetry").mkdir(parents=True, exist_ok=True)
        (output_dir / ONBOARD_TELEMETRY_DIR).mkdir(parents=True, exist_ok=True)
        (output_dir / ONBOARD_PCAP_DIR).mkdir(parents=True, exist_ok=True)
        (output_dir / "phase_labels").mkdir(parents=True, exist_ok=True)
        (output_dir / "wind").mkdir(parents=True, exist_ok=True)

    def _bind_vehicle_heartbeat(self, timeout=60):
        """Bind the connection target to the real ArduPilot vehicle.

        MAVProxy emits a phantom HEARTBEAT with system id 0; a plain
        wait_heartbeat() may latch onto that, leaving target_system=0 so
        every PARAM_SET / takeoff command is sent into the void and the
        mission silently fails at takeoff. Skip sysid 0 and match the
        quadrotor autopilot explicitly.
        """
        deadline = time.time() + timeout
        while time.time() < deadline:
            msg = self.conn.recv_match(type="HEARTBEAT", blocking=True,
                                       timeout=5.0)
            if msg is None:
                continue
            src = msg.get_srcSystem()
            if src == 0 or msg.type != mavutil.mavlink.MAV_TYPE_QUADROTOR:
                continue
            self.conn.target_system = src
            self.conn.target_component = msg.get_srcComponent()
            return True
        return False

    def connect(self):
        log.info(f"[+] Connecting to {self.connection}...")
        self.conn = mavutil.mavlink_connection(self.connection)
        if not self._bind_vehicle_heartbeat():
            raise RuntimeError("No vehicle heartbeat (only phantom sysid 0?)")
        log.info(f"Heartbeat from system {self.conn.target_system}:"
                 f"{self.conn.target_component}")

    def wait_for_ready(self, timeout=120):
        """Wait until GPS has fix."""
        log.info("[+] Waiting for GPS fix...")
        while self.conn.recv_match(blocking=False) is not None:
            pass
        deadline = time.time() + timeout
        while time.time() < deadline:
            msg = self.conn.recv_match(
                type="GPS_RAW_INT", blocking=True, timeout=2.0
            )
            if msg and msg.fix_type >= 3:
                log.info("GPS fix acquired.")
                return True
        log.warning("[?] Timeout waiting for GPS fix.")
        return False

    def sim_clock(self, timeout=30):
        """(wall time, vehicle sim time) from a fresh GLOBAL_POSITION_INT, or
        None if none arrives."""
        while self.conn.recv_match(blocking=False) is not None:
            pass
        msg = self.conn.recv_match(type="GLOBAL_POSITION_INT", blocking=True,
                                   timeout=timeout)
        return (time.time(), msg.time_boot_ms / 1000) if msg else None

    def start_offset_m(self, timeout=10):
        """Horizontal distance of the vehicle from the spawn point in m, or
        None if no position arrives."""
        while self.conn.recv_match(blocking=False) is not None:
            pass
        deadline = time.time() + timeout
        msg = None
        while time.time() < deadline:
            m = self.conn.recv_match(type="GLOBAL_POSITION_INT", blocking=True,
                                     timeout=2.0)
            if m is not None and m.get_srcSystem() != 0:
                msg = m
                break
        if msg is None:
            return None
        dn = (msg.lat / 1e7 - SPAWN_LAT) * 111320.0
        de = (msg.lon / 1e7 - SPAWN_LON) * 111320.0 * math.cos(math.radians(SPAWN_LAT))
        return math.hypot(dn, de)

    def ground_rtf(self, clock0):
        """Sim time / wall time since clock0, or None if not measurable."""
        clock1 = self.sim_clock()
        if clock0 is None or clock1 is None:
            return None
        wall = clock1[0] - clock0[0]
        if wall < GROUND_RTF_MIN_WALL_S:
            return None
        rtf = (clock1[1] - clock0[1]) / wall
        log.info(f"  Ground phase sim/wall {rtf:.2f} over {wall:.1f} s")
        return rtf

    def arm(self, attempts: int = LINK_ATTEMPTS, timeout: float = 3.0):
        """Force-arm and resend while no COMMAND_ACK arrives.

        The arm command can get lost on the link like SET_MODE (HP
        mission_30003/30159, TR mission_31527: no ACK, no armed heartbeat).
        Resending to an already armed vehicle is acknowledged as accepted;
        a rejection is final.
        """
        log.info("Arming...")
        while self.conn.recv_match(blocking=False) is not None:
            pass
        for attempt in range(1, attempts + 1):
            self.conn.mav.command_long_send(
                self.conn.target_system,
                self.conn.target_component,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                attempt - 1,  # confirmation counts resends
                1, 21196, 0, 0, 0, 0, 0  # param2=21196 = force arm
            )
            ok = self._wait_for_ack(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                                    timeout=timeout)
            if ok is not None:
                if ok and attempt > 1:
                    log.info(f"  Arm accepted (attempt {attempt})")
                return ok
            log.warning(f"  Arm not acknowledged (attempt {attempt}/{attempts})")
        return False

    def disarm(self):
        log.info("Disarming...")
        self.conn.mav.command_long_send(
            self.conn.target_system,
            self.conn.target_component,
            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
            0, 0, 0, 0, 0, 0, 0, 0
        )

    def force_disarm(self, attempts: int = LINK_ATTEMPTS, timeout: float = 1.5) -> bool:
        """Force-disarm and resend until a vehicle heartbeat reports disarmed."""
        while self.conn.recv_match(blocking=False) is not None:
            pass
        for attempt in range(1, attempts + 1):
            self.conn.mav.command_long_send(
                self.conn.target_system,
                self.conn.target_component,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0, 0, 21196, 0, 0, 0, 0, 0  # param2=21196 = force disarm
            )
            deadline = time.time() + timeout
            while time.time() < deadline:
                msg = self.conn.recv_match(type="HEARTBEAT", blocking=True,
                                           timeout=0.5)
                if (msg is not None
                        and msg.get_srcSystem() == self.conn.target_system
                        and msg.get_srcComponent() == self.conn.target_component
                        and not msg.base_mode
                        & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED):
                    return True
            log.warning(f"  Disarm not confirmed (attempt {attempt}/{attempts})")
        return False

    def _send_reboot(self, attempts: int = LINK_ATTEMPTS, settle: float = 20.0) -> bool:
        """Reboot the SITL and resend while no COMMAND_ACK arrives.

        A lost reboot command leaves no trace otherwise: the old SITL keeps
        sending heartbeats and the next mission would start on its state. The
        boot clock is no evidence, it follows the Gazebo time and goes on
        across the reboot. A lost ACK only costs a second reboot.
        """
        for attempt in range(1, attempts + 1):
            if attempt > 1:
                self.force_disarm()  # an armed vehicle refuses the reboot
            self.conn.mav.command_long_send(
                self.conn.target_system,
                self.conn.target_component,
                mavutil.mavlink.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN,
                0, 1, 0, 0, 0, 0, 0, 0
            )
            if self._wait_for_ack(mavutil.mavlink.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN,
                                  timeout=3.0):
                time.sleep(settle)
                return True
            log.warning(f"  Reboot not acknowledged (attempt {attempt}/{attempts})")
        time.sleep(settle)
        return False

    def set_params(self, params: dict):
        """Send PARAM_SET for each drone parameter and require confirmation.

        The autopilot answers with PARAM_VALUE carrying the new value.
        Unknown parameter names are ignored silently by ArduPilot (no
        PARAM_VALUE) — this is how the v1 presets (WPNAV_*, renamed in
        ArduCopter 4.8) never took effect. A parameter that is not
        confirmed with the requested value fails the run.
        """
        while self.conn.recv_match(blocking=False) is not None:
            pass
        for param_id, value in params.items():
            confirmed = None
            for attempt in range(LINK_ATTEMPTS):
                log.info(f"  PARAM_SET {param_id} = {value}")
                self.conn.mav.param_set_send(
                    self.conn.target_system,
                    self.conn.target_component,
                    param_id.encode("utf-8"),
                    float(value),
                    mavutil.mavlink.MAV_PARAM_TYPE_REAL32
                )
                deadline = time.time() + 5.0
                while time.time() < deadline:
                    ack = self.conn.recv_match(
                        type="PARAM_VALUE", blocking=True, timeout=1.0
                    )
                    if ack and ack.param_id.strip("\x00") == param_id:
                        confirmed = ack.param_value
                        break
                if confirmed is not None:
                    break
            if confirmed is None or abs(confirmed - float(value)) > 1e-3 * max(1.0, abs(float(value))):
                raise RuntimeError(f"Parameter {param_id}={value} not confirmed "
                                   f"(got {confirmed})")
            log.info(f"  {param_id} confirmed = {confirmed}")

    def upload_mission(self, waypoint_file: Path, attempts: int = 3):
        """Parse a QGC WPL 110 file, upload it and make sure it arrived.

        Without MISSION_ACK the vehicle may still hold the previous mission
        and fly it (TR mission_31631/31768/31077: path of the mission before).
        So the upload only counts if it is acknowledged or the mission read
        back from the vehicle matches the file; otherwise it is repeated, and
        after the last attempt the run fails before takeoff.
        """
        items = []
        with open(waypoint_file, "r") as f:
            header = f.readline().strip()
            if header != "QGC WPL 110":
                raise ValueError(f"Bad waypoint header: {header}")
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 12:
                    continue
                items.append(parts)

        n = len(items)
        self.mission_count = n
        log.info(f"  Uploading {n} mission items from {waypoint_file.name}")
        for attempt in range(1, attempts + 1):
            ack = self._send_mission(items)
            if ack is not None and ack.type == mavutil.mavlink.MAV_MISSION_ACCEPTED:
                log.info(f"  Mission upload accepted ({n} items)"
                         + (f" (attempt {attempt})" if attempt > 1 else ""))
                return
            if ack is None and self._mission_matches(items):
                log.info(f"  Mission upload without MISSION_ACK, read-back "
                         f"matches ({n} items)")
                return
            log.warning(f"  Mission upload issue: {ack} "
                        f"(attempt {attempt}/{attempts})")
        raise RuntimeError("Mission upload failed")

    def _send_mission(self, items: list):
        """One upload transaction; returns the MISSION_ACK or None."""
        n = len(items)
        while self.conn.recv_match(blocking=False) is not None:
            pass
        send_count = lambda: self.conn.mav.mission_count_send(
            self.conn.target_system, self.conn.target_component, n)
        send_count()

        # Answer requests until the ACK: a lost item is requested again, also
        # the last one. The vehicle does not repeat a lost MISSION_COUNT.
        uploaded = set()
        deadline = time.time() + 40
        last_request = time.time()
        while time.time() < deadline:
            msg = self.conn.recv_match(
                type=["MISSION_REQUEST", "MISSION_REQUEST_INT", "MISSION_ACK"],
                blocking=True, timeout=2.0
            )
            if msg is None:
                if not uploaded:
                    send_count()
                elif time.time() - last_request > 10.0:
                    return None
                continue
            if msg.get_type() == "MISSION_ACK":
                return msg
            last_request = time.time()
            seq = msg.seq
            if seq >= n:
                break
            p = items[seq]
            self.conn.mav.mission_item_int_send(
                self.conn.target_system,
                self.conn.target_component,
                int(p[0]),              # seq
                int(p[2]),              # frame
                int(p[3]),              # command
                int(p[1]),              # current
                int(p[11]),             # autocontinue
                float(p[4]),            # param1
                float(p[5]),            # param2
                float(p[6]),            # param3
                float(p[7]),            # param4
                int(float(p[8]) * 1e7), # x (lat)
                int(float(p[9]) * 1e7), # y (lon)
                float(p[10])            # z (alt)
            )
            uploaded.add(seq)

        return None

    def _read_mission_msg(self, send, mtype: str, check, tries: int = LINK_ATTEMPTS):
        """Send a mission request and wait for the matching reply."""
        for _ in range(tries):
            send()
            deadline = time.time() + 2.0
            while time.time() < deadline:
                msg = self.conn.recv_match(type=mtype, blocking=True, timeout=0.5)
                if msg is not None and check(msg):
                    return msg
        return None

    def _mission_matches(self, items: list) -> bool:
        """Read the mission back from the vehicle and compare it with the
        file: count, and command and position of every item after home
        (item 0 is replaced by the current home position)."""
        ts, tc = self.conn.target_system, self.conn.target_component
        while self.conn.recv_match(blocking=False) is not None:
            pass
        count = self._read_mission_msg(
            lambda: self.conn.mav.mission_request_list_send(ts, tc),
            "MISSION_COUNT", lambda m: True)
        if count is None or count.count != len(items):
            log.warning(f"  Read-back: {count.count if count else 'no'} items "
                        f"on the vehicle, file has {len(items)}")
            return False
        ok = True
        for seq in range(1, len(items)):
            got = self._read_mission_msg(
                lambda: self.conn.mav.mission_request_int_send(ts, tc, seq),
                "MISSION_ITEM_INT", lambda m: m.seq == seq)
            p = items[seq]
            if (got is None or got.command != int(p[3])
                    or abs(got.x - int(float(p[8]) * 1e7)) > 1
                    or abs(got.y - int(float(p[9]) * 1e7)) > 1
                    or abs(got.z - float(p[10])) > 0.01):
                log.warning(f"  Read-back: item {seq} differs from the file")
                ok = False
                break
        self.conn.mav.mission_ack_send(ts, tc, mavutil.mavlink.MAV_MISSION_ACCEPTED)
        return ok

    def estimate_mission_timeout(self, wp_path: Path, meta: dict) -> int:
        """10 min for attack runs (failsafe/hold is the expected attack
        effect); for normal runs the modelled flight time scaled by the
        measured wind/preset factor (see TIMEOUT_FACTOR)."""
        if meta.get("attack_type", "none") != "none":
            return 600
        factor = TIMEOUT_FACTOR.get(meta.get("wind_profile"), {}).get(
            meta.get("drone_preset"))
        if factor is None:
            log.info(f"  Mission timeout: {TIMEOUT_FALLBACK_S}s (no factor)")
            return TIMEOUT_FALLBACK_S
        model_s = estimate_s(wp_path, meta["drone_params"]) - OVERHEAD_S
        timeout = max(TIMEOUT_MIN_S, int(model_s * factor * TIMEOUT_MARGIN))
        log.info(f"  Mission timeout: {timeout}s (model {model_s:.0f}s x "
                 f"{factor} x {TIMEOUT_MARGIN})")
        return timeout

    def _wind_publisher(self):
        """Lazily advertise the WindEffects topic (gz-transport, in-process).

        The gz CLI needs ~2 s per call, too slow for gusts. Raises if no
        subscriber (Gazebo) shows up: flying without the configured wind
        would silently produce mislabeled data.
        """
        if getattr(self, "_wind_pub", None) is None:
            from gz.transport13 import Node
            from gz.msgs10.wind_pb2 import Wind
            self._wind_node = Node()
            self._wind_msg_type = Wind
            self._wind_pub = self._wind_node.advertise(WIND_TOPIC, Wind)
        for _ in range(50):
            if self._wind_pub.has_connections():
                return self._wind_pub
            time.sleep(0.1)
        raise RuntimeError(f"No subscriber on {WIND_TOPIC} (Gazebo down?)")

    def publish_wind(self, vx: float, vy: float):
        """World frame ENU (x=East, y=North, z=Up)."""
        msg = self._wind_msg_type()
        msg.linear_velocity.x = vx
        msg.linear_velocity.y = vy
        msg.linear_velocity.z = 0.0
        msg.enable_wind = True
        self._wind_pub.publish(msg)

    def zero_wind(self):
        """Calm air before takeoff and after the flight (a leftover wind
        pushes the landed model and the next mission's ground phase)."""
        self._wind_publisher()
        for _ in range(3):
            self.publish_wind(0.0, 0.0)
            time.sleep(1 / WIND_RATE_HZ)

    def start_wind(self, mission_id: str, wind_params: dict,
                   wind_direction_deg: int, seed: int = None) -> dict:
        """Start publishing the mission's time-varying wind in a thread.

        Seeded from the mission number unless a seed is given (reproducible).
        The commanded series is written to <output>/wind/<mission_id>_wind.csv.
        """
        self._wind_publisher()
        if seed is None:
            seed = int(mission_id.split("_")[-1])
        model = WindModel(wind_params, wind_direction_deg, seed)
        path = self.output_dir / "wind" / f"{mission_id}_wind.csv"
        stop = threading.Event()

        def loop():
            dt = 1 / WIND_RATE_HZ
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["host_time", "speed", "direction_deg", "gust",
                            "v_east", "v_north"])
                nxt = time.time()
                while not stop.is_set():
                    speed, direction, gust = model.step(dt)
                    vx, vy = WindModel.to_enu(speed, direction)
                    self.publish_wind(vx, vy)
                    w.writerow([f"{time.time():.3f}", f"{speed:.3f}",
                                f"{direction:.1f}", f"{gust:.3f}",
                                f"{vx:.3f}", f"{vy:.3f}"])
                    nxt += dt
                    stop.wait(max(0.0, nxt - time.time()))

        self._wind_stop = stop
        self._wind_thread = threading.Thread(target=loop, daemon=True)
        self._wind_thread.start()
        log.info(f"  Wind: {model.turbulence}, {model.vmin:.1f}-{model.vmax:.1f} m/s "
                 f"from {wind_direction_deg}° (seed={seed}) -> {path.name}")
        return {**model.describe(), "seed": seed, "file": f"wind/{path.name}"}

    def stop_wind(self):
        """Stop the wind thread (if any) and set calm air."""
        if getattr(self, "_wind_thread", None) is not None:
            self._wind_stop.set()
            self._wind_thread.join(timeout=5)
            self._wind_thread = None
        self.zero_wind()

    def update_manifest_status(self, mission_id: str, new_status: str):
        """Update status column for mission_id in manifest CSV."""
        rows = []
        with open(self.manifest_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            for row in reader:
                if row["mission_id"] == mission_id:
                    row["status"] = new_status
                rows.append(row)
        with open(self.manifest_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    def set_mode(self, mode: str, attempts: int = LINK_ATTEMPTS, timeout: float = 3.0):
        """Set the flight mode and confirm it via the vehicle heartbeat.

        A single SET_MODE can get lost on the link without any reply from
        ArduCopter (HP mission_31097/31107: AUTO never applied, the vehicle
        hovered in GUIDED until the mission timeout), so resend until the
        heartbeat reports the mode.
        """
        mode_id = self.conn.mode_mapping()[mode]
        for attempt in range(1, attempts + 1):
            self.conn.mav.set_mode_send(
                self.conn.target_system,
                mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                mode_id
            )
            deadline = time.time() + timeout
            while time.time() < deadline:
                msg = self.conn.recv_match(type="HEARTBEAT", blocking=True,
                                           timeout=1.0)
                if (msg is not None
                        and msg.get_srcSystem() == self.conn.target_system
                        and msg.get_srcComponent() == self.conn.target_component
                        and msg.custom_mode == mode_id):
                    log.info(f"[+] Mode set to {mode}"
                             + (f" (attempt {attempt})" if attempt > 1 else ""))
                    return
            log.warning(f"  Mode {mode} not confirmed by heartbeat "
                        f"(attempt {attempt}/{attempts})")
        raise RuntimeError(f"Mode {mode} not accepted")

    def takeoff(self, alt: float, attempts: int = 3, timeout: float = 2.0):
        """Send the takeoff command and resend while no COMMAND_ACK arrives.

        The command can get lost on the link like arm and SET_MODE (TR
        mission_30514: no ACK, the armed vehicle stayed on the ground and
        ArduCopter disarmed after ~9 s). Attempts stay well inside that
        auto-disarm delay. A rejection is resent once more after 1 s.
        """
        log.info(f"[+] Taking off to {alt}m...")
        while self.conn.recv_match(blocking=False) is not None:
            pass
        for attempt in range(1, attempts + 1):
            self.conn.mav.command_long_send(
                self.conn.target_system,
                self.conn.target_component,
                mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
                attempt - 1,  # confirmation counts resends
                0, 0, 0, 0, 0, 0, alt
            )
            ok = self._wait_for_ack(mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
                                    timeout=timeout)
            if ok:
                if attempt > 1:
                    log.info(f"  Takeoff accepted (attempt {attempt})")
                break
            log.warning(f"  Takeoff not accepted (attempt {attempt}/{attempts})")
            if ok is False:
                time.sleep(1.0)
        self._wait_altitude(alt, tolerance=1.0, timeout=60)

    def land(self):
        log.info("[+] Landing...")
        self.conn.mav.command_long_send(
            self.conn.target_system,
            self.conn.target_component,
            mavutil.mavlink.MAV_CMD_NAV_LAND,
            0, 0, 0, 0, 0, 0, 0, 0
        )
        self._wait_disarmed(timeout=60)

    def hover(self, duration: float):
        log.info(f"[+] Hovering for {duration}s...")
        time.sleep(duration)

    def _wait_for_ack(self, command, timeout=10):
        """True if accepted, False if rejected, None if no ACK arrived."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            msg = self.conn.recv_match(
                type="COMMAND_ACK", blocking=True,
                timeout=min(2.0, max(deadline - time.time(), 0.1))
            )
            if msg and msg.command == command:
                if msg.result == mavutil.mavlink.MAV_RESULT_ACCEPTED:
                    return True
                else:
                    log.warning(f"Command {command} rejected: {msg.result}")
                    return False
        log.warning(f"[+] Timeout waiting for ACK for command {command}")
        return None

    def _wait_altitude(self, target_alt: float, tolerance=1.0, timeout=60):
        deadline = time.time() + timeout
        while time.time() < deadline:
            msg = self.conn.recv_match(
                type="GLOBAL_POSITION_INT", blocking=True, timeout=2.0
            )
            if msg is None:
                continue
            current_alt = msg.relative_alt / 1000.0
            if abs(current_alt - target_alt) < tolerance:
                log.info(f"[+] Target altitude {target_alt}m reached.")
                return True
        log.warning(f"[?] Timeout waiting for altitude {target_alt}m")
        return False

    def _wait_disarmed(self, timeout=60):
        deadline = time.time() + timeout
        while time.time() < deadline:
            msg = self.conn.recv_match(
                type="HEARTBEAT", blocking=True, timeout=2.0
            )
            if msg is None:
                continue
            if msg.type != mavutil.mavlink.MAV_TYPE_QUADROTOR:
                continue
            armed = msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
            if not armed:
                log.info("[+] Disarmed.")
                return
        log.warning("[?] Timeout waiting for disarm")

    def start_tcpdump(self, run_id: str, iface=GCS_PCAP_IFACE, subdir="pcap") -> subprocess.Popen:
        pcap_path = self.output_dir / subdir / f"{run_id}.pcap"
        log.info(f"[+] Starting tcpdump ({iface}) -> {pcap_path}")
        return subprocess.Popen(
            ["tcpdump", "-i", iface, "-w", str(pcap_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

    def start_telemetry_logger(self, run_id: str, connection=GCS_TELEMETRY_CONNECTION,
                               subdir="telemetry", rate_hz=None) -> subprocess.Popen:
        telemetry_dir = self.output_dir / subdir
        log.info(f"[+] Starting telemetry logger ({connection}) -> {telemetry_dir}")
        cmd = ["python3", "telemetry_logger.py",
               "--connection", connection,
               "--output", str(telemetry_dir),
               "--run-id", run_id]
        if rate_hz:
            # direct SITL port: set the rate and request GPS_RAW_INT ourselves
            cmd += ["--rate-hz", str(rate_hz), "--extended-status"]
        return subprocess.Popen(cmd)

    def start_attack(self, attack_type: str, mission_id: str,
                     attack_variant: str = None) -> subprocess.Popen:
        """Start an attack script as a subprocess."""
        script = Path(f"attacks/{attack_type}.py")
        cmd = ["python3", str(script), "--mission-id", mission_id]
        if attack_type in SITL_DIRECT_ATTACKS:
            cmd += ["--connection", SITL_DIRECT_CONNECTION]
        elif ATTACK_IFACE:
            cmd += ["--interface", ATTACK_IFACE]
        if attack_variant:
            cmd += ["--variant", attack_variant]
        log.info(f"[!] Starting attack: {attack_type}"
                 + (f" ({attack_variant})" if attack_variant else ""))
        # stderr is not read: a PIPE would fill up and block the script.
        return subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
    
    def wait_mission_complete(self, timeout=900, attack_type="none",
                              attack_start_offset=None, attack_duration=None,
                              mission_id=None, attack_variant=None) -> dict:
        """Monitor the flight until it is over; run the attack in between.

        Normal runs end at the first sign the flight is over ("Mission
        Complete", a disarm STATUSTEXT, or a disarmed heartbeat).

        Attack runs: the attack always runs for its scheduled duration, and
        recording continues until ATTACK_POST_WINDOW_S after the attack has
        ended, even if the vehicle disarmed earlier (LAND/crash/flight
        termination are attack effects, not the end of the sample). The run
        then ends once the flight is over, or at the timeout.

        Returns a dict with mission_complete (the last mission item was
        reached, "Mission Complete" seen, or the vehicle landed and disarmed
        after the last navigation item; a disarm alone does not count),
        reached waypoints, attack start/end, disarm time/reason, flight mode
        changes and all STATUSTEXTs.

        ArduCopter 4.8 sends no "Mission Complete" for missions ending in an
        RTL item; MISSION_ITEM_REACHED of that last item arrives on landing.
        """
        log.info(f"  Waiting for mission complete (timeout={timeout}s)...")
        deadline = time.time() + timeout
        min_flight_time = time.time() + 60
        reached = set()
        first_wp_time = None
        next_progress = time.time() + PROGRESS_LOG_S
        last_pos = None

        # Flight state
        mission_complete = False
        last_seq = getattr(self, "mission_count", 0) - 1
        disarm_time = None
        disarm_reason = None
        mode = None
        mode_changes = []
        statustext = []
        was_airborne = False
        on_ground_since = None
        landed_by_orchestrator = False
        flipped_since = None
        flipped_disarmed = False
        rel_alt = None

        # Attack state
        attack_proc = None
        attack_started = False
        attack_start_ts = None
        attack_end_ts = None
        attack_ready = False  # True once first WP reached + 60s flying

        def flight_over() -> bool:
            return mission_complete or disarm_time is not None

        def run_done() -> bool:
            if not flight_over():
                return False
            if attack_type == "none" or not attack_started:
                return True
            return (attack_end_ts is not None
                    and time.time() >= attack_end_ts + ATTACK_POST_WINDOW_S)

        def result(timed_out: bool) -> dict:
            return {
                "mission_complete": mission_complete,
                "timed_out": timed_out,
                "reached": reached,
                "attack_start": attack_start_ts,
                "attack_end": attack_end_ts,
                "disarm_time": disarm_time,
                "disarm_reason": disarm_reason,
                "mode_changes": mode_changes,
                "statustext": statustext,
                "landed_by_orchestrator": landed_by_orchestrator,
                "flipped_disarmed": flipped_disarmed,
            }

        while time.time() < deadline and self.keep_running:
            msg = self.conn.recv_match(
                type=["STATUSTEXT", "MISSION_ITEM_REACHED", "MISSION_CURRENT",
                      "HEARTBEAT",
                      "GLOBAL_POSITION_INT", "RAW_IMU"],
                blocking=True, timeout=2.0
            )

            # Check if attack conditions are met
            if (not attack_ready and attack_type != "none"
                    and first_wp_time is not None
                    and time.time() > min_flight_time
                    and time.time() - first_wp_time > 10):
                attack_ready = True
                log.info(f"  Attack window open (first WP + 60s flying)")

            # Start attack at randomized offset (only while still flying)
            if (attack_ready and not attack_started and not flight_over()
                    and attack_start_offset is not None
                    and time.time() - first_wp_time >= attack_start_offset):
                attack_proc = self.start_attack(attack_type, mission_id,
                                                attack_variant)
                attack_start_ts = time.time()
                attack_started = True
                log.info(f"  [!] Attack {attack_type} STARTED at offset "
                         f"{time.time() - first_wp_time:.0f}s")

            # Stop attack after its scheduled duration
            if (attack_started and attack_proc is not None
                    and attack_end_ts is None
                    and time.time() - attack_start_ts >= attack_duration):
                stop_process(attack_proc, f"attack {attack_type}")
                attack_end_ts = time.time()
                log.info(f"  [!] Attack {attack_type} STOPPED after "
                         f"{attack_duration:.0f}s")

            if time.time() >= next_progress:
                next_progress += PROGRESS_LOG_S
                pos = (f"alt {last_pos.relative_alt / 1000:.1f} m, "
                       f"{math.hypot(last_pos.vx, last_pos.vy) / 100:.1f} m/s"
                       if last_pos is not None else "no position")
                log.info(f"  Progress: {deadline - time.time():.0f}s to timeout, "
                         f"WPs reached {len(reached)}, mode {mode}, {pos}")

            if msg is not None:
                mtype = msg.get_type()
                now = time.time()

                if mtype == "MISSION_ITEM_REACHED":
                    reached.add(msg.seq)
                    if first_wp_time is None:
                        first_wp_time = now
                    if last_seq > 0 and msg.seq == last_seq:
                        mission_complete = True
                    log.info(f"  WP {msg.seq} reached ({len(reached)} total)")

                elif mtype == "MISSION_CURRENT":
                    # MISSION_ITEM_REACHED and its STATUSTEXT are sent once,
                    # back to back, and one outage loses both. MISSION_CURRENT
                    # is repeated: in AUTO, item N active means N-1 is done.
                    if (mode == "AUTO" and was_airborne and disarm_time is None
                            and msg.get_srcSystem() != 0
                            and msg.seq > 1 and msg.seq - 1 not in reached):
                        reached.add(msg.seq - 1)
                        if first_wp_time is None:
                            first_wp_time = now
                        log.info(f"  WP {msg.seq - 1} reached (MISSION_CURRENT, "
                                 f"{len(reached)} total)")

                elif mtype == "STATUSTEXT":
                    text = msg.text.strip()
                    log.info(f"  STATUSTEXT: {text}")
                    statustext.append([now, text])
                    # Same event as MISSION_ITEM_REACHED, which can get lost
                    # on the link (TR mission_31128/30807/31040: complete
                    # flight counted as failed)
                    m = REACHED_RE.match(text)
                    if m and int(m.group(1)) not in reached:
                        seq = int(m.group(1))
                        reached.add(seq)
                        if first_wp_time is None:
                            first_wp_time = now
                        if last_seq > 0 and seq == last_seq:
                            mission_complete = True
                        log.info(f"  WP {seq} reached (STATUSTEXT, "
                                 f"{len(reached)} total)")
                    if "Mission Complete" in text:
                        mission_complete = True
                    if ("Auto disarmed" in text or "Disarming" in text) \
                            and disarm_time is None:
                        disarm_time = now
                    # Keep the most specific disarm cause, e.g.
                    # "Crash: Disarming: AngErr=..." over "Disarming motors".
                    if ("Disarm" in text or "Crash" in text
                            or "Terminat" in text) and (
                            disarm_reason is None
                            or disarm_reason == "Disarming motors"):
                        disarm_reason = text

                elif mtype == "GLOBAL_POSITION_INT":
                    if msg.get_srcSystem() != 0:
                        last_pos = msg
                        rel_alt = msg.relative_alt / 1000.0
                    if msg.get_srcSystem() == 0:
                        pass
                    elif msg.relative_alt / 1000.0 > AIRBORNE_ALT_M:
                        was_airborne = True
                        on_ground_since = None
                    elif (was_airborne and disarm_time is None
                          and msg.relative_alt / 1000.0 < LANDED_ALT_M
                          and math.hypot(msg.vx, msg.vy) / 100.0 < LANDED_VH_MS
                          and abs(msg.vz) / 100.0 < LANDED_VZ_MS):
                        if on_ground_since is None:
                            on_ground_since = now
                        elif now - on_ground_since >= LANDED_HOLD_S:
                            log.info("  Landed but still armed — force disarm "
                                     "(orchestrator land detection)")
                            self.conn.mav.command_long_send(
                                self.conn.target_system,
                                self.conn.target_component,
                                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                                0, 0, 21196, 0, 0, 0, 0, 0
                            )
                            landed_by_orchestrator = True
                            disarm_time = now
                            disarm_reason = "landed, force-disarmed by orchestrator"
                            # Landed after the last navigation item: the
                            # mission was flown completely (RTL landing).
                            if last_seq > 0 and reached and max(reached) >= last_seq - 1:
                                mission_complete = True
                    else:
                        on_ground_since = None

                elif mtype == "RAW_IMU":
                    if (was_airborne and disarm_time is None
                            and rel_alt is not None and rel_alt < LANDED_ALT_M
                            and msg.zacc > FLIPPED_ZACC_MIN):
                        if flipped_since is None:
                            flipped_since = now
                        elif now - flipped_since >= FLIPPED_HOLD_S:
                            log.warning(f"  Vehicle on its back on the ground "
                                        f"(zacc {msg.zacc} mG) — force disarm "
                                        f"(orchestrator flip detection)")
                            self.conn.mav.command_long_send(
                                self.conn.target_system,
                                self.conn.target_component,
                                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                                0, 0, 21196, 0, 0, 0, 0, 0
                            )
                            flipped_disarmed = True
                            disarm_time = now
                            disarm_reason = "flipped on the ground, force-disarmed by orchestrator"
                    else:
                        flipped_since = None

                elif mtype == "HEARTBEAT":
                    if (msg.type == mavutil.mavlink.MAV_TYPE_QUADROTOR
                            and msg.get_srcSystem() != 0):
                        new_mode = mavutil.mode_string_v10(msg)
                        if new_mode != mode:
                            mode = new_mode
                            mode_changes.append([now, mode])
                        armed = (msg.base_mode
                                 & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                        if (not armed and disarm_time is None
                                and len(reached) > 0
                                and now > min_flight_time):
                            disarm_time = now
                            log.info(f"  Vehicle disarmed. "
                                     f"WPs reached: {len(reached)}")

            # ArduCopter can auto-disarm after the RTL landing before the
            # land detection above fires and without reporting the RTL item
            # as reached (mission_30837): a non-crash disarm on the ground
            # after the last navigation item completes the mission as well.
            if (not mission_complete and disarm_time is not None
                    and was_airborne and last_pos is not None
                    and last_pos.relative_alt / 1000.0 < LANDED_ALT_M
                    and not str(disarm_reason or "").startswith("Crash")
                    and last_seq > 0 and reached
                    and max(reached) >= last_seq - 1):
                mission_complete = True
                log.info("  Disarmed on the ground after the last navigation "
                         "item — mission complete")

            if run_done():
                log.info(f"  Run done (mission_complete={mission_complete}, "
                         f"disarmed={disarm_time is not None}). "
                         f"WPs reached: {len(reached)}")
                return result(timed_out=False)

        # Timeout (or shutdown) — clean up attack
        if attack_proc is not None and attack_end_ts is None:
            stop_process(attack_proc, f"attack {attack_type}")
            attack_end_ts = time.time()

        log.warning(f"  Timeout. Waypoints reached: {len(reached)}")
        return result(timed_out=True)

    def write_label(self, run_id: str, start_time: float, end_time: float,
                    attack_type: str = "none", attack_start: float = None,
                    attack_end: float = None, waypoints_reached: list = None,
                    mission_success: bool = False, attack_variant: str = None,
                    flight: dict = None, wind: dict = None, notes: str = "",
                    link_loss: dict = None):
        flight = flight or {}
        label = {
            "run_id": run_id,
            "start_time": start_time,
            "end_time": end_time,
            "duration_s": end_time - start_time,
            "mission_success": mission_success,
            "waypoints_reached": waypoints_reached or [],
            "attack_type": attack_type,
            "attack_start": attack_start,
            "attack_end": attack_end,
            "attack_duration": (attack_end - attack_start) if (attack_start and attack_end) else None,
            "attack_variant": attack_variant,
            "timed_out": flight.get("timed_out"),
            "disarm_time": flight.get("disarm_time"),
            "disarm_reason": flight.get("disarm_reason"),
            "mode_changes": flight.get("mode_changes", []),
            "statustext": flight.get("statustext", []),
            "landed_by_orchestrator": flight.get("landed_by_orchestrator", False),
            "flipped_disarmed": flight.get("flipped_disarmed", False),
            "wind": wind,
            "link_loss": link_loss,
            "instance": INSTANCE or None,
            "radio_freq_mhz": RADIO_FREQ_MHZ,
            "notes": notes
        }
        label_path = self.output_dir / "phase_labels" / f"{run_id}.json"
        with open(label_path, "w") as f:
            json.dump(label, f, indent=2)
        log.info(f"[+] Label written -> {label_path}")

    def wait_ekf_ready(self, timeout=30):
        """Wait until EKF has converged."""
        log.info("[+] Waiting for EKF convergence...")
        while self.conn.recv_match(blocking=False) is not None:
            pass
        deadline = time.time() + timeout
        while time.time() < deadline:
            msg = self.conn.recv_match(
                type="EKF_STATUS_REPORT", blocking=True, timeout=2.0
            )
            if msg:
                if msg.flags & 0x0F == 0x0F:
                    log.info("EKF converged.")
                    return True
        log.warning("[?] EKF not converged — trying anyway.")
        return False

    def reset_vehicle_pose(self) -> bool:
        """Put the Gazebo model back to its upright spawn pose.

        A SITL reboot resets ArduPilot but not the Gazebo world: after a
        crash the model stays upside down (no takeoff possible), and after
        a landing away from home (failsafe, attack) the next mission would
        start there instead of at the spawn point.
        """
        try:
            r = subprocess.run(
                ["gz", "service", "-s", f"/world/{GZ_WORLD}/set_pose",
                 "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean",
                 "--timeout", "3000",
                 "--req", f'name: "{GZ_MODEL}", {GZ_SPAWN_POSE}'],
                timeout=10, capture_output=True, text=True
            )
            ok = "data: true" in r.stdout
        except Exception as e:
            log.warning(f"  Pose reset failed ({e})")
            return False
        if ok:
            log.info("[+] Vehicle reset to spawn pose")
        else:
            log.warning(f"  Pose reset failed: {r.stdout.strip()} {r.stderr.strip()}")
        return ok

    def wait_at_rest(self, timeout=REST_TIMEOUT_S):
        """Wait until the model lies still: body rates and velocity near
        zero for REST_HOLD_S. Returns False on timeout."""
        while self.conn.recv_match(blocking=False) is not None:
            pass
        t0 = time.time()
        rates = vel = None
        still_since = None
        while time.time() - t0 < timeout:
            m = self.conn.recv_match(type=["ATTITUDE", "GLOBAL_POSITION_INT"],
                                     blocking=True, timeout=1.0)
            if m is None or m.get_srcSystem() == 0:
                continue
            if m.get_type() == "ATTITUDE":
                rates = max(abs(m.rollspeed), abs(m.pitchspeed), abs(m.yawspeed))
            else:
                vel = max(abs(m.vx), abs(m.vy), abs(m.vz)) / 100.0
            if (rates is not None and vel is not None
                    and rates < REST_RATE_MAX and vel < REST_VEL_MAX):
                still_since = still_since or time.time()
                if time.time() - still_since >= REST_HOLD_S:
                    log.info(f"  Vehicle at rest after {time.time() - t0 + 2:.1f} s")
                    return True
            else:
                still_since = None
        log.warning(f"  Vehicle not at rest after {timeout:.0f} s "
                    f"(rates {rates}, vel {vel}) — resetting pose anyway")
        return False

    def upright_zacc(self, timeout=5.0):
        """Median RAW_IMU zacc in mG over a few samples (-1000 upright,
        +1000 on its back), or None if no RAW_IMU arrives."""
        while self.conn.recv_match(blocking=False) is not None:
            pass
        deadline = time.time() + timeout
        samples = []
        while time.time() < deadline and len(samples) < 5:
            m = self.conn.recv_match(type="RAW_IMU", blocking=True, timeout=1.0)
            if m is not None and m.get_srcSystem() != 0:
                samples.append(m.zacc)
        if not samples:
            return None
        return sorted(samples)[len(samples) // 2]

    def reboot_sitl(self, upright_retry=True):
        """Reset vehicle pose and SITL state between missions.

        Force-disarm first: a vehicle still hovering after a timeout
        (failsafe hold) would otherwise refuse the reboot, and the pose
        reset must not teleport a powered vehicle.
        """
        self.force_disarm()
        # After a timeout in the air the disarmed vehicle falls and tumbles;
        # set_pose keeps the model's velocity, so a reset before it lies
        # still can leave it on its back (Befund 34, 2026-10-26).
        time.sleep(2)
        self.wait_at_rest()
        self.reset_vehicle_pose()
        time.sleep(1)
        log.info("[+] Rebooting SITL...")
        if not self._send_reboot():
            log.warning("[?] SITL reboot not confirmed")
        self.conn = mavutil.mavlink_connection(self.connection)
        if not self._bind_vehicle_heartbeat():
            log.warning("[?] Only phantom heartbeat after reboot — retrying bind")
            if not self._bind_vehicle_heartbeat():
                # No vehicle on the link (radio/proxy chain down). Continuing
                # would bind to MAVProxy's phantom sysid 0 and send every
                # command into the void. Stop and let the watchdog restart
                # the stack.
                log.error("No vehicle heartbeat after reboot — stopping.")
                notify("[UAV-IDS] No vehicle heartbeat after reboot — stopping.")
                self.keep_running = False
                (self.output_dir / STOP_FLAG).touch()
                return
        log.info(f"[+] SITL rebooted, heartbeat OK "
                 f"(sys {self.conn.target_system}:{self.conn.target_component}).")
        # WORKAROUND (Befund 34): safeguard if the model still is not upright
        # after the reset; one more reset and reboot, then run_single aborts.
        zacc = self.upright_zacc()
        if zacc is not None and zacc > UPRIGHT_ZACC_MAX and upright_retry:
            log.warning(f"  Vehicle not upright after reboot (zacc {zacc} mG) "
                        f"— resetting pose and rebooting again")
            self.reboot_sitl(upright_retry=False)
            return
        # Start of the ground-phase timing (a healthy GPS wait and upload
        # alone take only ~1 s, too short to measure)
        self._ground_clock0 = self.sim_clock()

    def verify_armed(self, timeout=10):
        """Check heartbeat to verify armed state."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            msg = self.conn.recv_match(type="HEARTBEAT", blocking=True, timeout=2.0)
            if msg and msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED:
                log.info("  Armed confirmed via heartbeat.")
                return True
        log.warning("  Vehicle NOT armed.")
        return False

    def verify_flying(self, timeout=30):
        """Check if vehicle has left the ground."""
        log.info("  Verifying takeoff...")
        deadline = time.time() + timeout
        while time.time() < deadline:
            msg = self.conn.recv_match(
                type="GLOBAL_POSITION_INT", blocking=True, timeout=2.0
            )
            if msg and msg.relative_alt > 1000:
                log.info(f"  Airborne (alt={msg.relative_alt/1000:.1f}m)")
                return True
        log.warning("  Vehicle not airborne.")
        return False

    def start_link_loss(self, mission_id: str, loss: dict) -> subprocess.Popen:
        """Frame loss of this mission; raises if tc cannot be applied."""
        out = self.output_dir / LINK_LOSS_DIR
        out.mkdir(exist_ok=True)
        proc = subprocess.Popen(
            ["python3", "link_loss.py", "--interfaces", LINK_IFACES,
             "--iid-pct", str(loss["iid_pct"]),
             "--outage-pct", str(loss["outage_pct"]),
             "--cap-s", str(loss["cap_s"]), "--seed", str(loss["seed"]),
             "--log", str(out / f"{mission_id}.csv")])
        time.sleep(1)
        if proc.poll() is not None:
            raise RuntimeError(f"link_loss.py exited with {proc.returncode}")
        log.info(f"[+] Link loss on {LINK_IFACES}: {loss}")
        return proc

    def archive_run(self, mission_id: str, dest: Path):
        """Move pcap, telemetry, wind series and label of a run to dest so
        the re-flight does not mix with it."""
        dest.mkdir(parents=True, exist_ok=True)
        files = [self.output_dir / "pcap" / f"{mission_id}.pcap",
                 self.output_dir / "wind" / f"{mission_id}_wind.csv",
                 self.output_dir / "phase_labels" / f"{mission_id}.json",
                 self.output_dir / LINK_LOSS_DIR / f"{mission_id}.csv"]
        files += sorted((self.output_dir / "telemetry").glob(f"{mission_id}_*.csv"))
        for sub, pattern in ((ONBOARD_TELEMETRY_DIR, f"{mission_id}_*.csv"),
                             (ONBOARD_PCAP_DIR, f"{mission_id}.pcap")):
            onboard = sorted((self.output_dir / sub).glob(pattern))
            if onboard:
                (dest / sub).mkdir(exist_ok=True)
                for p in onboard:
                    p.rename(dest / sub / p.name)
        for p in files:
            if p.exists():
                p.rename(dest / p.name)
        log.info(f"  Run archived -> {dest}")

    def request_sim_restart(self):
        """Set the pause flag: the watchdog restarts gazebo + ardupilot once
        the orchestrator holds in wait_while_paused()."""
        (self.output_dir / PAUSE_FLAG).touch()
        log.warning("  Requested gazebo/ardupilot restart (pause flag)")

    def run_single(self, mission: dict, crashed_seeds: list = None,
                   degraded_retry: bool = False):
        mission_id = mission["mission_id"]
        crashed_seeds = crashed_seeds or []
        wind_seed = int(mission_id.split("_")[-1]) + WIND_RESEED_OFFSET * len(crashed_seeds)
        log.info(f"=== Starting {mission_id} ({mission['profile']}) ===")
        wp_path = self.output_dir / "waypoints" / mission["waypoint_file"]

        # Load full params from meta JSON
        meta_path = self.output_dir / "meta" / f"{mission_id}_params.json"
        with open(meta_path, "r") as f:
            meta = json.load(f)

        link_loss = meta.get("link_loss")
        loss_proc = None
        loss_died = False

        # Start capture
        tcpdump_proc = self.start_tcpdump(mission_id)
        tcpdump_onboard_proc = self.start_tcpdump(mission_id, ONBOARD_PCAP_IFACE, ONBOARD_PCAP_DIR)
        telemetry_proc = self.start_telemetry_logger(mission_id)
        onboard_proc = self.start_telemetry_logger(
            mission_id, ONBOARD_TELEMETRY_CONNECTION, ONBOARD_TELEMETRY_DIR,
            ONBOARD_TELEMETRY_RATE_HZ)
        time.sleep(1)

        start_time = time.time()
        success = False
        airborne = False
        reached_wps = set()

        atk_start = None
        atk_end = None
        flight = {}
        wind = None
        attack_variant = meta.get("attack_variant")
        degraded = False

        try:
            if link_loss:
                loss_proc = self.start_link_loss(mission_id, link_loss)
            self.zero_wind()
            clock0 = getattr(self, "_ground_clock0", None) or self.sim_clock()
            self._ground_clock0 = None
            ready = self.wait_for_ready()
            if ready:
                self.wait_ekf_ready(timeout=30)

                # Set params and upload AFTER SITL is ready
                self.set_params(meta["drone_params"])
                self.upload_mission(wp_path)

            rtf = self.ground_rtf(clock0)
            if rtf is not None and rtf < GROUND_RTF_MIN:
                raise SimDegraded(f"ground phase sim/wall {rtf:.2f} < {GROUND_RTF_MIN}")
            if not ready:
                # A nearly stalled sim may send no GLOBAL_POSITION_INT within
                # sim_clock's timeout, so the ground phase is not measurable;
                # treat it as degraded too (HP mission_30626, 2026-10-14).
                if rtf is None:
                    raise SimDegraded("no GPS fix, ground phase not measurable")
                raise RuntimeError("No GPS fix")
            offset = self.start_offset_m()
            if offset is not None:
                log.info(f"  Start offset from spawn point {offset:.1f} m")
                if offset > START_OFFSET_MAX_M:
                    raise SimDegraded(f"start offset {offset:.1f} m > {START_OFFSET_MAX_M} m")
            # WORKAROUND (Befund 34): force-arm skips the prearm attitude
            # check, so a model on its back arms and only the takeoff fails.
            zacc = self.upright_zacc()
            if zacc is not None and zacc > UPRIGHT_ZACC_MAX:
                raise SimDegraded(f"vehicle not upright (zacc {zacc} mG)")

            self.set_mode("GUIDED")
            if not self.arm():
                raise RuntimeError("Arming failed")
            if not self.verify_armed():
                raise RuntimeError("Vehicle not armed")
            # Takeoff in GUIDED first to prevent auto-disarm
            self.takeoff(15)
            if not self.verify_flying():
                raise RuntimeError("Takeoff failed")
            airborne = True

            # Apply wind only after a successful takeoff. Applying it before
            # (at mission start) made the vehicle fight the wind during the
            # vertical GUIDED climb, which the more aggressive drone presets
            # could not complete under moderate/gusty wind -> "Takeoff failed".
            # Wind is still active for the whole waypoint mission and the
            # attack window (attacks fire mid-flight), only the ~12 s takeoff
            # is calm.
            wind = self.start_wind(mission_id, meta["wind_params"],
                                   meta["wind_direction_deg"], seed=wind_seed)
            if crashed_seeds:
                wind["crashed_seeds"] = crashed_seeds

            # Now switch to AUTO — mission continues from WP2
            self.set_mode("AUTO")

            # Attack scheduling
            attack_type = meta.get("attack_type", "none")
            attack_start_offset = None
            attack_duration = None

            if attack_type != "none":
                # Deterministic schedule from per-mission attack_seed (meta):
                # start 60-180s after first WP, duration 15-60s. Falls back to
                # the global RNG if no seed is present. Seed may be an int or a
                # hex string.
                seed = meta.get("attack_seed")
                if isinstance(seed, str):
                    seed = int(seed, 16)
                rng = random.Random(seed) if seed is not None else random
                # Offset/duration kept short so the attack reliably fires within
                # even the shortest missions (a rectangle flies ~120s after the
                # first WP); offset+duration <= 85s leaves a normal window before
                # (min 60s flight is enforced) and after the attack.
                attack_start_offset = rng.uniform(15, 45)
                attack_duration = rng.uniform(15, 40)
                # Spoofing drift-rate study (2026-11-22): variant "lua:rate=<m/s>:target=<m>" fixes the offset the
                # attacker reaches; the duration follows as target / rate (start offset still from the seed).
                if attack_variant and str(attack_variant).startswith("lua:"):
                    kv = dict(x.split("=") for x in str(attack_variant)[4:].split(":"))
                    attack_duration = float(kv["target"]) / float(kv["rate"])
                log.info(f"  Attack scheduled: {attack_type}, "
                         f"offset={attack_start_offset:.0f}s, "
                         f"duration={attack_duration:.0f}s "
                         f"(seed={seed})")

            mission_timeout = self.estimate_mission_timeout(wp_path, meta)
            flight = self.wait_mission_complete(
                timeout=mission_timeout,
                attack_type=attack_type,
                attack_start_offset=attack_start_offset,
                attack_duration=attack_duration,
                mission_id=mission_id,
                attack_variant=attack_variant
            )
            success = flight["mission_complete"]
            reached_wps = flight["reached"]
            atk_start = flight["attack_start"]
            atk_end = flight["attack_end"]

            if not success:
                log.warning(f"  Mission {mission_id} did not complete cleanly")
        except SimDegraded as e:
            degraded = True
            log.error(f"Run {mission_id} aborted, simulation degraded: {e}")
        except Exception as e:
            log.error(f"Run {mission_id} failed: {e}")
        finally:
            end_time = time.time()
            try:
                self.stop_wind()
            except Exception as e:
                log.error(f"  Could not reset wind: {e}")
            if loss_proc is not None:
                loss_died = loss_proc.poll() is not None
                stop_process(loss_proc, "link loss")
            stop_process(tcpdump_proc, "tcpdump")
            stop_process(tcpdump_onboard_proc, "on-board tcpdump")
            stop_process(telemetry_proc, "telemetry logger")
            stop_process(onboard_proc, "on-board telemetry logger")
            notes = ""
            if crashed_seeds:
                notes = (f"re-flown with wind seed {wind_seed} after crash "
                         f"with seed(s) {crashed_seeds}")
            if degraded_retry:
                notes = "; ".join(filter(None, [notes, "re-flown after degraded simulation"]))
            self.write_label(mission_id, start_time, end_time,
                             attack_type=meta.get("attack_type", "none"),
                             attack_start=atk_start,
                             attack_end=atk_end,
                             waypoints_reached=sorted(reached_wps),
                             mission_success=success,
                             attack_variant=attack_variant,
                             flight=flight, wind=wind, notes=notes,
                             link_loss=link_loss)
            # For attack runs a flight that got airborne and actually fired the
            # attack is valid data even if it never completed cleanly — the
            # failsafe/hold/termination is the attack effect, not a sim failure.
            # Only genuine pre-flight errors (arming/takeoff/GPS) count as
            # failures and toward the consecutive-failure stop.
            run_attack_type = meta.get("attack_type", "none")
            if run_attack_type != "none":
                run_valid = airborne and atk_start is not None
            else:
                run_valid = success
            if loss_died:
                log.error("  link_loss.py ended during the mission")
                run_valid = False

            crashed = str(flight.get("disarm_reason") or "").startswith("Crash")
            reflight = (run_attack_type == "none" and crashed
                        and not crashed_seeds and self.keep_running)
            if degraded:
                self.request_sim_restart()
            redo = degraded and not degraded_retry and self.keep_running
            if redo:
                # Neither completed nor failed: archive, gazebo restart, fly again below
                log.warning(f"  {mission_id} re-flown after the gazebo restart")
                self.archive_run(mission_id, self.output_dir / DEGRADED_RUNS_DIR
                                 / f"{mission_id}_{int(start_time)}")
            elif reflight:
                # Neither completed nor failed: archive and fly again below
                log.warning(f"  {mission_id} crashed with wind seed {wind_seed} "
                            f"— re-flying once with seed "
                            f"{wind_seed + WIND_RESEED_OFFSET}")
                self.archive_run(mission_id, self.output_dir / CRASHED_RUNS_DIR
                                 / f"{mission_id}_seed{wind_seed}")
            else:
                status = "completed" if run_valid else "failed"
                self.update_manifest_status(mission_id, status)
                log.info(f"=== {mission_id} {status} ({end_time - start_time:.1f}s) ===")

                if run_valid:
                    self.consecutive_failures = 0
                else:
                    self.consecutive_failures += 1
                    notify(f"[UAV-IDS] {mission_id} FAILED: "
                           f"{self.consecutive_failures} consecutive failures")
                    if self.consecutive_failures >= 5:
                        notify("[UAV-IDS] 5 consecutive failures — stopping orchestrator.")
                        log.error("5 consecutive failures — stopping.")
                        self.keep_running = False
                        (self.output_dir / STOP_FLAG).touch()

            # After a degraded run the SITL is rebooted on resume instead
            if self.keep_running and not degraded:
                self.reboot_sitl()

        if redo:
            self.wait_while_paused()
            if self.keep_running:
                self.run_single(mission, crashed_seeds=crashed_seeds,
                                degraded_retry=True)
        elif reflight and self.keep_running:
            self.wait_while_paused()
            if self.keep_running:
                self.run_single(mission, crashed_seeds=crashed_seeds + [wind_seed],
                                degraded_retry=degraded_retry)

    def wait_while_paused(self):
        """Hold between missions while the watchdog's pause flag exists,
        then reboot the SITL (gazebo/ardupilot may have been restarted)."""
        flag = self.output_dir / PAUSE_FLAG
        if not flag.exists():
            return
        log.info("Paused (watchdog flag) — waiting")
        while flag.exists() and self.keep_running:
            time.sleep(2)
        if self.keep_running:
            log.info("Resumed — rebooting SITL")
            self.reboot_sitl()

    def run(self):
        """Iterate manifest, skip completed/failed, run pending missions."""
        
        stop_flag = self.output_dir / STOP_FLAG
        if stop_flag.exists():
            log.error("Stop flag found — previous run had 5 consecutive failures. "
                      f"Delete {STOP_FLAG} to resume.")
            notify("[UAV-IDS] Stop flag present — orchestrator not starting.")
            return
        
        self.connect()
        # Start from a clean state (upright at the spawn point, fresh SITL),
        # whatever the previous run or a watchdog restart left behind.
        self.reboot_sitl()
        if not self.keep_running:
            return

        idle_since = None
        while self.keep_running:
            with open(self.manifest_path, "r", newline="") as f:
                missions = list(csv.DictReader(f))
            pending = [m for m in missions if m["status"] == "pending"]
            if pending:
                if idle_since is not None:
                    # The sim sat idle; start the next pass from a fresh SITL
                    idle_since = None
                    self.reboot_sitl()
                    if not self.keep_running:
                        break
                self.run_pass(missions, pending)
                continue
            now = time.time()
            if idle_since is None:
                idle_since = next_idle_log = now
                log.info("All pending missions processed — idle, polling the "
                         "manifest")
            if now >= next_idle_log:
                next_idle_log += IDLE_LOG_S
                log.info(f"  Idle for {(now - idle_since) / 60:.0f} min, "
                         f"no pending missions")
            # A low-RTF pause flag of the watchdog waits for "Paused"
            self.wait_while_paused()
            time.sleep(IDLE_POLL_S)

    def run_pass(self, missions: list, pending: list):
        """Fly the pending missions of one manifest read; missions set back
        to pending meanwhile are picked up by the next pass."""
        total = len(missions)
        done = total - len(pending)
        log.info(f"Manifest: {total} missions, {done} completed, "
                 f"{len(pending)} pending")

        notify(f"[UAV-IDS] Orchestrator started: {len(pending)} pending missions")

        completed_count = 0
        failed_count = 0
        for i, mission in enumerate(pending):
            if not self.keep_running:
                log.info("Interrupted — exiting.")
                notify(f"[UAV-IDS] Interrupted after {completed_count} completed, "
                       f"{failed_count} failed")
                break
            self.wait_while_paused()
            if not self.keep_running:
                continue
            log.info(f"[{done + i + 1}/{total}] Next: {mission['mission_id']}")
            self.run_single(mission)

            # Track counts
            if self.consecutive_failures == 0:
                completed_count += 1
            else:
                failed_count += 1

            # Progress notification every 100 missions
            processed = completed_count + failed_count
            if processed % 100 == 0:
                notify(f"[UAV-IDS] Progress: {processed}/{len(pending)} processed "
                       f"({completed_count} ok, {failed_count} failed)")

            time.sleep(2)

        notify(f"[UAV-IDS] Orchestrator finished: {completed_count} completed, "
               f"{failed_count} failed")
        log.info("Pass done.")


def main():
    parser = argparse.ArgumentParser(
        description="UAV IDS dataset generation orchestrator"
    )
    parser.add_argument(
        "--manifest", type=Path, required=True,
        help="Path to missions_manifest.csv"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("./dataset"),
        help="Dataset root directory (default: ./dataset)"
    )
    parser.add_argument(
        "--connection", default="udpin:127.0.0.1:14552",
        help="MAVLink connection string (default: udpin:127.0.0.1:14552)"
    )
    args = parser.parse_args()

    orchestrator = Orchestrator(
        output_dir=args.output,
        manifest_path=args.manifest,
        connection=args.connection
    )

    signal.signal(
        signal.SIGTERM,
        lambda *_: setattr(orchestrator, "keep_running", False)
    )
    signal.signal(
        signal.SIGINT,
        lambda *_: setattr(orchestrator, "keep_running", False)
    )

    orchestrator.run()


if __name__ == "__main__":
    main()