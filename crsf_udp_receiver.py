#!/usr/bin/env python3
"""Listen for CRSF telemetry over UDP and print decoded values.

Supports two output modes:
- simple: print every decoded CRSF transmission
- watch: keep a live field list and refresh only when a field changes/adds
"""

from __future__ import annotations

import argparse
import math
import os
import socket
import struct
import sys
import time
from collections import OrderedDict
from typing import Dict, Optional


MSP_FUNC_ELRS_BACKPACK_CRSF_TLM = 0x11
CRSF_POLY = 0xD5

CRSF_FRAMETYPE_GPS = 0x02
CRSF_FRAMETYPE_BATTERY = 0x08
CRSF_FRAMETYPE_LINK_STATS = 0x14
CRSF_FRAMETYPE_ATTITUDE = 0x1E
CRSF_FRAMETYPE_FLIGHT_MODE = 0x21

TX_POWER_MAP_MW = {
    0: 0,
    1: 10,
    2: 25,
    3: 100,
    4: 500,
    5: 1000,
    6: 2000,
    7: 250,
    8: 50,
}


def crc8_dvb_s2_step(crc: int, value: int) -> int:
    crc ^= value
    for _ in range(8):
        if crc & 0x80:
            crc = ((crc << 1) ^ CRSF_POLY) & 0xFF
        else:
            crc = (crc << 1) & 0xFF
    return crc


def crc8_dvb_s2(data: bytes) -> int:
    crc = 0
    for b in data:
        crc = crc8_dvb_s2_step(crc, b)
    return crc


def to_i8(value: int) -> int:
    return struct.unpack("b", bytes([value & 0xFF]))[0]


def parse_msp_v2(packet: bytes) -> Optional[Dict]:
    # MSPv2 native: '$' 'X' '<|>' + 5-byte header + payload + crc
    if len(packet) < 9:
        return None
    if packet[0] != 0x24 or packet[1] != 0x58:
        return None
    if packet[2] not in (0x3C, 0x3E, 0x21):
        return None

    payload_size = packet[6] | (packet[7] << 8)
    total = 3 + 5 + payload_size + 1
    if len(packet) < total:
        return None

    frame = packet[:total]
    calc_crc = crc8_dvb_s2(frame[3:-1])
    recv_crc = frame[-1]
    if calc_crc != recv_crc:
        return None

    function = frame[4] | (frame[5] << 8)
    payload = frame[8:-1]
    return {
        "function": function,
        "payload": payload,
        "frame_len": total,
    }


def parse_crsf_frame(data: bytes) -> Optional[Dict]:
    if len(data) < 4:
        return None

    frame_size = data[1]  # payload + type + crc
    total_len = frame_size + 2
    if total_len < 4 or len(data) < total_len:
        return None

    frame = data[:total_len]
    address = frame[0]
    frame_type = frame[2]
    payload = frame[3:-1]
    recv_crc = frame[-1]
    calc_crc = crc8_dvb_s2(frame[2:-1])  # type + payload
    if calc_crc != recv_crc:
        return None

    return {
        "address": address,
        "type": frame_type,
        "payload": payload,
        "frame_len": total_len,
    }


def decode_link_stats(payload: bytes) -> OrderedDict[str, str]:
    out: OrderedDict[str, str] = OrderedDict()
    if len(payload) < 10:
        out["LnkErr"] = f"short({len(payload)})"
        return out

    power_raw = payload[6]
    power_mw = TX_POWER_MAP_MW.get(power_raw)
    power_text = f"{power_mw}mW" if power_mw is not None else str(power_raw)

    out["1RSS"] = f"{to_i8(payload[0])}dB"
    out["2RSS"] = f"{to_i8(payload[1])}dB"
    out["RQly"] = f"{payload[2]}%"
    out["RSNR"] = f"{to_i8(payload[3])}dB"
    out["Ant"] = str(payload[4])
    out["RFMD"] = str(payload[5])
    out["TPWR"] = power_text
    out["TRSS"] = f"{to_i8(payload[7])}dB"
    out["TQly"] = f"{payload[8]}%"
    out["TSNR"] = f"{to_i8(payload[9])}dB"
    return out


def decode_battery(payload: bytes) -> OrderedDict[str, str]:
    out: OrderedDict[str, str] = OrderedDict()
    if len(payload) < 8:
        out["BatErr"] = f"short({len(payload)})"
        return out

    voltage = int.from_bytes(payload[0:2], "big") / 10.0
    current = int.from_bytes(payload[2:4], "big") / 10.0
    capacity = (payload[4] << 16) | (payload[5] << 8) | payload[6]
    remaining = payload[7]

    out["BattV"] = f"{voltage:.1f}V"
    out["Curr"] = f"{current:.1f}A"
    out["Capa"] = f"{capacity}mAh"
    out["BRem"] = f"{remaining}%"
    return out


def decode_gps(payload: bytes) -> OrderedDict[str, str]:
    out: OrderedDict[str, str] = OrderedDict()
    if len(payload) < 15:
        out["GpsErr"] = f"short({len(payload)})"
        return out

    lat = struct.unpack(">i", payload[0:4])[0] / 1e7
    lon = struct.unpack(">i", payload[4:8])[0] / 1e7
    speed = int.from_bytes(payload[8:10], "big") / 10.0
    heading = int.from_bytes(payload[10:12], "big") / 10.0
    altitude = int.from_bytes(payload[12:14], "big") - 1000
    sats = payload[14]

    out["GLat"] = f"{lat:.7f}"
    out["GLon"] = f"{lon:.7f}"
    out["GSpd"] = f"{speed:.1f}km/h"
    out["GHdg"] = f"{heading:.1f}deg"
    out["GAlt"] = f"{altitude}m"
    out["GSat"] = str(sats)
    return out


def decode_attitude(payload: bytes) -> OrderedDict[str, str]:
    out: OrderedDict[str, str] = OrderedDict()
    if len(payload) < 6:
        out["AttErr"] = f"short({len(payload)})"
        return out

    pitch_raw = struct.unpack(">h", payload[0:2])[0]
    roll_raw = struct.unpack(">h", payload[2:4])[0]
    yaw_raw = struct.unpack(">h", payload[4:6])[0]

    pitch_deg = math.degrees(pitch_raw / 10000.0)
    roll_deg = math.degrees(roll_raw / 10000.0)
    yaw_deg = math.degrees(yaw_raw / 10000.0)

    out["Pitch"] = f"{pitch_deg:.2f}deg"
    out["Roll"] = f"{roll_deg:.2f}deg"
    out["Yaw"] = f"{yaw_deg:.2f}deg"
    return out


def decode_flight_mode(payload: bytes) -> OrderedDict[str, str]:
    out: OrderedDict[str, str] = OrderedDict()
    mode = payload.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
    if not mode:
        mode = payload.hex()
    out["FM"] = mode
    return out


def frame_type_name(frame_type: int) -> str:
    if frame_type == CRSF_FRAMETYPE_LINK_STATS:
        return "LINK_STATS"
    if frame_type == CRSF_FRAMETYPE_BATTERY:
        return "BATTERY"
    if frame_type == CRSF_FRAMETYPE_GPS:
        return "GPS"
    if frame_type == CRSF_FRAMETYPE_ATTITUDE:
        return "ATTITUDE"
    if frame_type == CRSF_FRAMETYPE_FLIGHT_MODE:
        return "FLIGHT_MODE"
    return f"0x{frame_type:02X}"


def decode_crsf_fields(frame_type: int, payload: bytes) -> OrderedDict[str, str]:
    if frame_type == CRSF_FRAMETYPE_LINK_STATS:
        return decode_link_stats(payload)
    if frame_type == CRSF_FRAMETYPE_BATTERY:
        return decode_battery(payload)
    if frame_type == CRSF_FRAMETYPE_GPS:
        return decode_gps(payload)
    if frame_type == CRSF_FRAMETYPE_ATTITUDE:
        return decode_attitude(payload)
    if frame_type == CRSF_FRAMETYPE_FLIGHT_MODE:
        return decode_flight_mode(payload)

    out: OrderedDict[str, str] = OrderedDict()
    out["CType"] = f"0x{frame_type:02X}"
    out["CLen"] = str(len(payload))
    out["CHex"] = payload.hex()
    return out


def decode_datagram(data: bytes) -> Optional[Dict]:
    # Preferred path: MSPv2 frame with function 0x11 carrying CRSF bytes in payload
    msp = parse_msp_v2(data)
    transport = "raw"
    crsf_bytes = data

    if msp is not None:
        if msp["function"] != MSP_FUNC_ELRS_BACKPACK_CRSF_TLM:
            return None
        transport = "msp"
        crsf_bytes = msp["payload"]

    crsf = parse_crsf_frame(crsf_bytes)
    if crsf is None:
        return None

    ftype = crsf["type"]
    fields = decode_crsf_fields(ftype, crsf["payload"])
    return {
        "transport": transport,
        "address": crsf["address"],
        "type": frame_type_name(ftype),
        "fields": fields,
    }


def clear_console() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def render_watch(bind_addr: str, port: int, fields: OrderedDict[str, str], last_meta: str) -> None:
    clear_console()
    print(f"CRSF UDP receiver (watch) on {bind_addr}:{port}")
    if last_meta:
        print(last_meta)
    print("-" * 48)
    if not fields:
        print("Waiting for CRSF telemetry...")
        return

    for idx, (name, value) in enumerate(fields.items(), start=1):
        print(f"{idx}: {name} [{value}]")


def run_simple(sock: socket.socket, bind_addr: str, port: int, debug: bool) -> None:
    print(f"Listening on {bind_addr}:{port} (simple mode)")
    while True:
        data, addr = sock.recvfrom(4096)
        decoded = decode_datagram(data)
        if decoded is None:
            if debug:
                now = time.strftime("%H:%M:%S")
                print(f"{now} {addr[0]}:{addr[1]} undecoded len={len(data)} hex={data[:40].hex()}")
            continue

        now = time.strftime("%H:%M:%S")
        field_text = " ".join(f"{k}[{v}]" for k, v in decoded["fields"].items())
        print(
            f"{now} {addr[0]}:{addr[1]} {decoded['transport']} "
            f"addr=0x{decoded['address']:02X} {decoded['type']} {field_text}"
        )


def run_watch(sock: socket.socket, bind_addr: str, port: int) -> None:
    fields: OrderedDict[str, str] = OrderedDict()
    last_meta = ""
    render_watch(bind_addr, port, fields, last_meta)

    while True:
        data, addr = sock.recvfrom(4096)
        decoded = decode_datagram(data)
        if decoded is None:
            continue

        changed = False
        for key, value in decoded["fields"].items():
            if key not in fields:
                fields[key] = value
                changed = True
            elif fields[key] != value:
                fields[key] = value
                changed = True

        if changed:
            ts = time.strftime("%H:%M:%S")
            last_meta = (
                f"Last update: {ts} from {addr[0]}:{addr[1]} "
                f"({decoded['transport']} addr=0x{decoded['address']:02X} {decoded['type']})"
            )
            render_watch(bind_addr, port, fields, last_meta)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Receive and decode CRSF telemetry over UDP (MSP-encapsulated or raw)."
    )
    parser.add_argument(
        "--mode",
        choices=("simple", "watch"),
        default="simple",
        help="simple: print every frame, watch: live-updating field list",
    )
    parser.add_argument(
        "--bind",
        default="0.0.0.0",
        help="local bind address (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=14550,
        help="UDP port to listen on (default: 14550)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="print undecoded UDP packets in simple mode",
    )
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((args.bind, args.port))

    try:
        if args.mode == "simple":
            run_simple(sock, args.bind, args.port, args.debug)
        else:
            run_watch(sock, args.bind, args.port)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        sock.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
