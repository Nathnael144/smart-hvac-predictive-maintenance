#!/usr/bin/env python3
# Smart HVAC Predictive Maintenance - Internet of Things and Big Data, KBTU
# Team: Mengist Biresaw Nathnael, Amir Baimagambetov, Artur Knauer, Rakhimzhan Sadykov
"""
Production IIoT Edge Gateway for Smart HVAC Predictive Maintenance (Module II)
- Polls FCU / PLC telemetry at 10 Hz (100 ms)
- Applies Physics-Informed Feature Engineering & Intra-Cluster MAD Z-Score Screening
- Applies Report-by-Exception (RbyE) Deadband Filtering + 25-Byte Binary Struct Packing
- Streams over persistent MQTT TCP socket (QoS 0) to Eclipse Mosquitto Broker
"""
import os, time, struct, math, random, logging
try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s [EDGE] %(message)s")

BROKER_HOST = os.getenv("MQTT_BROKER", "localhost")
BROKER_PORT = int(os.getenv("MQTT_PORT", "1883"))
TOPIC = "hvac/fcu/telemetry/bin"
UNIT_ID = int(os.getenv("FCU_UNIT_ID", "101"))

# 25-byte little-endian binary payload
STRUCT_FMT = "<IfffffB"  # unit_id(4B), T_ret(4B), T_sup(4B), Q_air(4B), P_fan(4B), u_vlv(4B), alert_flag(1B)
DEADBAND_TEMP = 0.45
DEADBAND_SFP = 0.03
MAD_Z_TRIGGER = 2.20

# Healthy baseline statistics (from maintenance-verified cluster calibration)
BASE_MED = {"dT": 8.80, "SFP": 0.273}
BASE_MAD = {"dT": 0.32, "SFP": 0.012}

def mqtt_publish_size(topic: str, payload_len: int) -> int:
    """
    Bytes of one MQTT 3.1.1 QoS 0 PUBLISH packet: 1 type byte + 1-4 length bytes
    + 2-byte topic length + topic + payload. TCP/IP headers are not included.
    """
    remaining = 2 + len(topic.encode("utf-8")) + payload_len
    length_bytes = 1
    while remaining >= 128 ** length_bytes:
        length_bytes += 1
    return 1 + length_bytes + remaining

def compute_mad_z(t_ret, t_sup, q_air, p_fan):
    dt_air = abs(t_ret - t_sup)
    sfp = p_fan / max(q_air, 1.0)
    z_dt = 0.6745 * abs(dt_air - BASE_MED["dT"]) / BASE_MAD["dT"]
    z_sfp = 0.6745 * abs(sfp - BASE_MED["SFP"]) / BASE_MAD["SFP"]
    return max(z_dt, z_sfp), sfp

def _create_mqtt_client(client_id: str):
    """Creates a paho-mqtt client compatible with both v1.x and v2.x APIs."""
    if hasattr(mqtt, "CallbackAPIVersion"):
        return mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION1,
            client_id=client_id,
            clean_session=False,
        )
    return mqtt.Client(client_id=client_id, clean_session=False)


def read_sensors(c, fault):
    """Simulates one sensor reading at cycle c. fault is "none" or "filter"."""
    t_ret = 23.0 + 0.15 * math.sin(c / 15.0) + random.gauss(0, 0.08)
    t_sup = 14.2 + random.gauss(0, 0.06)
    q_air = 600.0 + random.gauss(0, 6.0)
    p_fan = 164.0 + random.gauss(0, 2.0)
    u_vlv = 45.0 + random.gauss(0, 1.0)

    # A blocked filter lets less air through, so the fan needs more power
    if fault == "filter":
        q_air -= 210.0  # about 390 CFM
        p_fan += 70.0   # about 234 W

    # Inject critical thermal/aerodynamic anomaly spikes at cycles 60, 140, 220
    if c in (60, 140, 220):
        t_ret += 15.5
        q_air -= 190.0
        p_fan += 52.0
    return t_ret, t_sup, q_air, p_fan, u_vlv


def run_gateway(cycles=300, poll_interval=0.1, dry_run=False, units=1, fault="none"):
    client = None
    if mqtt and not dry_run:
        client = _create_mqtt_client(f"edge_fcu_{UNIT_ID}")
        try:
            client.connect(BROKER_HOST, BROKER_PORT, keepalive=60)
            client.loop_start()
            logging.info(f"Connected to MQTT Broker {BROKER_HOST}:{BROKER_PORT}")
        except Exception as e:
            logging.warning(f"MQTT unavailable ({e}); running in local benchmark mode.")
            client = None

    unit_ids = [UNIT_ID + i for i in range(units)]  # e.g. 101, 102, 103
    last_sent = {}  # unit_id -> (t_ret, sfp) of the last reading that unit sent
    sent_pkts, total_bytes = 0, 0

    for c in range(1, cycles + 1):
        for unit_id in unit_ids:
            # Only the first unit gets the fault, so it can be compared with healthy units
            unit_fault = fault if unit_id == unit_ids[0] else "none"
            t_ret, t_sup, q_air, p_fan, u_vlv = read_sensors(c, unit_fault)
            z_mad, sfp = compute_mad_z(t_ret, t_sup, q_air, p_fan)
            alert_flag = 1 if z_mad > MAD_Z_TRIGGER else 0

            # Report-by-Exception (RbyE) + Anomaly Override:
            # send the first reading, every alert, and every clear change
            if unit_id not in last_sent:
                should_send = True
            else:
                last_t_ret, last_sfp = last_sent[unit_id]
                should_send = (
                    alert_flag == 1
                    or abs(t_ret - last_t_ret) >= DEADBAND_TEMP
                    or abs(sfp - last_sfp) >= DEADBAND_SFP
                )

            if should_send:
                payload = struct.pack(STRUCT_FMT, unit_id, t_ret, t_sup, q_air, p_fan, u_vlv, alert_flag)
                if client:
                    client.publish(TOPIC, payload, qos=0)
                sent_pkts += 1
                pkt_bytes = mqtt_publish_size(TOPIC, len(payload))
                total_bytes += pkt_bytes
                last_sent[unit_id] = (t_ret, sfp)
                if alert_flag:
                    logging.warning(f"Unit {unit_id} | Cycle {c:03d} | ANOMALY (Z_MAD={z_mad:.2f}) -> Sent {pkt_bytes}B MQTT packet")

        time.sleep(poll_interval)

    readings = cycles * units
    legacy_bytes = readings * 442
    bw_saved = (1.0 - total_bytes / legacy_bytes) * 100.0
    logging.info(f"Done: {sent_pkts}/{readings} packets sent | Wire Traffic: {total_bytes} B vs {legacy_bytes} B (-{bw_saved:.2f}%)")
    if client:
        client.loop_stop()
        client.disconnect()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Production IIoT Edge Gateway")
    parser.add_argument("--cycles", type=int, default=100, help="Number of polling cycles")
    parser.add_argument("--interval", type=float, default=0.05, help="Poll interval in seconds")
    parser.add_argument("--dry-run", action="store_true", help="Run locally without MQTT broker")
    parser.add_argument("--units", type=int, default=1, help="Number of simulated units")
    parser.add_argument("--fault", choices=["none", "filter"], default="none", help="Fault simulated in the first unit")
    args = parser.parse_args()
    if args.units < 1:
        parser.error("--units must be at least 1")
    run_gateway(cycles=args.cycles, poll_interval=args.interval, dry_run=args.dry_run or (mqtt is None),
                units=args.units, fault=args.fault)
