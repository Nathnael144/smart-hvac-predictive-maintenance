#!/usr/bin/env python3
# Smart HVAC Predictive Maintenance - Internet of Things and Big Data, KBTU
# Team: Mengist Biresaw Nathnael, Amir Baimagambetov, Artur Knauer, Rakhimzhan Sadykov
"""
Production Asynchronous Cloud Big Data Consumer (Modules III & V)
- Subscribes to binary MQTT telemetry from Edge Gateways (25-byte payload)
- Decouples ingestion from storage: the MQTT callback only fills a bounded RAM queue,
  and a separate writer thread sends micro-batches to InfluxDB
- While InfluxDB is down, overflow goes to a disk file that is replayed after recovery

Delivery guarantee: records accepted by this process survive an InfluxDB outage and a normal
stop (SIGTERM / Ctrl+C). MQTT QoS 0 messages lost before they arrive here, and records still
in RAM during a hard kill or power loss, are not covered.
"""
import os, time, struct, json, logging, math, signal, tempfile, threading
import urllib.error, urllib.parse, urllib.request
from collections import deque
from itertools import islice
try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s [CLOUD] %(message)s")

BROKER_HOST = os.getenv("MQTT_BROKER", "localhost")
BROKER_PORT = int(os.getenv("MQTT_PORT", "1883"))
TOPIC = "hvac/fcu/telemetry/bin"
INFLUX_URL = os.getenv("INFLUX_URL", "http://localhost:8086")
INFLUX_DB = os.getenv("INFLUX_DB", "hvac_pdm")
INFLUX_TIMEOUT_S = 3.0
SPILLOVER_FILE = os.getenv("SPILLOVER_PATH", os.path.join(tempfile.gettempdir(), "hvac_spillover.jsonl"))
STRUCT_FMT = "<IfffffB"
MAX_RAM_QUEUE = 120
BATCH_SIZE = 25
FLUSH_INTERVAL_S = 2.0  # Report-by-Exception sends few packets, so partial batches are flushed on a timer
FLOAT_FIELDS = ("T_ret", "T_sup", "Q_air", "P_fan", "u_vlv", "SFP")

_last_ts_ns = 0


class RejectedBatch(Exception):
    """InfluxDB refused the data itself (HTTP 400), so sending it again cannot succeed."""


def unpack_record(payload: bytes) -> dict:
    """Turns one 25-byte MQTT payload into a record and adds a unique timestamp."""
    global _last_ts_ns
    unit_id, t_ret, t_sup, q_air, p_fan, u_vlv, alert_flag = struct.unpack(STRUCT_FMT, payload)
    # InfluxDB overwrites points that share a series and timestamp, so timestamps must be unique.
    # A record keeps its timestamp in RAM and on disk, which makes resending it harmless.
    _last_ts_ns = max(time.time_ns(), _last_ts_ns + 1)
    return {
        "ts_ns": _last_ts_ns,
        "unit_id": unit_id,
        "T_ret": round(t_ret, 3),
        "T_sup": round(t_sup, 3),
        "Q_air": round(q_air, 2),
        "P_fan": round(p_fan, 2),
        "u_vlv": round(u_vlv, 2),
        "SFP": round(p_fan / max(q_air, 1.0), 4),
        "alert_flag": int(alert_flag)
    }


def to_line_protocol(rec: dict) -> str:
    """Formats one record as text in the InfluxDB line protocol."""
    # InfluxDB has no NaN/Inf, so a failed sensor reading is left out of the point
    fields = [f"{k}={float(rec[k])}" for k in FLOAT_FIELDS if math.isfinite(rec[k])]
    fields.append(f"alert_flag={int(rec['alert_flag'])}i")
    return f"fcu_telemetry,unit_id={int(rec['unit_id'])} {','.join(fields)} {int(rec['ts_ns'])}"


def flush_batch_to_tsdb(batch: list) -> bool:
    """Writes one micro-batch to InfluxDB. Returns False if it should be retried later."""
    url = f"{INFLUX_URL}/write?" + urllib.parse.urlencode({"db": INFLUX_DB, "precision": "ns"})
    body = "\n".join(to_line_protocol(r) for r in batch).encode("utf-8")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=body, method="POST"), timeout=INFLUX_TIMEOUT_S):
            pass
    except urllib.error.HTTPError as e:
        if e.code == 400:
            raise RejectedBatch(e.read().decode("utf-8", "replace")[:300]) from e
        logging.warning(f"InfluxDB write failed (HTTP {e.code}); will retry")
        return False
    except OSError as e:  # connection refused, timeout, DNS failure
        logging.warning(f"InfluxDB unreachable ({e}); will retry")
        return False
    logging.info(f"Micro-Batch INSERT -> {len(batch)} records written to InfluxDB (Alerts: {sum(r['alert_flag'] for r in batch)})")
    return True


class TelemetryBuffer:
    """
    Bounded RAM queue with disk spillover and replay.
    add() may be called from any thread; flush() and close() must be called from one thread at a time.
    """

    def __init__(self, write_batch, spill_path: str, max_ram: int = MAX_RAM_QUEUE, batch_size: int = BATCH_SIZE):
        self.write_batch = write_batch
        self.spill_path = spill_path
        self.replay_path = spill_path + ".replay"      # overflow currently being sent to the database
        self.rejected_path = spill_path + ".rejected"  # unusable records, kept for inspection
        self.max_ram, self.batch_size = max_ram, batch_size
        self.ram = deque()
        self.lock = threading.Lock()
        self.batch_ready = threading.Event()
        self.stopping = threading.Event()  # makes a running flush() return after its current batch
        self.db_ok = True
        self.replayed_lines = 0
        self.spilled = self.written = 0

    def add(self, rec: dict) -> None:
        """Stores one record in RAM, or on disk when RAM is full."""
        with self.lock:
            if len(self.ram) < self.max_ram:
                self.ram.append(rec)
            else:
                # Bounded RAM protection: spill excess records to disk
                self._append(self.spill_path, [json.dumps(rec)])
                self.spilled += 1
                if self.spilled % 50 == 1:
                    logging.warning(f"RAM cap reached -> spilling to disk ({self.spilled} records so far)")
            if len(self.ram) >= self.batch_size:
                self.batch_ready.set()

    def flush(self) -> bool:
        """Writes everything buffered (RAM first, then disk). Returns False if the database is unavailable."""
        self.batch_ready.clear()
        while True:
            with self.lock:
                batch = list(islice(self.ram, self.batch_size))
            if not batch:
                return self._replay_disk()
            if not self._write(batch):
                return False
            with self.lock:  # remove records only after the database has accepted them
                for _ in batch:
                    self.ram.popleft()

    def close(self) -> None:
        """Final flush if the database is up; anything unsent is saved to disk for the next start."""
        self.stopping.clear()
        if self.db_ok:
            self.flush()
        with self.lock:
            if self.ram:
                self._append(self.spill_path, [json.dumps(r) for r in self.ram])
                logging.warning(f"Stopping: saved {len(self.ram)} unsent records to {self.spill_path}")
                self.ram.clear()

    def _write(self, batch: list) -> bool:
        """Sends one batch. Records that the database refuses are saved to a separate file."""
        if self.stopping.is_set():
            return False
        try:
            ok = self.db_ok = self.write_batch(batch)
        except RejectedBatch as e:
            logging.error(f"InfluxDB rejected {len(batch)} records, saved to {self.rejected_path}: {e}")
            self._append(self.rejected_path, [json.dumps(r) for r in batch])
            return True
        if ok:
            self.written += len(batch)
        return ok

    def _replay_disk(self) -> bool:
        """Sends the records saved on disk. Returns False if the database is unavailable."""
        while True:
            # Move the overflow aside so that new overflow goes to a fresh file during the replay
            if not os.path.exists(self.replay_path):
                with self.lock:
                    if not os.path.exists(self.spill_path):
                        return True
                    os.replace(self.spill_path, self.replay_path)
                self.replayed_lines = 0
                logging.info("Replaying disk spillover to InfluxDB")
            # After a restart the count starts at 0 and records are resent, which is harmless (same timestamps)
            with open(self.replay_path, encoding="utf-8", errors="replace") as f:
                lines = islice(f, self.replayed_lines, None)
                while chunk := list(islice(lines, self.batch_size)):
                    batch, unusable = self._parse(chunk)
                    if batch and not self._write(batch):
                        return False
                    if unusable:
                        logging.error(f"{len(unusable)} unusable spillover lines saved to {self.rejected_path}")
                        self._append(self.rejected_path, unusable)
                    self.replayed_lines += len(chunk)
            os.remove(self.replay_path)

    @staticmethod
    def _parse(lines: list) -> tuple:
        """Splits saved lines into usable records and damaged lines."""
        batch, unusable = [], []
        for line in lines:
            try:
                rec = json.loads(line)
                to_line_protocol(rec)  # checks that every field needed by the database is present
                batch.append(rec)
            except (ValueError, KeyError, TypeError):  # e.g. a line cut short by a crash
                unusable.append(line.rstrip("\n"))
        return batch, unusable

    @staticmethod
    def _append(path: str, lines: list) -> None:
        """Adds lines to the end of a file."""
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def writer_loop(buffer: TelemetryBuffer, stop: threading.Event) -> None:
    """Writes when a batch is full or every FLUSH_INTERVAL_S; backs off while the database is down."""
    delay = 0.0
    while not stop.wait(delay):
        buffer.batch_ready.wait(FLUSH_INTERVAL_S)
        try:
            ok = buffer.flush()
        except Exception:  # e.g. disk full: keep the thread alive and try again
            logging.exception("Writer error; will retry")
            ok = False
        delay = 0.0 if ok else min(5.0, max(1.0, delay * 2))


def _create_mqtt_client(client_id: str):
    """Creates a paho-mqtt client compatible with both v1.x and v2.x APIs."""
    if hasattr(mqtt, "CallbackAPIVersion"):
        return mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION1,
            client_id=client_id,
            clean_session=False,
        )
    return mqtt.Client(client_id=client_id, clean_session=False)


def run_dry_run_test(n_packets: int = 300) -> None:
    """
    Runs the real buffer code without a broker or database: a stand-in database is offline for
    the first two thirds of the packets, then recovers. Every record must arrive exactly once.
    """
    db = {"up": False, "rows": []}

    def stand_in_write(batch: list) -> bool:
        if db["up"]:
            db["rows"].extend(r["ts_ns"] for r in batch)
        return db["up"]

    # A temporary folder keeps test records out of the real spillover file
    with tempfile.TemporaryDirectory() as tmp:
        buffer = TelemetryBuffer(stand_in_write, os.path.join(tmp, "spill.jsonl"))
        sent = []
        for i in range(n_packets):
            db["up"] = i >= n_packets * 2 // 3
            alert = 1 if i in (30, 75, 120) else 0
            rec = unpack_record(struct.pack(STRUCT_FMT, 101, 23.1 + 0.05 * (i % 5), 14.2, 600.0, 164.0, 45.0, alert))
            sent.append(rec["ts_ns"])
            buffer.add(rec)
            if i % BATCH_SIZE == 0:
                buffer.flush()
        buffer.close()
        if sorted(db["rows"]) != sent:
            raise SystemExit(f"Dry-run FAILED: sent {len(sent)} records, database received {len(db['rows'])}")
        logging.info(
            f"Dry-run OK: sent={len(sent)}, spilled_to_disk={buffer.spilled}, "
            f"written_after_recovery={buffer.written}, lost=0"
        )


def start_consumer():
    """Receives MQTT messages and stores them in InfluxDB until the program is stopped."""
    if not mqtt:
        logging.error("Install paho-mqtt (`pip install paho-mqtt`) to run live broker consumer.")
        return
    buffer = TelemetryBuffer(flush_batch_to_tsdb, SPILLOVER_FILE)
    stop = threading.Event()
    writer = threading.Thread(target=writer_loop, args=(buffer, stop), daemon=True)

    def on_connect(client, userdata, flags, rc):
        if rc != 0:
            logging.error(f"Broker refused the connection (code {rc})")
            return
        client.subscribe(TOPIC, qos=0)  # here, so that it is repeated after every reconnect
        logging.info(f"Listening on {BROKER_HOST}:{BROKER_PORT} topic '{TOPIC}' -> {INFLUX_URL} db '{INFLUX_DB}'")

    def on_message(client, userdata, msg):
        try:
            buffer.add(unpack_record(msg.payload))
        except struct.error as e:
            logging.error(f"Ignored malformed packet ({len(msg.payload)} bytes): {e}")

    def request_stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, request_stop)  # sent by `docker stop`
    client = _create_mqtt_client("cloud_tsdb_consumer")
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect_async(BROKER_HOST, BROKER_PORT, keepalive=60)
    writer.start()
    try:
        client.loop_forever(retry_first_connection=True)
    except KeyboardInterrupt:
        logging.info("Stopping")
    finally:
        client.disconnect()
        stop.set()
        buffer.stopping.set()
        buffer.batch_ready.set()
        writer.join(8.0)  # `docker stop` allows 10 s
        if writer.is_alive():
            logging.error("Writer did not stop in time; unsent RAM records may be lost")
        else:
            buffer.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Production Async Cloud TSDB Consumer")
    parser.add_argument("--dry-run", action="store_true", help="Run local unpack/spillover/replay test")
    args = parser.parse_args()
    if args.dry_run:
        run_dry_run_test()
    else:
        start_consumer()
