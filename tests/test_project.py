# Smart HVAC Predictive Maintenance - Internet of Things and Big Data, KBTU
# Team: Mengist Biresaw Nathnael, Amir Baimagambetov, Artur Knauer, Rakhimzhan Sadykov
"""
Automated tests for the Smart HVAC project.
Run from the project folder:  python -m unittest discover tests -v
"""
import logging
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# The project code is in the "code" folder next to "tests"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from cloud_consumer import TelemetryBuffer
from edge_gateway import mqtt_publish_size
from run_full_endterm_pipeline import N_FOLDS, assign_unit_folds

logging.disable(logging.CRITICAL)  # hide the expected outage warnings


class TestPacketSize(unittest.TestCase):
    def test_packet_is_51_bytes(self):
        # 1 type byte + 1 length byte + 2 topic length bytes + 22 topic bytes + 25 payload bytes
        self.assertEqual(mqtt_publish_size("hvac/fcu/telemetry/bin", 25), 51)


class TestUnitFolds(unittest.TestCase):
    def test_faulty_unit_is_never_in_two_folds(self):
        # Small example: unit 1 is healthy (family 0), units 2 to 11 have faults (families 1 and 2)
        steps = 100
        scenario = np.repeat(np.arange(1, 12), steps)
        family = np.repeat([0] + [1] * 5 + [2] * 5, steps)
        step = np.tile(np.arange(steps), 11)

        for seed in (0, 7, 42):
            folds = assign_unit_folds(scenario, family, step, seed)
            for unit in range(2, 12):
                unit_folds = np.unique(folds[scenario == unit])
                self.assertEqual(len(unit_folds), 1, f"unit {unit} is in folds {unit_folds}")
            # Every fold must be used, otherwise some units would never be tested
            self.assertEqual(set(folds), set(range(N_FOLDS)))


class TestOutage(unittest.TestCase):
    def test_no_record_is_lost_when_database_recovers(self):
        database = []            # stands in for InfluxDB
        database_online = False

        def write_batch(batch):
            if not database_online:
                return False     # the buffer must keep the records and try again later
            database.extend(batch)
            return True

        with tempfile.TemporaryDirectory() as folder:
            spill_file = Path(folder) / "spill.jsonl"
            buffer = TelemetryBuffer(write_batch, str(spill_file), max_ram=20, batch_size=5)

            # Outage: 50 records arrive, 20 fit in memory and 30 go to disk
            for i in range(50):
                buffer.add({"unit_id": 101, "T_ret": 23.0, "T_sup": 14.2, "Q_air": 600.0, "P_fan": 164.0,
                            "u_vlv": 45.0, "SFP": 0.273, "alert_flag": 0, "ts_ns": i})
            self.assertFalse(buffer.flush())
            self.assertEqual(database, [])
            self.assertEqual(len(spill_file.read_text().splitlines()), 30)

            # Recovery: everything must arrive exactly once
            database_online = True
            self.assertTrue(buffer.flush())
            self.assertEqual(sorted(r["ts_ns"] for r in database), list(range(50)))


if __name__ == "__main__":
    unittest.main()
