from __future__ import annotations

from datetime import datetime
import json
import unittest
from unittest.mock import MagicMock

from generate_clone_futuredata import (
    INSERT_COLUMNS,
    build_profile_from_rows,
    build_schedule,
    parse_mysql_dsn,
    synthesize_future_rows,
    write_futuredata,
)
from push_clone_futuredata import build_event_sql, install_mysql_event, move_due_rows


class TestCloneDataPush(unittest.TestCase):
    def test_parse_mysql_dsn(self) -> None:
        cfg = parse_mysql_dsn("mysql://mgsai:p%40ss@db.example.com:3307/db_cp03monitoring")
        self.assertEqual(cfg["host"], "db.example.com")
        self.assertEqual(cfg["user"], "mgsai")
        self.assertEqual(cfg["password"], "p@ss")
        self.assertEqual(cfg["database"], "db_cp03monitoring")
        self.assertEqual(cfg["port"], 3307)

        with self.assertRaises(ValueError):
            parse_mysql_dsn("not-a-dsn")

    def test_profile_detects_negated_custom_field_relation(self) -> None:
        meta = {
            "instr_id": "ST10-PZ-03",
            "instrument_ID": 132766,
            "type1": "PZ",
            "subtype1": "DEFAULT",
            "parent": "",
        }
        rows = [
            {
                "instr_id": "ST10-PZ-03",
                "date1": datetime(2026, 11, 27, 17, 0),
                "level": None,
                "lastuser": "2",
                "data1": "337.1",
                "custom_fields": '{"calculation1":"-337.1"}',
                "instrument_ID": 132766,
                "alarm_level": 0,
                "breach_directions": "",
                "breach_status": "",
                "reset_state": "",
            },
            {
                "instr_id": "ST10-PZ-03",
                "date1": datetime(2026, 11, 28, 17, 0),
                "level": None,
                "lastuser": "2",
                "data1": "337.2",
                "custom_fields": '{"calculation1":"-337.2"}',
                "instrument_ID": 132766,
                "alarm_level": 0,
                "breach_directions": "",
                "breach_status": "",
                "reset_state": "",
            },
            {
                "instr_id": "ST10-PZ-03",
                "date1": datetime(2026, 11, 29, 17, 0),
                "level": None,
                "lastuser": "2",
                "data1": "337.3",
                "custom_fields": '{"calculation1":"-337.3"}',
                "instrument_ID": 132766,
                "alarm_level": 0,
                "breach_directions": "",
                "breach_status": "",
                "reset_state": "",
            },
        ]
        profile = build_profile_from_rows(meta, rows)
        self.assertIsNotNone(profile)
        assert profile is not None
        self.assertEqual(profile.custom_field_relations.get("calculation1"), ("data1", -1.0))
        self.assertEqual(profile.cadence_seconds, 86400.0)
        self.assertEqual((profile.typical_hour, profile.typical_minute), (17, 0))

        synth = synthesize_future_rows(
            [profile],
            start_dt=datetime(2026, 11, 30, 0, 0),
            end_dt=datetime(2026, 12, 2, 23, 59),
            seed=7,
        )
        self.assertEqual(len(synth), 3)
        col_idx = {name: i for i, name in enumerate(INSERT_COLUMNS)}
        for row in synth:
            d1 = float(row[col_idx["data1"]])
            cf = json.loads(row[col_idx["custom_fields"]])
            self.assertAlmostEqual(float(cf["calculation1"]), -d1, places=2)
            self.assertEqual(row[col_idx["instrument_ID"]], 132766)

    def test_master_child_alignment_and_aggregation(self) -> None:
        master_meta = {
            "instr_id": "ST-10-09-EI-02",
            "instrument_ID": 141758,
            "type1": "EI",
            "subtype1": "MASTER",
            "parent": "",
        }
        master_rows = [
            {
                "instr_id": "ST-10-09-EI-02",
                "date1": datetime(2026, 11, 28, 17, 0),
                "level": None,
                "lastuser": "2",
                "data1": "",
                "custom_fields": '{"calculation4":"26.0","calculation5":48.0}',
                "instrument_ID": 141758,
                "alarm_level": 0,
                "breach_directions": "",
                "breach_status": "",
                "reset_state": "",
            },
            {
                "instr_id": "ST-10-09-EI-02",
                "date1": datetime(2026, 11, 29, 17, 0),
                "level": None,
                "lastuser": "2",
                "data1": "",
                "custom_fields": '{"calculation4":"26.8","calculation5":48.6}',
                "instrument_ID": 141758,
                "alarm_level": 0,
                "breach_directions": "",
                "breach_status": "",
                "reset_state": "",
            },
        ]
        child_meta = {
            "instr_id": "ST-10-09-EI-02_Depth-0.5m",
            "instrument_ID": 141759,
            "type1": "EI",
            "subtype1": "CHILD",
            "parent": "ST-10-09-EI-02",
        }
        child_rows = [
            {
                "instr_id": "ST-10-09-EI-02_Depth-0.5m",
                "date1": datetime(2026, 11, 28, 17, 0),
                "level": None,
                "lastuser": "2",
                "data1": "26.0",
                "custom_fields": '{"calculation1":"26.0","calculation2":48.0,"calculation3":null}',
                "instrument_ID": 141759,
                "alarm_level": 0,
                "breach_directions": "",
                "breach_status": "",
                "reset_state": "",
            },
            {
                "instr_id": "ST-10-09-EI-02_Depth-0.5m",
                "date1": datetime(2026, 11, 29, 17, 0),
                "level": None,
                "lastuser": "2",
                "data1": "26.8",
                "custom_fields": '{"calculation1":"26.8","calculation2":48.6,"calculation3":null}',
                "instrument_ID": 141759,
                "alarm_level": 0,
                "breach_directions": "",
                "breach_status": "",
                "reset_state": "",
            },
        ]
        p_master = build_profile_from_rows(master_meta, master_rows)
        p_child = build_profile_from_rows(child_meta, child_rows)
        assert p_master is not None and p_child is not None

        synth = synthesize_future_rows(
            [p_master, p_child],
            start_dt=datetime(2026, 11, 30, 0, 0),
            end_dt=datetime(2026, 12, 1, 23, 59),
            seed=11,
        )
        col_idx = {name: i for i, name in enumerate(INSERT_COLUMNS)}
        by_dt: dict[str, dict[str, tuple]] = {}
        for row in synth:
            by_dt.setdefault(row[col_idx["date1"]], {})[row[col_idx["instr_id"]]] = row

        self.assertEqual(len(by_dt), 2)
        for dt_str, pair in by_dt.items():
            self.assertIn("ST-10-09-EI-02", pair, msg=f"Master missing at {dt_str}")
            self.assertIn("ST-10-09-EI-02_Depth-0.5m", pair, msg=f"Child missing at {dt_str}")
            m_cf = json.loads(pair["ST-10-09-EI-02"][col_idx["custom_fields"]])
            c_cf = json.loads(pair["ST-10-09-EI-02_Depth-0.5m"][col_idx["custom_fields"]])
            self.assertAlmostEqual(float(m_cf["calculation4"]), float(c_cf["calculation1"]), places=1)
            self.assertAlmostEqual(float(m_cf["calculation5"]), float(c_cf["calculation2"]), places=1)

    def test_build_schedule_subdaily_and_multiday(self) -> None:
        sub = build_schedule(
            last_date=datetime(2026, 11, 29, 23, 30),
            cadence_seconds=900.0,
            typical_hour=0,
            typical_minute=0,
            start_dt=datetime(2026, 11, 30, 0, 0),
            end_dt=datetime(2026, 11, 30, 1, 0),
        )
        self.assertEqual(len(sub), 5)  # 00:00, 00:15, 00:30, 00:45, 01:00

        weekly = build_schedule(
            last_date=datetime(2026, 11, 22, 10, 0),
            cadence_seconds=7 * 86400.0,
            typical_hour=10,
            typical_minute=0,
            start_dt=datetime(2026, 11, 30, 0, 0),
            end_dt=datetime(2026, 12, 20, 23, 59),
        )
        self.assertEqual(
            weekly,
            [
                datetime(2026, 12, 6, 10, 0),
                datetime(2026, 12, 13, 10, 0),
                datetime(2026, 12, 20, 10, 0),
            ],
        )

    def test_build_event_sql_and_move_due_rows_empty(self) -> None:
        sql = build_event_sql(interval_hours=1)
        self.assertIn("CREATE EVENT `ev_push_futuredata_to_mydata`", sql)
        self.assertIn("EVERY 1 HOUR", sql)
        self.assertIn("`instrument_ID`", sql)
        self.assertIn("GROUP BY `instr_id`, `date1`", sql)
        self.assertIn("LEFT JOIN `mydata` m", sql)

        with self.assertRaises(ValueError):
            build_event_sql(interval_hours=0)

        # Invalid interval must raise before touching any existing event.
        bad_conn = MagicMock()
        with self.assertRaises(ValueError):
            install_mysql_event(bad_conn, interval_hours=0)
        bad_conn.cursor.assert_not_called()

        conn = MagicMock()
        cur = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cur
        # ensure_futuredata_table index check returns cnt=1; move_due_rows count returns 0
        cur.fetchone.side_effect = [{"cnt": 1}, {"COUNT(*)": 0}]
        res = move_due_rows(conn, cutoff=datetime(2026, 12, 1, 8, 0))
        self.assertEqual(res["rows_due"], 0)
        self.assertEqual(res["rows_inserted"], 0)
        self.assertEqual(res["rows_deleted"], 0)

    def test_write_futuredata_staging_swap_and_cleanup_on_failure(self) -> None:
        conn = MagicMock()
        cur = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cur
        cur.fetchone.return_value = {"cnt": 1}
        cur.executemany.side_effect = RuntimeError("mid-batch boom")

        with self.assertRaises(RuntimeError):
            write_futuredata(conn, [("row",)], truncate_existing=True, batch_size=1)

        executed_sql = [call.args[0] for call in cur.execute.call_args_list]
        self.assertTrue(any("CREATE TABLE `futuredata_staging` LIKE `futuredata`" in s for s in executed_sql))
        self.assertFalse(any("RENAME TABLE" in s for s in executed_sql))
        self.assertFalse(any("TRUNCATE TABLE" in s for s in executed_sql))
        self.assertEqual(executed_sql[-1], "DROP TABLE IF EXISTS `futuredata_staging`")


if __name__ == "__main__":
    unittest.main()
