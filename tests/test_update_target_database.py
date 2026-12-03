from __future__ import annotations

from datetime import datetime, timezone
import unittest
from unittest.mock import MagicMock, patch

from update_target_database import build_event_sql, fetch_status, install_mysql_event, main


class TestUpdateTargetDatabase(unittest.TestCase):
    def test_event_copies_and_verifies_only_target_columns_before_deleting(self) -> None:
        sql = " ".join(build_event_sql().split())
        self.assertIn("CREATE EVENT `ev_update_target_mydata` ON SCHEDULE EVERY 1 HOUR", sql)
        self.assertIn("SET v_cutoff = CONVERT_TZ(UTC_TIMESTAMP(), '+00:00', '+07:00');", sql)
        self.assertIn(
            "INSERT INTO `mydata` (`instr_id`, `date1`, `data1`, `custom_fields`) "
            "SELECT f.`instr_id`, f.`date1`, f.`data1`, f.`custom_fields`",
            sql,
        )
        self.assertEqual(
            sql.count(
                "LEFT JOIN `mydata` m ON m.`instr_id` = f.`instr_id` AND m.`date1` = f.`date1` "
                "AND m.`data1` = f.`data1` AND COALESCE(m.`custom_fields`, '') = COALESCE(f.`custom_fields`, '') "
                "WHERE f.`date1` <= v_cutoff AND m.`instr_id` IS NULL"
            ),
            2,
        )
        statements = (
            "START TRANSACTION;",
            "IF v_rows_due > 0 THEN",
            "INSERT INTO `mydata`",
            "Copy verification failed",
            "DELETE FROM `futuredata` WHERE `date1` <= v_cutoff;",
            "IF ROW_COUNT() <> v_rows_due THEN",
            "COMMIT;",
        )
        positions = [sql.index(statement) for statement in statements]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("DECLARE EXIT HANDLER FOR SQLEXCEPTION BEGIN ROLLBACK; RESIGNAL; END;", sql)

    def test_event_interval_validation_happens_before_database_access(self) -> None:
        self.assertIn("EVERY 3 HOUR", build_event_sql(interval_hours=3))
        for interval in (0, -1):
            with self.subTest(interval=interval):
                conn = MagicMock()
                with self.assertRaisesRegex(ValueError, "interval_hours must be >= 1"):
                    install_mysql_event(conn, interval_hours=interval)
                conn.cursor.assert_not_called()

    def test_install_checks_event_scheduler_before_ddl(self) -> None:
        conn = MagicMock()
        cursor = conn.cursor.return_value.__enter__.return_value
        cursor.fetchone.return_value = ("OFF",)

        with self.assertRaisesRegex(RuntimeError, "event_scheduler is 'OFF'"):
            install_mysql_event(conn)
        cursor.execute.assert_called_once_with("SELECT @@event_scheduler")
        conn.commit.assert_not_called()

        cursor.reset_mock()
        cursor.fetchone.return_value = ("ON",)
        install_mysql_event(conn, interval_hours=2)
        self.assertEqual(
            [call.args[0] for call in cursor.execute.call_args_list],
            [
                "SELECT @@event_scheduler",
                "CREATE TABLE IF NOT EXISTS `futuredata` LIKE `mydata`",
                "DROP EVENT IF EXISTS `ev_update_target_mydata`",
                build_event_sql(interval_hours=2),
            ],
        )
        conn.commit.assert_called_once_with()

    def test_manual_push_defaults_to_hanoi_local_now_with_no_due_rows(self) -> None:
        with (
            patch("update_target_database.datetime", wraps=datetime) as clock,
            patch("update_target_database.read_target_db_config", return_value={}),
            patch("update_target_database.connect_mysql") as connect,
            patch("update_target_database.append_stream_log") as log,
        ):
            clock.now.return_value = datetime(2026, 12, 1, 19, 30, 15, tzinfo=timezone.utc)
            conn = connect.return_value
            cursor = conn.cursor.return_value.__enter__.return_value
            cursor.fetchone.return_value = (0,)

            self.assertEqual(main([]), 0)

        clock.now.assert_called_once_with(timezone.utc)
        self.assertEqual(
            [call.args for call in cursor.execute.call_args_list],
            [
                ("CREATE TABLE IF NOT EXISTS `futuredata` LIKE `mydata`",),
                ("SELECT COUNT(*) FROM `futuredata` WHERE `date1` <= %s", ("2026-12-02 02:30:15",)),
            ],
        )
        self.assertIn("updated_to_time=2026-12-02 02:30:15 Hanoi local time", log.call_args_list[0].args[1])
        self.assertIn("rows_to_update=0", log.call_args_list[1].args[1])
        conn.commit.assert_called_once_with()
        conn.close.assert_called_once_with()

    def test_status_reports_no_event_and_no_due_rows(self) -> None:
        conn = MagicMock()
        cursor = conn.cursor.return_value.__enter__.return_value
        cursor.fetchone.side_effect = [
            {"hanoi_now": datetime(2026, 12, 2, 2, 30, 15), "event_scheduler": "ON"},
            None,
            {"cnt": 0, "min_date1": None, "max_date1": None, "due_now": 0},
            {"max_date1": None},
        ]

        status = fetch_status(conn)

        self.assertIsNone(status["event"])
        self.assertEqual(status["futuredata"]["due_now"], 0)
        self.assertIn("date1 <= CONVERT_TZ(UTC_TIMESTAMP(), '+00:00', '+07:00')", cursor.execute.call_args_list[2].args[0])
        conn.commit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
