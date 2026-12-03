from __future__ import annotations

import argparse
from datetime import datetime, timezone
import sys
from typing import Any

import pymysql

from generate_clone_futuredata import (
    INSERT_COLUMNS,
    connect_mysql,
    ensure_futuredata_table,
    read_clone_db_config,
)


EVENT_NAME = "ev_push_futuredata_to_mydata"
COLUMNS_SQL = ", ".join(f"`{col}`" for col in INSERT_COLUMNS)
PREFIXED_COLUMNS_SQL = ", ".join(f"f.`{col}`" for col in INSERT_COLUMNS)


def fetch_single_int(cursor: pymysql.cursors.Cursor, query: str, params: tuple[Any, ...] = ()) -> int:
    cursor.execute(query, params)
    row = cursor.fetchone()
    if row is None:
        return 0
    if isinstance(row, dict):
        return int(next(iter(row.values())) or 0)
    return int(row[0] or 0)


def move_due_rows(
    conn: pymysql.connections.Connection,
    cutoff: datetime | None = None,
) -> dict[str, int]:
    ensure_futuredata_table(conn)
    cutoff_dt = cutoff or datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    cutoff_str = cutoff_dt.strftime("%Y-%m-%d %H:%M:%S")

    with conn.cursor() as cur:
        rows_due = fetch_single_int(
            cur,
            "SELECT COUNT(*) FROM `futuredata` WHERE `date1` <= %s",
            (cutoff_str,),
        )
        if rows_due == 0:
            conn.commit()
            return {
                "rows_due": 0,
                "rows_inserted": 0,
                "rows_deleted": 0,
                "rows_missing_after_copy": 0,
            }

        insert_sql = f"""
            INSERT INTO `mydata` ({COLUMNS_SQL})
            SELECT {PREFIXED_COLUMNS_SQL}
            FROM `futuredata` f
            JOIN (
                SELECT MIN(`id`) AS `min_id`
                FROM `futuredata`
                WHERE `date1` <= %s
                GROUP BY `instr_id`, `date1`
            ) dedup
              ON dedup.`min_id` = f.`id`
            LEFT JOIN `mydata` m
              ON m.`instr_id` = f.`instr_id`
             AND m.`date1` = f.`date1`
            WHERE m.`instr_id` IS NULL
        """
        cur.execute(insert_sql, (cutoff_str,))
        rows_inserted = int(cur.rowcount or 0)

        missing_sql = """
            SELECT COUNT(*)
            FROM `futuredata` f
            LEFT JOIN `mydata` m
              ON m.`instr_id` = f.`instr_id`
             AND m.`date1` = f.`date1`
            WHERE f.`date1` <= %s
              AND m.`instr_id` IS NULL
        """
        rows_missing = fetch_single_int(cur, missing_sql, (cutoff_str,))
        if rows_missing != 0:
            raise RuntimeError(
                f"Copy verification failed: {rows_missing} due rows from futuredata are still missing in mydata."
            )

        cur.execute("DELETE FROM `futuredata` WHERE `date1` <= %s", (cutoff_str,))
        rows_deleted = int(cur.rowcount or 0)
        if rows_deleted != rows_due:
            raise RuntimeError(
                f"Delete verification failed: expected to delete {rows_due} rows from futuredata, deleted {rows_deleted}."
            )

    conn.commit()
    return {
        "rows_due": rows_due,
        "rows_inserted": rows_inserted,
        "rows_deleted": rows_deleted,
        "rows_missing_after_copy": 0,
    }


def build_event_sql(interval_hours: int = 1) -> str:
    if interval_hours < 1:
        raise ValueError("interval_hours must be >= 1")
    return f"""
CREATE EVENT `{EVENT_NAME}`
ON SCHEDULE EVERY {interval_hours} HOUR
STARTS CURRENT_TIMESTAMP + INTERVAL 1 HOUR
ON COMPLETION PRESERVE
ENABLE
COMMENT 'Move due synthetic rows (date1 <= NOW()) from futuredata into mydata'
DO
BEGIN
    DECLARE v_cutoff DATETIME;
    SET v_cutoff = NOW();

    START TRANSACTION;

    INSERT INTO `mydata` ({COLUMNS_SQL})
    SELECT {PREFIXED_COLUMNS_SQL}
    FROM `futuredata` f
    JOIN (
        SELECT MIN(`id`) AS `min_id`
        FROM `futuredata`
        WHERE `date1` <= v_cutoff
        GROUP BY `instr_id`, `date1`
    ) dedup
      ON dedup.`min_id` = f.`id`
    LEFT JOIN `mydata` m
      ON m.`instr_id` = f.`instr_id`
     AND m.`date1` = f.`date1`
    WHERE m.`instr_id` IS NULL;

    DELETE FROM `futuredata`
    WHERE `date1` <= v_cutoff;

    COMMIT;
END
""".strip()


def install_mysql_event(conn: pymysql.connections.Connection, interval_hours: int = 1) -> None:
    event_sql = build_event_sql(interval_hours=interval_hours)
    ensure_futuredata_table(conn)
    with conn.cursor() as cur:
        cur.execute("SELECT @@event_scheduler AS ev_sched")
        row = cur.fetchone()
        sched = row["ev_sched"] if isinstance(row, dict) else row[0]
        if str(sched).upper() not in ("ON", "1"):
            raise RuntimeError(
                f"MySQL event_scheduler is {sched!r}. Enable event_scheduler=ON in the clone cluster parameter group "
                "(e.g. make_test_clone.sh -E) before installing the event."
            )
        cur.execute(f"DROP EVENT IF EXISTS `{EVENT_NAME}`")
        cur.execute(event_sql)
    conn.commit()


def drop_mysql_event(conn: pymysql.connections.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute(f"DROP EVENT IF EXISTS `{EVENT_NAME}`")
    conn.commit()


def fetch_status(conn: pymysql.connections.Connection) -> dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute("SELECT NOW() AS db_now, @@event_scheduler AS event_scheduler")
        server = cur.fetchone()

        cur.execute(
            """
            SELECT EVENT_NAME, STATUS, INTERVAL_VALUE, INTERVAL_FIELD, STARTS, LAST_EXECUTED, EVENT_COMMENT
            FROM information_schema.EVENTS
            WHERE EVENT_SCHEMA = DATABASE() AND EVENT_NAME = %s
            """,
            (EVENT_NAME,),
        )
        event = cur.fetchone()

        cur.execute(
            """
            SELECT COUNT(*) AS cnt, MIN(date1) AS min_date1, MAX(date1) AS max_date1,
                   SUM(CASE WHEN date1 <= NOW() THEN 1 ELSE 0 END) AS due_now
            FROM `futuredata`
            """
        )
        future_stats = cur.fetchone()

        cur.execute("SELECT MAX(date1) AS max_date1 FROM (SELECT date1 FROM `mydata` ORDER BY id DESC LIMIT 10000) t")
        mydata_latest = cur.fetchone()

    return {
        "server": server,
        "event": event,
        "futuredata": future_stats,
        "mydata_latest": mydata_latest,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Push due rows from futuredata to mydata on the Hanoi clone and manage the MySQL EVENT."
    )
    parser.add_argument(
        "--cutoff",
        type=str,
        default="",
        help="Optional UTC cutoff timestamp (YYYY-MM-DD HH:MM:SS). Defaults to current UTC time.",
    )
    parser.add_argument(
        "--install-event",
        action="store_true",
        help=f"Install or replace the recurring MySQL event `{EVENT_NAME}`.",
    )
    parser.add_argument(
        "--interval-hours",
        type=int,
        default=1,
        help="Schedule interval in hours when using --install-event (default: 1).",
    )
    parser.add_argument(
        "--drop-event",
        action="store_true",
        help=f"Drop the MySQL event `{EVENT_NAME}`.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print current futuredata/mydata and MySQL event status without modifying data.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = read_clone_db_config()
    conn = connect_mysql(config)
    try:
        if args.status:
            status = fetch_status(conn)
            for key, val in status.items():
                print(f"{key}: {val}", flush=True)
            return 0

        if args.drop_event:
            drop_mysql_event(conn)
            print(f"Dropped MySQL event `{EVENT_NAME}` (if it existed).", flush=True)
            return 0

        if args.install_event:
            install_mysql_event(conn, interval_hours=args.interval_hours)
            print(
                f"Installed MySQL event `{EVENT_NAME}` (every {args.interval_hours} hour(s)).",
                flush=True,
            )

        cutoff_dt = (
            datetime.strptime(args.cutoff.strip(), "%Y-%m-%d %H:%M:%S")
            if args.cutoff.strip()
            else None
        )
        res = move_due_rows(conn, cutoff=cutoff_dt)
        print(
            "Clone data push completed: "
            f"rows_due={res['rows_due']}, "
            f"rows_inserted={res['rows_inserted']}, "
            f"rows_deleted={res['rows_deleted']}, "
            f"rows_missing_after_copy={res['rows_missing_after_copy']}.",
            flush=True,
        )
        return 0
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
