from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import os
import sys
import tomllib

import pymysql


EVENT_NAME = "ev_update_target_mydata"
HANOI_UTC_OFFSET_HOURS = 7
HANOI_NOW_SQL = f"CONVERT_TZ(UTC_TIMESTAMP(), '+00:00', '+{HANOI_UTC_OFFSET_HOURS:02d}:00')"

ENV_VAR_NAMES = {
    "db_host": "HANOI_SYNTHETIC_DB_HOST",
    "db_user": "HANOI_SYNTHETIC_DB_USER",
    "db_pass": "HANOI_SYNTHETIC_DB_PASS",
    "db_name": "HANOI_SYNTHETIC_DB_NAME",
    "port": "HANOI_SYNTHETIC_DB_PORT",
}


ROW_MATCH_CONDITION = " AND ".join(
    [
        "m.`instr_id` = f.`instr_id`",
        "m.`date1` = f.`date1`",
        "m.`data1` = f.`data1`",
        "COALESCE(m.`custom_fields`, '') = COALESCE(f.`custom_fields`, '')",
    ]
)

DUE_COUNT_SQL = "SELECT COUNT(*) FROM `futuredata` WHERE `date1` <= {cutoff}"
INSERT_DUE_ROWS_SQL = f"""
    INSERT INTO `mydata` (`instr_id`, `date1`, `data1`, `custom_fields`)
    SELECT f.`instr_id`, f.`date1`, f.`data1`, f.`custom_fields`
    FROM `futuredata` f
    LEFT JOIN `mydata` m
      ON {ROW_MATCH_CONDITION}
    WHERE f.`date1` <= {{cutoff}}
      AND m.`instr_id` IS NULL
""".strip()
MISSING_AFTER_COPY_SQL = f"""
    SELECT COUNT(*)
    FROM `futuredata` f
    LEFT JOIN `mydata` m
      ON {ROW_MATCH_CONDITION}
    WHERE f.`date1` <= {{cutoff}}
      AND m.`instr_id` IS NULL
""".strip()
DELETE_DUE_ROWS_SQL = "DELETE FROM `futuredata` WHERE `date1` <= {cutoff}"


def append_stream_log(root: Path, message: str) -> None:
    log_dir = root / "validation_data"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "mydata_stream.log"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"

    with log_path.open("a", encoding="utf-8") as file:
        file.write(f"{line}\n")

    print(line, flush=True)


def read_target_db_config_from_env() -> dict[str, object] | None:
    values = {key: os.getenv(env_var, "").strip() for key, env_var in ENV_VAR_NAMES.items()}
    required_keys = ("db_host", "db_user", "db_pass", "db_name")
    present_required_keys = [key for key in required_keys if values[key]]

    if not present_required_keys:
        return None

    missing_required_env_vars = [ENV_VAR_NAMES[key] for key in required_keys if not values[key]]
    if missing_required_env_vars:
        raise RuntimeError(
            "Incomplete database configuration in environment variables. Missing: "
            + ", ".join(missing_required_env_vars)
        )

    config: dict[str, object] = {
        "db_host": values["db_host"],
        "db_user": values["db_user"],
        "db_pass": values["db_pass"],
        "db_name": values["db_name"],
    }
    if values["port"]:
        config["port"] = int(values["port"])
    return config


def read_target_db_config_from_secrets(root: Path) -> dict[str, object]:
    with (root / ".streamlit" / "secrets.toml").open("rb") as file:
        project_data = tomllib.load(file)["project_data"]
    return dict(project_data["hanoi_synthetic"])


def read_target_db_config(root: Path) -> dict[str, object]:
    env_config = read_target_db_config_from_env()
    if env_config is not None:
        return env_config
    return read_target_db_config_from_secrets(root)


def connect_mysql(config: dict[str, object]) -> pymysql.connections.Connection:
    return pymysql.connect(
        host=str(config["db_host"]),
        user=str(config["db_user"]),
        password=str(config["db_pass"]),
        database=str(config["db_name"]),
        port=int(config.get("port", 3306)),
        charset="utf8mb4",
        autocommit=False,
        cursorclass=pymysql.cursors.Cursor,
    )


def fetch_single_int(cursor: pymysql.cursors.Cursor, query: str, params: tuple[object, ...] = ()) -> int:
    cursor.execute(query, params)
    row = cursor.fetchone()
    if row is None:
        return 0
    return int(row[0] or 0)


def move_rows_to_mydata(connection: pymysql.connections.Connection, updated_to_time: datetime) -> dict[str, int]:
    cutoff_timestamp = updated_to_time.strftime("%Y-%m-%d %H:%M:%S")

    with connection.cursor() as cursor:
        cursor.execute("CREATE TABLE IF NOT EXISTS `futuredata` LIKE `mydata`")

        rows_to_update = fetch_single_int(
            cursor,
            DUE_COUNT_SQL.format(cutoff="%s"),
            (cutoff_timestamp,),
        )
        if rows_to_update == 0:
            connection.commit()
            return {
                "rows_to_update": 0,
                "rows_inserted": 0,
                "rows_deleted": 0,
                "rows_missing_after_copy": 0,
            }

        cursor.execute(INSERT_DUE_ROWS_SQL.format(cutoff="%s"), (cutoff_timestamp,))
        rows_inserted = int(cursor.rowcount or 0)

        rows_missing_after_copy = fetch_single_int(
            cursor, MISSING_AFTER_COPY_SQL.format(cutoff="%s"), (cutoff_timestamp,)
        )
        if rows_missing_after_copy != 0:
            raise RuntimeError(
                "Copy verification failed: "
                f"{rows_missing_after_copy} rows from futuredata are still missing in mydata."
            )

        cursor.execute(DELETE_DUE_ROWS_SQL.format(cutoff="%s"), (cutoff_timestamp,))
        rows_deleted = int(cursor.rowcount or 0)
        if rows_deleted != rows_to_update:
            raise RuntimeError(
                "Delete verification failed: "
                f"expected to delete {rows_to_update} rows from futuredata but deleted {rows_deleted}."
            )

    connection.commit()
    return {
        "rows_to_update": rows_to_update,
        "rows_inserted": rows_inserted,
        "rows_deleted": rows_deleted,
        "rows_missing_after_copy": 0,
    }


def build_event_sql(interval_hours: int = 1) -> str:
    if interval_hours < 1:
        raise ValueError("interval_hours must be >= 1")
    insert_due_rows = INSERT_DUE_ROWS_SQL.format(cutoff="v_cutoff")
    missing_after_copy = MISSING_AFTER_COPY_SQL.format(cutoff="v_cutoff")
    return f"""
CREATE EVENT `{EVENT_NAME}`
ON SCHEDULE EVERY {interval_hours} HOUR
STARTS CURRENT_TIMESTAMP + INTERVAL 1 HOUR
ON COMPLETION PRESERVE
ENABLE
COMMENT 'Move due synthetic rows from futuredata into mydata using Hanoi local time'
DO
BEGIN
    DECLARE v_cutoff DATETIME;
    DECLARE v_rows_due BIGINT;
    DECLARE EXIT HANDLER FOR SQLEXCEPTION
    BEGIN
        ROLLBACK;
        RESIGNAL;
    END;

    SET v_cutoff = {HANOI_NOW_SQL};
    START TRANSACTION;
    SET v_rows_due = ({DUE_COUNT_SQL.format(cutoff="v_cutoff")});
    IF v_rows_due > 0 THEN
        {insert_due_rows};

        IF ({missing_after_copy}) <> 0 THEN
            SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'Copy verification failed: due rows are missing in mydata';
        END IF;

        {DELETE_DUE_ROWS_SQL.format(cutoff="v_cutoff")};
        IF ROW_COUNT() <> v_rows_due THEN
            SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'Delete verification failed: not all due rows were deleted';
        END IF;
    END IF;
    COMMIT;
END
""".strip()


def install_mysql_event(connection: pymysql.connections.Connection, interval_hours: int = 1) -> None:
    event_sql = build_event_sql(interval_hours=interval_hours)
    with connection.cursor() as cursor:
        cursor.execute("SELECT @@event_scheduler")
        (scheduler,) = cursor.fetchone()
        if str(scheduler).upper() not in ("ON", "1"):
            raise RuntimeError(
                f"MySQL event_scheduler is {scheduler!r}. Enable event_scheduler=ON on the target database "
                "before installing the event."
            )
        cursor.execute("CREATE TABLE IF NOT EXISTS `futuredata` LIKE `mydata`")
        cursor.execute(f"DROP EVENT IF EXISTS `{EVENT_NAME}`")
        cursor.execute(event_sql)
    connection.commit()


def drop_mysql_event(connection: pymysql.connections.Connection) -> None:
    with connection.cursor() as cursor:
        cursor.execute(f"DROP EVENT IF EXISTS `{EVENT_NAME}`")
    connection.commit()


def fetch_status(connection: pymysql.connections.Connection) -> dict[str, object]:
    with connection.cursor(pymysql.cursors.DictCursor) as cursor:
        cursor.execute(f"SELECT {HANOI_NOW_SQL} AS hanoi_now, @@event_scheduler AS event_scheduler")
        server = cursor.fetchone()
        cursor.execute(
            """
            SELECT EVENT_NAME, STATUS, INTERVAL_VALUE, INTERVAL_FIELD, STARTS, LAST_EXECUTED, EVENT_COMMENT
            FROM information_schema.EVENTS
            WHERE EVENT_SCHEMA = DATABASE() AND EVENT_NAME = %s
            """,
            (EVENT_NAME,),
        )
        event = cursor.fetchone()
        cursor.execute(
            f"""
            SELECT COUNT(*) AS cnt, MIN(date1) AS min_date1, MAX(date1) AS max_date1,
                   COUNT(CASE WHEN date1 <= {HANOI_NOW_SQL} THEN 1 END) AS due_now
            FROM `futuredata`
            """
        )
        future_stats = cursor.fetchone()
        cursor.execute("SELECT MAX(date1) AS max_date1 FROM `mydata`")
        mydata_latest = cursor.fetchone()

    return {
        "server": server,
        "event": event,
        "futuredata": future_stats,
        "mydata_latest": mydata_latest,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Push due rows from futuredata to mydata on the target database and manage the MySQL event."
    )
    parser.add_argument(
        "--install-event",
        action="store_true",
        help=f"Install or replace the MySQL event `{EVENT_NAME}` and push due rows now.",
    )
    parser.add_argument(
        "--interval-hours",
        type=int,
        default=1,
        help="Schedule interval in hours when using --install-event (default: 1).",
    )
    parser.add_argument("--drop-event", action="store_true", help=f"Drop the MySQL event `{EVENT_NAME}`.")
    parser.add_argument("--status", action="store_true", help="Print data and MySQL event status without modifying data.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(__file__).resolve().parent
    connection: pymysql.connections.Connection | None = None
    pushes_rows = not (args.status or args.drop_event)
    current_timestamp = datetime.now(timezone.utc)
    updated_to_time = current_timestamp.astimezone(timezone(timedelta(hours=HANOI_UTC_OFFSET_HOURS)))
    if pushes_rows:
        append_stream_log(
            root,
            (
                "Scheduled target database update started. "
                f"current_timestamp={current_timestamp.strftime('%Y-%m-%d %H:%M:%S')} UTC, "
                f"updated_to_time={updated_to_time.strftime('%Y-%m-%d %H:%M:%S')} Hanoi local time."
            ),
        )

    try:
        target_config = read_target_db_config(root)
        connection = connect_mysql(target_config)
        if args.status:
            for key, value in fetch_status(connection).items():
                print(f"{key}: {value}", flush=True)
            return 0

        if args.drop_event:
            drop_mysql_event(connection)
            print(f"Dropped MySQL event `{EVENT_NAME}` (if it existed).", flush=True)
            return 0

        if args.install_event:
            install_mysql_event(connection, interval_hours=args.interval_hours)
            print(f"Installed MySQL event `{EVENT_NAME}` (every {args.interval_hours} hour(s)).", flush=True)

        results = move_rows_to_mydata(connection, updated_to_time)
        append_stream_log(
            root,
            (
                "Scheduled target database update completed successfully. "
                f"rows_to_update={results['rows_to_update']}, "
                f"rows_inserted={results['rows_inserted']}, "
                f"rows_deleted={results['rows_deleted']}, "
                f"rows_missing_after_copy={results['rows_missing_after_copy']}."
            ),
        )
        return 0
    except Exception as error:
        if connection is not None:
            connection.rollback()
        if pushes_rows:
            append_stream_log(root, f"Scheduled target database update failed: {error}")
        else:
            print(f"Target database event operation failed: {error}", file=sys.stderr, flush=True)
        return 1
    finally:
        if connection is not None:
            connection.close()


if __name__ == "__main__":
    sys.exit(main())