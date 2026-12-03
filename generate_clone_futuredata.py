from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
import json
import math
import os
import random
import statistics
import sys
from typing import Any, Iterable
import urllib.parse

import pymysql


DATA_COLUMNS = tuple(f"data{i}" for i in range(1, 13))

INSERT_COLUMNS = (
    "instr_id",
    "date1",
    "level",
    "ref",
    "lastuser",
    "userdate",
    *DATA_COLUMNS,
    "remarks",
    "custom_fields",
    "revision",
    "raw_file_data_ID",
    "instrument_ID",
    "pdata_ID",
    "alarm_level",
    "breach_directions",
    "breach_status",
    "reset_state",
)

MASTER_SUBTYPES = {"master"}
CHILD_SUBTYPES = {"child"}

# Clamp cadence between 15 minutes and 30 days.
MIN_CADENCE_SECONDS = 900.0
MAX_CADENCE_SECONDS = 30 * 86400.0
# Cap sub-daily instruments (e.g. high-rate vibration) to at most 96 readings/day (15-min intervals).
MIN_SUBDAILY_CADENCE_SECONDS = 900.0

DEFAULT_LOOKBACK_DAYS = 90
DEFAULT_HORIZON_DAYS = 90
DEFAULT_BATCH_SIZE = 5000
DEFAULT_SEED = 42


@dataclass
class FieldStats:
    last_value: float
    anchor_value: float
    daily_drift: float
    step_sigma: float
    decimals: int
    as_string: bool = True
    min_bound: float | None = None
    max_bound: float | None = None


@dataclass
class InstrumentProfile:
    instr_id: str
    instrument_id: int
    type1: str
    subtype1: str
    parent: str
    last_date: datetime
    cadence_seconds: float
    typical_hour: int
    typical_minute: int
    level: float | None
    lastuser: str
    data_stats: dict[str, FieldStats] = field(default_factory=dict)
    raw_data_defaults: dict[str, str | None] = field(default_factory=dict)
    custom_fields_template: dict[str, Any] | None = None
    custom_field_stats: dict[str, FieldStats] = field(default_factory=dict)
    custom_field_relations: dict[str, tuple[str, float]] = field(default_factory=dict)
    alarm_level: int = 0
    breach_directions: str = ""
    breach_status: str = ""
    reset_state: str = ""
    reading_count: int = 0


def parse_mysql_dsn(dsn: str) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(dsn.strip())
    if not parsed.hostname or not parsed.path.lstrip("/"):
        raise ValueError("Invalid MySQL DSN: expected mysql://user:pass@host[:port]/database")
    return {
        "host": parsed.hostname,
        "user": urllib.parse.unquote(parsed.username or ""),
        "password": urllib.parse.unquote(parsed.password or ""),
        "database": parsed.path.lstrip("/"),
        "port": int(parsed.port or 3306),
    }


def read_clone_db_config() -> dict[str, Any]:
    for env_key in ("HANOI_CLONE_MYSQL_DSN", "MYSQL_DSN"):
        dsn = os.getenv(env_key, "").strip()
        if dsn:
            return parse_mysql_dsn(dsn)

    host = os.getenv("HANOI_CLONE_DB_HOST", "").strip()
    user = os.getenv("HANOI_CLONE_DB_USER", "").strip()
    password = os.getenv("HANOI_CLONE_DB_PASS", "").strip()
    database = os.getenv("HANOI_CLONE_DB_NAME", "").strip()
    port_raw = os.getenv("HANOI_CLONE_DB_PORT", "3306").strip()

    if not all((host, user, password, database)):
        raise RuntimeError(
            "Database configuration missing. Set HANOI_CLONE_MYSQL_DSN (or MYSQL_DSN), "
            "or HANOI_CLONE_DB_HOST/USER/PASS/NAME."
        )
    return {
        "host": host,
        "user": user,
        "password": password,
        "database": database,
        "port": int(port_raw or 3306),
    }


def connect_mysql(config: dict[str, Any]) -> pymysql.connections.Connection:
    return pymysql.connect(
        host=str(config["host"]),
        user=str(config["user"]),
        password=str(config["password"]),
        database=str(config["database"]),
        port=int(config.get("port", 3306)),
        charset="utf8mb4",
        autocommit=False,
        cursorclass=pymysql.cursors.DictCursor,
        connect_timeout=15,
        read_timeout=180,
        write_timeout=180,
    )


def try_parse_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    text = str(raw).strip()
    if not text:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def infer_decimals(raw: Any, default: int = 3) -> int:
    if raw is None:
        return default
    text = str(raw).strip()
    if "." not in text or "e" in text.lower():
        return 0 if isinstance(raw, int) else default
    frac = text.split(".", 1)[1]
    return min(max(len(frac), 1), 6)


def format_numeric(value: float, decimals: int, as_string: bool) -> Any:
    rounded = round(value, decimals)
    if rounded == 0:
        rounded = 0.0
    if not as_string:
        if decimals == 0:
            return int(round(rounded))
        return rounded
    if decimals == 0:
        return str(int(round(rounded)))
    formatted = f"{rounded:.{decimals}f}"
    # Keep at least one decimal place for values like "0.0" if decimals == 1.
    if decimals > 1 and "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
        if formatted in ("", "-0"):
            formatted = "0"
    return formatted


def compute_field_stats(
    series: list[tuple[datetime, float, Any]],
    *,
    as_string: bool,
) -> FieldStats:
    values = [item[1] for item in series]
    last_val = values[-1]
    last_raw = series[-1][2]
    decimals = infer_decimals(last_raw, default=3)

    if len(values) == 1:
        scale = max(abs(last_val) * 0.005, 0.05)
        return FieldStats(
            last_value=last_val,
            anchor_value=last_val,
            daily_drift=0.0,
            step_sigma=scale,
            decimals=decimals,
            as_string=as_string,
            min_bound=last_val - 10.0 * scale,
            max_bound=last_val + 10.0 * scale,
        )

    anchor = statistics.median(values)
    diffs: list[float] = []
    dt_days_list: list[float] = []
    for (t0, v0, _), (t1, v1, _) in zip(series, series[1:]):
        dt_days = max((t1 - t0).total_seconds() / 86400.0, 1.0 / 96.0)
        diffs.append((v1 - v0) / math.sqrt(dt_days))
        dt_days_list.append(dt_days)

    total_days = max((series[-1][0] - series[0][0]).total_seconds() / 86400.0, 1.0)
    raw_daily_drift = (values[-1] - values[0]) / total_days
    step_sigma = statistics.pstdev(diffs) if len(diffs) >= 2 else abs(diffs[0])
    # Damp extreme outliers in historical sigma / drift.
    obs_span = max(max(values) - min(values), abs(last_val) * 0.01, 0.05)
    step_sigma = min(max(step_sigma, obs_span * 0.005), obs_span * 0.25)
    max_drift = max(step_sigma * 0.15, obs_span / max(total_days, 30.0))
    daily_drift = max(-max_drift, min(max_drift, raw_daily_drift * 0.25))

    pad = max(obs_span * 0.5, step_sigma * 6.0, 0.5)
    return FieldStats(
        last_value=last_val,
        anchor_value=anchor,
        daily_drift=daily_drift,
        step_sigma=step_sigma,
        decimals=decimals,
        as_string=as_string,
        min_bound=min(values) - pad,
        max_bound=max(values) + pad,
    )


def parse_custom_fields(raw: Any) -> dict[str, Any] | None:
    if not raw:
        return None
    if isinstance(raw, dict):
        return dict(raw)
    text = str(raw).strip()
    if not text or not text.startswith("{"):
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def build_profile_from_rows(
    meta: dict[str, Any],
    rows: list[dict[str, Any]],
) -> InstrumentProfile | None:
    if not rows:
        return None

    rows_sorted = sorted(rows, key=lambda r: r["date1"])
    timestamps = [r["date1"] for r in rows_sorted]
    last_row = rows_sorted[-1]

    gaps = [
        (t1 - t0).total_seconds()
        for t0, t1 in zip(timestamps, timestamps[1:])
        if (t1 - t0).total_seconds() > 0
    ]
    if gaps:
        cadence_seconds = float(statistics.median(gaps))
        cadence_seconds = max(MIN_CADENCE_SECONDS, min(MAX_CADENCE_SECONDS, cadence_seconds))
    else:
        cadence_seconds = 86400.0

    # Round daily-ish cadences (>= 20h) to whole days so timestamps stay clean.
    if cadence_seconds >= 20 * 3600:
        cadence_days = max(1, int(round(cadence_seconds / 86400.0)))
        cadence_seconds = float(cadence_days * 86400)

    hm_counts = Counter((t.hour, t.minute) for t in timestamps)
    typical_hour, typical_minute = hm_counts.most_common(1)[0][0]

    data_stats: dict[str, FieldStats] = {}
    raw_data_defaults: dict[str, str | None] = {}
    for col in DATA_COLUMNS:
        series: list[tuple[datetime, float, Any]] = []
        for r in rows_sorted:
            val = try_parse_float(r.get(col))
            if val is not None:
                series.append((r["date1"], val, r.get(col)))
        if series:
            data_stats[col] = compute_field_stats(series, as_string=True)
        else:
            raw_data_defaults[col] = last_row.get(col)

    cf_template = parse_custom_fields(last_row.get("custom_fields"))
    cf_stats: dict[str, FieldStats] = {}
    cf_relations: dict[str, tuple[str, float]] = {}

    if cf_template is not None:
        key_series: dict[str, list[tuple[datetime, float, Any]]] = defaultdict(list)
        for r in rows_sorted:
            cf = parse_custom_fields(r.get("custom_fields"))
            if not cf:
                continue
            for k, v in cf.items():
                num = try_parse_float(v)
                if num is not None:
                    key_series[k].append((r["date1"], num, v))

        for k, series in key_series.items():
            last_v = cf_template.get(k)
            as_str = isinstance(last_v, str)
            cf_stats[k] = compute_field_stats(series, as_string=as_str)

            # Detect exact +1 or -1 mirror of data1 (very common in MissionOS: LP, TLP, CASA, PZ, EI, INCL).
            if "data1" in data_stats:
                same_matches = 0
                neg_matches = 0
                checked = 0
                for r in rows_sorted[-10:]:
                    d1 = try_parse_float(r.get("data1"))
                    cf = parse_custom_fields(r.get("custom_fields"))
                    cv = try_parse_float(cf.get(k)) if cf else None
                    if d1 is not None and cv is not None:
                        checked += 1
                        if abs(cv - d1) <= 1e-3:
                            same_matches += 1
                        elif abs(cv + d1) <= 1e-3:
                            neg_matches += 1
                if checked >= 2 and same_matches == checked:
                    cf_relations[k] = ("data1", 1.0)
                elif checked >= 2 and neg_matches == checked:
                    cf_relations[k] = ("data1", -1.0)

    level_val = try_parse_float(last_row.get("level"))
    instrument_id = int(last_row.get("instrument_ID") or meta.get("instrument_ID") or 0)

    return InstrumentProfile(
        instr_id=str(meta["instr_id"]),
        instrument_id=instrument_id,
        type1=str(meta.get("type1") or ""),
        subtype1=str(meta.get("subtype1") or ""),
        parent=str(meta.get("parent") or ""),
        last_date=timestamps[-1],
        cadence_seconds=cadence_seconds,
        typical_hour=typical_hour,
        typical_minute=typical_minute,
        level=level_val,
        lastuser=str(last_row.get("lastuser") or "2"),
        data_stats=data_stats,
        raw_data_defaults=raw_data_defaults,
        custom_fields_template=cf_template,
        custom_field_stats=cf_stats,
        custom_field_relations=cf_relations,
        alarm_level=int(last_row.get("alarm_level") or 0),
        breach_directions=str(last_row.get("breach_directions") or ""),
        breach_status=str(last_row.get("breach_status") or ""),
        reset_state=str(last_row.get("reset_state") or ""),
        reading_count=len(rows_sorted),
    )


def fetch_active_profiles(
    conn: pymysql.connections.Connection,
    *,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    reference_date: datetime | None = None,
    id_batch_size: int = 400,
) -> tuple[list[InstrumentProfile], datetime]:
    with conn.cursor() as cur:
        if reference_date is None:
            cur.execute("SELECT MAX(date1) AS max_d FROM (SELECT date1 FROM mydata ORDER BY id DESC LIMIT 10000) t")
            row = cur.fetchone()
            reference_date = row["max_d"] if row and row["max_d"] else datetime.now(timezone.utc).replace(tzinfo=None)

        cutoff = reference_date - timedelta(days=lookback_days)
        print(f"Discovering instruments active since {cutoff:%Y-%m-%d %H:%M:%S} (ref={reference_date:%Y-%m-%d %H:%M:%S})...", flush=True)

        cur.execute(
            """
            SELECT i.instr_id, i.instrument_ID, i.type1, i.subtype1, i.parent, m.max_d
            FROM (
                SELECT instr_id, MAX(date1) AS max_d
                FROM mydata
                GROUP BY instr_id
                HAVING MAX(date1) >= %s
            ) m
            JOIN instrum i ON i.instr_id = m.instr_id
            ORDER BY i.type1, i.subtype1, i.instr_id
            """,
            (cutoff,),
        )
        active_meta = cur.fetchall()
        print(f"Found {len(active_meta)} active instruments in last {lookback_days} days.", flush=True)

        meta_by_id = {str(r["instr_id"]): r for r in active_meta}
        instr_ids = list(meta_by_id.keys())

        rows_by_instr: dict[str, list[dict[str, Any]]] = defaultdict(list)
        select_cols = ", ".join(
            [
                "instr_id",
                "date1",
                "level",
                "lastuser",
                *DATA_COLUMNS,
                "custom_fields",
                "instrument_ID",
                "alarm_level",
                "breach_directions",
                "breach_status",
                "reset_state",
            ]
        )

        for idx in range(0, len(instr_ids), id_batch_size):
            batch = instr_ids[idx : idx + id_batch_size]
            placeholders = ", ".join(["%s"] * len(batch))
            cur.execute(
                f"SELECT {select_cols} FROM mydata WHERE instr_id IN ({placeholders}) AND date1 >= %s ORDER BY instr_id, date1",
                (*batch, cutoff),
            )
            for r in cur.fetchall():
                rows_by_instr[str(r["instr_id"])].append(r)

    profiles: list[InstrumentProfile] = []
    for instr_id, meta in meta_by_id.items():
        profile = build_profile_from_rows(meta, rows_by_instr.get(instr_id, []))
        if profile is not None:
            profiles.append(profile)

    return profiles, reference_date


def build_schedule(
    last_date: datetime,
    cadence_seconds: float,
    typical_hour: int,
    typical_minute: int,
    start_dt: datetime,
    end_dt: datetime,
) -> list[datetime]:
    timestamps: list[datetime] = []
    if cadence_seconds < 20 * 3600:
        step = timedelta(seconds=max(cadence_seconds, MIN_SUBDAILY_CADENCE_SECONDS))
        cur = last_date + step
        if cur < start_dt:
            jumps = math.ceil((start_dt - cur).total_seconds() / step.total_seconds())
            cur = cur + step * jumps
        while cur <= end_dt:
            timestamps.append(cur.replace(second=0, microsecond=0))
            cur += step
        return timestamps

    step_days = max(1, int(round(cadence_seconds / 86400.0)))
    cur_date = last_date.date() + timedelta(days=step_days)
    if cur_date < start_dt.date():
        # Advance in step_days increments so multi-day cadences preserve phase.
        missed_days = (start_dt.date() - cur_date).days
        jumps = math.ceil(missed_days / step_days)
        cur_date = cur_date + timedelta(days=jumps * step_days)

    end_date = end_dt.date()
    while cur_date <= end_date:
        dt = datetime.combine(cur_date, time(typical_hour, typical_minute, 0))
        if dt > last_date and dt >= start_dt and dt <= end_dt:
            timestamps.append(dt)
        cur_date += timedelta(days=step_days)
    return timestamps


def step_field_value(
    current: float,
    stats: FieldStats,
    dt_days: float,
    rng: random.Random,
    group_shock: float,
) -> float:
    reversion_rate = 0.03
    noise = rng.gauss(0.0, stats.step_sigma * math.sqrt(dt_days))
    shared = group_shock * stats.step_sigma * 0.35 * math.sqrt(dt_days)
    nxt = current + stats.daily_drift * dt_days + noise + shared - reversion_rate * (current - stats.anchor_value) * dt_days
    if stats.min_bound is not None:
        nxt = max(stats.min_bound, nxt)
    if stats.max_bound is not None:
        nxt = min(stats.max_bound, nxt)
    return nxt


def _build_row_tuple(
    profile: InstrumentProfile,
    dt: datetime,
    data_values: dict[str, Any],
    custom_fields_str: str,
    synthetic_ref: int,
) -> tuple[Any, ...]:
    row_data = [data_values.get(col) for col in DATA_COLUMNS]
    return (
        profile.instr_id,
        dt.strftime("%Y-%m-%d %H:%M:%S"),
        profile.level,
        str(synthetic_ref),
        profile.lastuser,
        dt.strftime("%Y-%m-%d %H:%M:%S"),
        *row_data,
        None,  # remarks
        custom_fields_str,
        None,  # revision
        synthetic_ref,  # raw_file_data_ID
        profile.instrument_id,
        synthetic_ref,  # pdata_ID
        profile.alarm_level,
        profile.breach_directions,
        profile.breach_status,
        profile.reset_state,
    )


def synthesize_future_rows(
    profiles: list[InstrumentProfile],
    *,
    start_dt: datetime,
    end_dt: datetime,
    seed: int = DEFAULT_SEED,
    start_ref_id: int = 200_000_000,
) -> list[tuple[Any, ...]]:
    rng = random.Random(seed)

    # Pre-generate daily shared group shocks per (type1, subtype1, date) for realistic spatial correlation.
    group_shocks: dict[tuple[str, str, date], float] = {}

    def get_group_shock(type1: str, subtype1: str, d: date) -> float:
        key = (type1, subtype1, d)
        if key not in group_shocks:
            group_shocks[key] = rng.gauss(0.0, 1.0)
        return group_shocks[key]

    masters_by_id: dict[str, InstrumentProfile] = {}
    children_by_parent: dict[str, list[InstrumentProfile]] = defaultdict(list)
    standalone: list[InstrumentProfile] = []

    for p in profiles:
        sub_lower = p.subtype1.lower()
        if sub_lower in MASTER_SUBTYPES:
            masters_by_id[p.instr_id] = p
        elif sub_lower in CHILD_SUBTYPES and p.parent:
            children_by_parent[p.parent].append(p)
        else:
            standalone.append(p)

    # Orphan children whose master is not active are treated as standalone.
    for parent_id, kids in list(children_by_parent.items()):
        if parent_id not in masters_by_id:
            standalone.extend(kids)
            del children_by_parent[parent_id]

    rows: list[tuple[Any, ...]] = []
    ref_counter = start_ref_id

    def synthesize_instrument_series(
        profile: InstrumentProfile,
        schedule: list[datetime],
    ) -> list[tuple[datetime, dict[str, Any], dict[str, Any] | None]]:
        nonlocal ref_counter
        data_state = {col: st.last_value for col, st in profile.data_stats.items()}
        cf_state = {k: st.last_value for k, st in profile.custom_field_stats.items()}
        prev_dt = profile.last_date
        emitted: list[tuple[datetime, dict[str, Any], dict[str, Any] | None]] = []

        for dt in schedule:
            dt_days = max((dt - prev_dt).total_seconds() / 86400.0, 1.0 / 96.0)
            shock = get_group_shock(profile.type1, profile.subtype1, dt.date())

            data_values: dict[str, Any] = dict(profile.raw_data_defaults)
            for col, st in profile.data_stats.items():
                data_state[col] = step_field_value(data_state[col], st, dt_days, rng, shock)
                data_values[col] = format_numeric(data_state[col], st.decimals, as_string=True)

            cf_obj: dict[str, Any] | None = None
            if profile.custom_fields_template is not None:
                cf_obj = dict(profile.custom_fields_template)
                for k, st in profile.custom_field_stats.items():
                    if k in profile.custom_field_relations:
                        src_col, sign = profile.custom_field_relations[k]
                        val = sign * data_state[src_col]
                        cf_state[k] = val
                    else:
                        cf_state[k] = step_field_value(cf_state[k], st, dt_days, rng, shock)
                    cf_obj[k] = format_numeric(cf_state[k], st.decimals, as_string=st.as_string)

            cf_str = json.dumps(cf_obj, separators=(",", ":")) if cf_obj is not None else ""
            ref_counter += 1
            rows.append(_build_row_tuple(profile, dt, data_values, cf_str, ref_counter))
            emitted.append((dt, data_values, cf_obj))
            prev_dt = dt
        return emitted

    # 1. Standalone instruments
    for p in standalone:
        sched = build_schedule(
            p.last_date,
            p.cadence_seconds,
            p.typical_hour,
            p.typical_minute,
            start_dt,
            end_dt,
        )
        if sched:
            synthesize_instrument_series(p, sched)

    # 2. Master + child groups (aligned timestamps + master summary derived from children)
    for master_id, master in masters_by_id.items():
        sched = build_schedule(
            master.last_date,
            master.cadence_seconds,
            master.typical_hour,
            master.typical_minute,
            start_dt,
            end_dt,
        )
        if not sched:
            continue

        kids = sorted(children_by_parent.get(master_id, []), key=lambda c: c.instr_id)
        if not kids:
            synthesize_instrument_series(master, sched)
            continue

        # Synthesize all children on the master's schedule
        child_by_dt: dict[datetime, list[tuple[InstrumentProfile, dict[str, Any] | None]]] = defaultdict(list)
        for kid in kids:
            kid_emitted = synthesize_instrument_series(kid, sched)
            for dt, _dv, cf_obj in kid_emitted:
                child_by_dt[dt].append((kid, cf_obj))

        # Now emit master rows summarizing children at each timestamp
        master_data_state = {col: st.last_value for col, st in master.data_stats.items()}
        master_cf_state = {k: st.last_value for k, st in master.custom_field_stats.items()}
        prev_dt = master.last_date
        for dt in sched:
            dt_days = max((dt - prev_dt).total_seconds() / 86400.0, 1.0 / 96.0)
            shock = get_group_shock(master.type1, master.subtype1, dt.date())
            data_values = dict(master.raw_data_defaults)
            for col, st in master.data_stats.items():
                master_data_state[col] = step_field_value(master_data_state[col], st, dt_days, rng, shock)
                data_values[col] = format_numeric(master_data_state[col], st.decimals, as_string=True)
            cf_obj = dict(master.custom_fields_template) if master.custom_fields_template is not None else None

            if cf_obj is not None:
                kid_cfs = [cf for _, cf in child_by_dt.get(dt, []) if cf]
                calc1_vals = [
                    v for cf in kid_cfs if (v := try_parse_float(cf.get("calculation1"))) is not None
                ]
                calc2_or_3_vals = [
                    v
                    for cf in kid_cfs
                    for key in ("calculation2", "calculation3")
                    if (v := try_parse_float(cf.get(key))) is not None
                ]
                if "calculation4" in cf_obj and calc1_vals:
                    best = max(calc1_vals, key=abs)
                    st4 = master.custom_field_stats.get("calculation4")
                    cf_obj["calculation4"] = format_numeric(
                        best,
                        st4.decimals if st4 else 2,
                        as_string=st4.as_string if st4 else True,
                    )
                if "calculation5" in cf_obj and calc2_or_3_vals:
                    best5 = max(calc2_or_3_vals, key=abs)
                    st5 = master.custom_field_stats.get("calculation5")
                    cf_obj["calculation5"] = format_numeric(
                        best5,
                        st5.decimals if st5 else 2,
                        as_string=st5.as_string if st5 else False,
                    )
                for k, st in master.custom_field_stats.items():
                    if k in ("calculation4", "calculation5"):
                        continue
                    master_cf_state[k] = step_field_value(master_cf_state[k], st, dt_days, rng, shock)
                    cf_obj[k] = format_numeric(master_cf_state[k], st.decimals, as_string=st.as_string)

            cf_str = json.dumps(cf_obj, separators=(",", ":")) if cf_obj is not None else ""
            ref_counter += 1
            rows.append(_build_row_tuple(master, dt, data_values, cf_str, ref_counter))
            prev_dt = dt

    # Sort chronologically by date1 so inserts and range scans are well-clustered.
    rows.sort(key=lambda r: (r[1], r[0]))
    return rows


def ensure_futuredata_table(conn: pymysql.connections.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute("CREATE TABLE IF NOT EXISTS `futuredata` LIKE `mydata`")
        cur.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM information_schema.STATISTICS
            WHERE TABLE_SCHEMA = DATABASE()
              AND TABLE_NAME = 'futuredata'
              AND INDEX_NAME = 'idx_futuredata_date1'
            """
        )
        if int(cur.fetchone()["cnt"]) == 0:
            cur.execute("ALTER TABLE `futuredata` ADD INDEX `idx_futuredata_date1` (`date1`)")
    conn.commit()


def write_futuredata(
    conn: pymysql.connections.Connection,
    rows: list[tuple[Any, ...]],
    *,
    truncate_existing: bool = True,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    ensure_futuredata_table(conn)
    col_sql = ", ".join(f"`{c}`" for c in INSERT_COLUMNS)
    val_sql = ", ".join(["%s"] * len(INSERT_COLUMNS))
    target_table = "futuredata_staging" if truncate_existing else "futuredata"
    insert_sql = f"INSERT INTO `{target_table}` ({col_sql}) VALUES ({val_sql})"

    with conn.cursor() as cur:
        if truncate_existing:
            cur.execute("DROP TABLE IF EXISTS `futuredata_staging`")
            cur.execute("DROP TABLE IF EXISTS `futuredata_old`")
            cur.execute("CREATE TABLE `futuredata_staging` LIKE `futuredata`")
        inserted = 0
        try:
            for idx in range(0, len(rows), batch_size):
                batch = rows[idx : idx + batch_size]
                cur.executemany(insert_sql, batch)
                inserted += len(batch)
                conn.commit()
            if truncate_existing:
                cur.execute(
                    "RENAME TABLE `futuredata` TO `futuredata_old`, `futuredata_staging` TO `futuredata`"
                )
                cur.execute("DROP TABLE IF EXISTS `futuredata_old`")
                conn.commit()
        except Exception:
            conn.rollback()
            if truncate_existing:
                cur.execute("DROP TABLE IF EXISTS `futuredata_staging`")
                conn.commit()
            raise
    return inserted


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate realistic synthetic future readings for all active instruments on the Hanoi clone."
    )
    parser.add_argument("--lookback-days", type=int, default=DEFAULT_LOOKBACK_DAYS)
    parser.add_argument("--horizon-days", type=int, default=DEFAULT_HORIZON_DAYS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--append", action="store_true", help="Append to futuredata instead of truncating first.")
    parser.add_argument("--dry-run", action="store_true", help="Profile and synthesize without writing to the database.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = read_clone_db_config()
    conn = connect_mysql(config)
    try:
        profiles, ref_date = fetch_active_profiles(conn, lookback_days=args.lookback_days)
        if not profiles:
            print("No active instruments found; nothing to generate.", flush=True)
            return 0

        now_utc = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
        start_dt = ref_date.replace(hour=0, minute=0, second=0, microsecond=0)
        end_dt = (max(now_utc, ref_date) + timedelta(days=args.horizon_days)).replace(
            hour=23, minute=59, second=59, microsecond=0
        )

        print(
            f"Synthesizing readings for {len(profiles)} instruments from "
            f"{start_dt:%Y-%m-%d} to {end_dt:%Y-%m-%d} (seed={args.seed})...",
            flush=True,
        )
        rows = synthesize_future_rows(
            profiles,
            start_dt=start_dt,
            end_dt=end_dt,
            seed=args.seed,
        )

        by_type: Counter[tuple[str, str]] = Counter()
        type_by_id = {p.instr_id: (p.type1, p.subtype1) for p in profiles}
        for r in rows:
            by_type[type_by_id.get(r[0], ("", ""))] += 1

        print(f"Synthesized {len(rows):,} rows across {len(by_type)} instrument (type1, subtype1) groups:", flush=True)
        for (t1, s1), cnt in by_type.most_common():
            print(f"  {t1}/{s1}: {cnt:,} rows", flush=True)

        if args.dry_run:
            print("Dry run requested; skipping database write.", flush=True)
            return 0

        inserted = write_futuredata(
            conn,
            rows,
            truncate_existing=not args.append,
            batch_size=args.batch_size,
        )
        print(f"Wrote {inserted:,} rows into futuredata.", flush=True)
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
