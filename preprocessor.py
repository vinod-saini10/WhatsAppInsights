"""
preprocessor.py
===============
Parse exported WhatsApp chat text (Android & iOS, 12h & 24h, with or without
brackets) into an analysis-ready DataFrame.

Supported export patterns
--------------------------
iOS bracket format   : [DD/MM/YYYY, HH:MM:SS] User: message
Android plain format : DD/MM/YYYY, HH:MM - User: message
12-hour / AM-PM      : 1/1/2024, 9:30 am  |  01-01-24, 09:30 AM
Unicode spaces       : narrow no-break space (\\u202f) and non-breaking (\\u00a0)
Multi-line messages  : continuation lines are stitched to the previous record
System notifications : lines without a "user: msg" pattern → group_notification
"""
from __future__ import annotations

import logging
import re
from typing import Iterable

import pandas as pd
from dateutil import parser as date_parser

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Unicode normalisation map
# BOM (\\ufeff) and non-breaking spaces are stripped/replaced.
# NOTE: We do NOT replace \\u202f (narrow no-break space) here because
# WhatsApp uses it between the time digits and AM/PM on some iOS exports.
# We handle it inside _parse_timestamp instead.
# ---------------------------------------------------------------------------
_UNICODE_REPLACEMENTS: dict[str, str] = {
    "\r\n": "\n",
    "\r": "\n",
    "\ufeff": "",   # UTF-8 BOM
    "\u00a0": " ",  # regular no-break space → normal space
}

# ---------------------------------------------------------------------------
# Header regexes
# Pattern 1 – iOS bracket  : [d/m/yyyy, h:mm:ss am] …
# Pattern 2 – Android plain : d/m/yy, h:mm - …  (also yy-mm-dd variants)
# Both are tried in order; the first match wins.
# ---------------------------------------------------------------------------

# iOS / newer iPhone exports
# Examples:
#   [01/01/2024, 9:30:00 am] Alice: hello
#   [1/1/24, 09:30:00 AM] Bob: hi
_HEADER_BRACKET = re.compile(
    r"^\["
    r"(?P<date>\d{1,4}[/\-.]\d{1,2}[/\-.]\d{2,4})"
    r"[,\s]+"
    r"(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:[\s\u202f]*[AaPp][Mm])?)"
    r"\]\s*"
    r"(?P<message>.*)$",
    re.DOTALL,
)

# Android / older WhatsApp exports
# Examples:
#   01/01/2024, 09:30 - Alice: hello
#   1/1/24, 9:30 am - Bob: hi
#   2024-01-01, 09:30 - System: ...
_HEADER_PLAIN = re.compile(
    r"^(?P<date>\d{1,4}[/\-.]\d{1,2}[/\-.]\d{2,4})"
    r"[,\s]+"
    r"(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:[\s\u202f]*[AaPp][Mm])?)"
    r"\s*[-\u2013\u2014:]\s*"
    r"(?P<message>.*)$",
    re.DOTALL,
)

# Splits a message body into "User: text" vs. group notification
_SENDER_RE = re.compile(r"^(?P<user>[^:]{1,200}?):\s(?P<message>.*)$", re.DOTALL)

# Columns emitted by this module (order is preserved in the output DataFrame)
_DEFAULT_COLUMNS: list[str] = [
    "date",
    "user",
    "message",
    "only_date",
    "year",
    "month_num",
    "month",
    "day",
    "day_name",
    "hour",
    "minute",
    "period",
    "message_length",
    "is_media",
    "is_group_notification",
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _normalize_text(data: str) -> str:
    """Normalise line-endings and problematic Unicode characters."""
    result = data
    for source, target in _UNICODE_REPLACEMENTS.items():
        result = result.replace(source, target)
    return result


def _normalize_time_token(time_text: str) -> str:
    """
    Replace narrow no-break space (U+202F) between digits and AM/PM with a
    regular ASCII space so dateutil can parse it correctly.
    """
    # e.g. "9:30\u202fam"  →  "9:30 am"
    return time_text.replace("\u202f", " ").strip()


def _parse_timestamp(date_text: str, time_text: str) -> pd.Timestamp | None:
    """
    Parse a WhatsApp export timestamp robustly.

    Tries both day-first and month-first interpretations and returns the
    first successful parse.  Returns *None* if all attempts fail so callers
    can decide how to handle invalid rows.
    """
    # Normalise the time token so narrow no-break space doesn't break dateutil
    clean_time = _normalize_time_token(time_text)
    raw_value = f"{date_text} {clean_time}".strip()

    for dayfirst in (True, False):
        try:
            parsed = date_parser.parse(raw_value, dayfirst=dayfirst, fuzzy=True)
            return pd.Timestamp(parsed)
        except (ValueError, TypeError, OverflowError):
            continue

    logger.debug("Could not parse timestamp: %r", raw_value)
    return None


def _match_header(line: str) -> re.Match[str] | None:
    """
    Try both header patterns and return the first match, or *None*.
    Bracket format is tried first because it is more specific.
    """
    return _HEADER_BRACKET.match(line) or _HEADER_PLAIN.match(line)


def _split_sender_and_message(message_text: str) -> tuple[str, str]:
    """
    Attempt to split a message body into (sender, body).

    Falls back to (``"group_notification"``, full text) when no colon-separated
    user pattern is found — this covers system messages, encryption notices, etc.
    """
    stripped = message_text.strip()
    match = _SENDER_RE.match(stripped)
    if match:
        user = match.group("user").strip()
        body = match.group("message").strip()
        # Guard against empty user or body (edge-case: ":" at the start)
        if user and body:
            return user, body
    return "group_notification", stripped


def _build_records(lines: Iterable[str]) -> list[dict[str, str]]:
    """
    Stitch raw text lines into structured chat records.

    Lines that do not match either header pattern are appended to the
    ``message_text`` of the previous record (multi-line message support).
    Lines before the first valid timestamp are silently discarded.
    """
    records: list[dict[str, str]] = []
    current: dict[str, str] | None = None

    for raw_line in lines:
        # Strip BOM that may appear mid-file (rare but possible)
        line = raw_line.strip("\ufeff").rstrip()
        if not line:
            continue

        match = _match_header(line)
        if match:
            if current is not None:
                records.append(current)
            current = {
                "date_text": match.group("date"),
                "time_text": match.group("time"),
                "message_text": match.group("message") or "",
            }
        elif current is not None:
            # Continuation line: append to existing message with a newline
            current["message_text"] = (
                f"{current['message_text']}\n{line}".strip()
            )
        # else: leading noise before the first timestamp — discard

    if current is not None:
        records.append(current)

    return records


def _add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all time-derived columns and feature flags to the parsed DataFrame.
    All operations are vectorised.
    """
    dt = df["date"].dt

    df["only_date"] = dt.date
    df["year"]      = dt.year
    df["month_num"] = dt.month
    df["month"]     = dt.month_name()
    df["day"]       = dt.day
    df["day_name"]  = dt.day_name()
    df["hour"]      = dt.hour
    df["minute"]    = dt.minute
    df["period"]    = df["hour"].apply(
        lambda h: f"{h:02d}-{(h + 1) % 24:02d}"
    )

    # Word count per message (NaN-safe)
    df["message_length"] = (
        df["message"].str.split().str.len().fillna(0).astype(int)
    )

    # Feature flags
    df["is_media"] = df["message"].str.contains(
        r"<media omitted>|image omitted|video omitted|audio omitted|sticker omitted",
        case=False,
        na=False,
        regex=True,
    )
    df["is_group_notification"] = df["user"].eq("group_notification")

    return df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def preprocess(data: str) -> pd.DataFrame:
    """
    Parse exported WhatsApp chat text into an analysis-ready DataFrame.

    Parameters
    ----------
    data:
        Raw string content of the exported ``.txt`` file.

    Returns
    -------
    pd.DataFrame
        Columns: date, user, message, only_date, year, month_num, month,
        day, day_name, hour, minute, period, message_length, is_media,
        is_group_notification.
        Returns an empty DataFrame with those columns if parsing fails.

    Raises
    ------
    TypeError
        If *data* is not a string.
    """
    if not isinstance(data, str):
        raise TypeError(
            f"Expected the WhatsApp export content as a str, got {type(data).__name__}."
        )

    normalized = _normalize_text(data)
    records = _build_records(normalized.split("\n"))

    if not records:
        logger.warning("No chat records could be parsed from the provided data.")
        return pd.DataFrame(columns=_DEFAULT_COLUMNS)

    df = pd.DataFrame.from_records(records)

    # --- Parse timestamps ------------------------------------------------
    timestamps = [
        _parse_timestamp(row["date_text"], row["time_text"])
        for _, row in df.iterrows()
    ]
    df["date"] = pd.to_datetime(
        pd.Series(timestamps, dtype="object"), errors="coerce"
    )

    invalid_count = df["date"].isna().sum()
    if invalid_count:
        logger.warning(
            "%d row(s) had unparseable timestamps and will be dropped.", invalid_count
        )

    df = df.dropna(subset=["date"]).copy()
    if df.empty:
        logger.warning("All parsed rows had invalid timestamps.")
        return pd.DataFrame(columns=_DEFAULT_COLUMNS)

    # --- Split sender / message body ------------------------------------
    splits = df["message_text"].map(_split_sender_and_message)
    df["user"]    = splits.map(lambda t: t[0])
    df["message"] = splits.map(lambda t: t[1])

    df.drop(columns=["date_text", "time_text", "message_text"], inplace=True)
    df["message"] = df["message"].fillna("").astype(str)
    df["user"]    = df["user"].fillna("group_notification").astype(str)

    df = df.sort_values("date").reset_index(drop=True)

    # --- Derived columns ------------------------------------------------
    df = _add_derived_columns(df)

    logger.info(
        "Parsed %d messages from %d unique users.",
        len(df),
        df.loc[~df["is_group_notification"], "user"].nunique(),
    )

    # Respect _DEFAULT_COLUMNS order; append any extra columns at the end
    ordered = [c for c in _DEFAULT_COLUMNS if c in df.columns]
    extra   = [c for c in df.columns if c not in ordered]
    return df[ordered + extra]