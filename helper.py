"""
helper.py
=========
All analytics functions for the WhatsApp Chat Analyzer dashboard.

Design principles
-----------------
* Every public function accepts an optional DataFrame and returns a safe
  default (empty Series / DataFrame / dict) instead of raising.
* Emoji extraction uses the modern ``emoji.emoji_list()`` API (emoji >= 2.0).
* Word tokenisation is fully vectorised via pandas string methods.
* PDF generation gracefully falls back to CSV when reportlab is absent.
* No deprecated pandas, matplotlib, or streamlit APIs are used.
"""
from __future__ import annotations

import io
import logging
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import emoji
import pandas as pd
from wordcloud import WordCloud

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SYSTEM_USER = "group_notification"

DAY_ORDER: list[str] = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
]

MONTH_ORDER: list[str] = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December",
]

MEDIA_PATTERN = re.compile(
    r"<media omitted>|image omitted|video omitted|audio omitted|sticker omitted",
    re.IGNORECASE,
)
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WORD_PATTERN = re.compile(r"\b[\w']+\b", re.UNICODE)

STOP_WORD_FILE = Path(__file__).with_name("stop_hinglish.txt")

# ---------------------------------------------------------------------------
# Internal frame helpers
# ---------------------------------------------------------------------------


def _ensure_dataframe(df: pd.DataFrame | None) -> pd.DataFrame:
    """Return a safe copy of *df*, or an empty frame with minimal columns."""
    if isinstance(df, pd.DataFrame):
        return df.copy()
    logger.warning("Expected a pandas DataFrame, got %s.", type(df).__name__)
    return pd.DataFrame(columns=["user", "message", "date"])


def _prepare_frame(selected_user: str, df: pd.DataFrame | None) -> pd.DataFrame:
    """
    Return a filtered copy of *df* ready for analysis.

    * Fills NaN in ``user`` / ``message`` columns.
    * Drops rows where ``message`` is blank.
    * Filters to *selected_user* when it is not ``"Overall"``.
    """
    frame = _ensure_dataframe(df)
    if frame.empty:
        return frame

    for col in ("user", "message"):
        if col not in frame.columns:
            frame[col] = ""

    frame["user"]    = frame["user"].fillna("").astype(str)
    frame["message"] = frame["message"].fillna("").astype(str)
    frame = frame[frame["message"].str.strip().ne("")]

    if selected_user != "Overall":
        frame = frame[frame["user"].eq(selected_user)]

    return frame.reset_index(drop=True)


def _chat_messages(frame: pd.DataFrame) -> pd.DataFrame:
    """Return only real user messages, excluding system/group notifications."""
    if frame.empty:
        return frame
    mask = frame["user"].ne(SYSTEM_USER) & frame["message"].str.strip().ne("")
    return frame.loc[mask].copy()


# ---------------------------------------------------------------------------
# Stop-word loading
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _load_stop_words() -> frozenset[str]:
    """Load the Hinglish stop-word list once and cache it."""
    stop_words: set[str] = set()
    try:
        with STOP_WORD_FILE.open("r", encoding="utf-8") as fh:
            for line in fh:
                word = line.strip().lower()
                if word:
                    stop_words.add(word)
    except FileNotFoundError:
        logger.warning("Stop-word file not found at %s.", STOP_WORD_FILE)
    except OSError:
        logger.exception("Unable to read stop-word file.")
    return frozenset(stop_words)


# ---------------------------------------------------------------------------
# Text extraction helpers
# ---------------------------------------------------------------------------


def _word_tokens(series: pd.Series) -> pd.Series:
    """
    Tokenise a Series of message strings into individual lowercase words.
    Fully vectorised — no Python-level loops.
    """
    if series.empty:
        return pd.Series(dtype="string")
    tokens = series.str.lower().str.findall(WORD_PATTERN)
    return tokens.explode().dropna().astype(str)


def _extract_urls(series: pd.Series) -> list[str]:
    """Return a flat list of all URLs found in the message series."""
    if series.empty:
        return []
    urls: list[str] = []
    for text in series:
        urls.extend(
            match.rstrip(".,);]>'\"")
            for match in URL_PATTERN.findall(str(text))
        )
    return urls


def _extract_emojis(series: pd.Series) -> list[str]:
    """
    Return a flat list of every emoji character found across all messages.
    Uses ``emoji.emoji_list()`` (emoji >= 2.0 API).
    Per-message errors are logged and skipped — never crash the caller.
    """
    if series.empty:
        return []
    emojis: list[str] = []
    for text in series:
        try:
            emojis.extend(entry["emoji"] for entry in emoji.emoji_list(str(text)))
        except Exception:  # noqa: BLE001
            logger.debug("Emoji extraction failed for one message; skipping.")
    return emojis


def _media_mask(series: pd.Series) -> pd.Series:
    """Boolean mask: True where a message represents a media attachment."""
    return series.str.contains(MEDIA_PATTERN, na=False)


def _empty_count_frame() -> pd.DataFrame:
    """Return an empty two-column frame used by emoji / word helpers."""
    return pd.DataFrame(columns=[0, 1])


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def fetch_stats(
    selected_user: str, df: pd.DataFrame | None
) -> tuple[int, int, int, int]:
    """
    Return (total_messages, total_words, media_messages, links).
    All values are integers; returns (0, 0, 0, 0) on empty data.
    """
    frame = _prepare_frame(selected_user, df)
    if frame.empty:
        return 0, 0, 0, 0

    chat = _chat_messages(frame)
    msg_series = chat["message"] if not chat.empty else pd.Series(dtype=str)

    num_messages       = int(frame.shape[0])
    num_words          = int(_word_tokens(msg_series).shape[0])
    num_media          = int(_media_mask(frame["message"]).sum())
    num_links          = int(len(_extract_urls(msg_series)))

    return num_messages, num_words, num_media, num_links


def average_messages_per_day(
    selected_user: str, df: pd.DataFrame | None
) -> float:
    """Return the average number of messages per active day (float, 2 d.p.)."""
    frame = _prepare_frame(selected_user, df)
    if frame.empty or "only_date" not in frame.columns:
        return 0.0
    active_days = max(int(frame["only_date"].nunique()), 1)
    return round(frame.shape[0] / active_days, 2)


def longest_conversation_streak(
    selected_user: str, df: pd.DataFrame | None
) -> dict[str, Any]:
    """
    Find the longest consecutive-day streak with at least one message.

    Returns a dict with keys ``streak_days``, ``start_date``, ``end_date``.
    All values are 0 / None on empty data.
    """
    frame = _prepare_frame(selected_user, df)
    default = {"streak_days": 0, "start_date": None, "end_date": None}
    if frame.empty or "date" not in frame.columns:
        return default

    dates = (
        pd.to_datetime(frame["date"], errors="coerce")
        .dt.normalize()
        .dropna()
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )
    if dates.empty:
        return default

    # Group consecutive days: a new group starts wherever the gap != 1 day
    streak_groups  = dates.diff().dt.days.ne(1).cumsum()
    streak_sizes   = dates.groupby(streak_groups).size()
    best_group     = int(streak_sizes.idxmax())
    best_dates     = dates.groupby(streak_groups).get_group(best_group)

    return {
        "streak_days": int(streak_sizes.loc[best_group]),
        "start_date":  best_dates.iloc[0].date(),
        "end_date":    best_dates.iloc[-1].date(),
    }


def response_time_analysis(
    selected_user: str, df: pd.DataFrame | None
) -> dict[str, Any]:
    """
    Estimate response-time statistics in minutes.

    For ``"Overall"`` mode every sender-change is treated as a response.
    For a specific user, we find messages they sent after someone else did.

    Returns dict with ``average_minutes``, ``median_minutes``, ``samples``.
    """
    default = {"average_minutes": 0.0, "median_minutes": 0.0, "samples": 0}
    frame = _prepare_frame("Overall", df)
    if frame.empty or "date" not in frame.columns:
        return default

    frame = frame.sort_values("date").reset_index(drop=True)
    frame = frame[frame["user"].ne(SYSTEM_USER)].reset_index(drop=True)

    if frame.shape[0] < 2:
        return default

    if selected_user == "Overall":
        # Any message after a different sender counts as a response
        changed_sender = frame["user"].ne(frame["user"].shift())
        gaps_minutes   = frame["date"].diff().dt.total_seconds().div(60)
        samples        = gaps_minutes[changed_sender & gaps_minutes.notna()]
    else:
        # Find rows where the *current* user replied after someone else
        # Use boolean indexing on the full frame — no reset_index misalignment
        is_target_user  = frame["user"].eq(selected_user)
        prev_is_other   = frame["user"].shift().ne(selected_user) & frame["user"].shift().notna()
        is_response     = is_target_user & prev_is_other
        gaps_minutes    = frame["date"].diff().dt.total_seconds().div(60)
        samples         = gaps_minutes[is_response & gaps_minutes.notna()]

    samples = samples.dropna()
    if samples.empty:
        return default

    return {
        "average_minutes": round(float(samples.mean()),   2),
        "median_minutes":  round(float(samples.median()), 2),
        "samples":         int(samples.shape[0]),
    }


def most_active_hour(
    selected_user: str, df: pd.DataFrame | None
) -> pd.Series:
    """Return a Series indexed 0-23 with message counts per hour."""
    frame = _prepare_frame(selected_user, df)
    if frame.empty or "hour" not in frame.columns:
        return pd.Series(dtype=int)
    counts = frame["hour"].value_counts().sort_index()
    return counts.reindex(range(24), fill_value=0)


# ---------------------------------------------------------------------------
# Timeline helpers
# ---------------------------------------------------------------------------


def monthly_timeline(
    selected_user: str, df: pd.DataFrame | None
) -> pd.DataFrame:
    """Return monthly message counts with a ``time`` label column."""
    frame = _prepare_frame(selected_user, df)
    if frame.empty or "date" not in frame.columns:
        return pd.DataFrame(columns=["year", "month_num", "month", "message", "time"])

    timeline = frame.assign(
        year      = frame["date"].dt.year,
        month_num = frame["date"].dt.month,
        month     = frame["date"].dt.month_name(),
    ).groupby(["year", "month_num", "month"], as_index=False)["message"].count()

    timeline = timeline.sort_values(["year", "month_num"]).reset_index(drop=True)
    timeline["time"] = timeline["month"] + "-" + timeline["year"].astype(str)
    return timeline


def daily_timeline(
    selected_user: str, df: pd.DataFrame | None
) -> pd.DataFrame:
    """Return daily message counts sorted by date."""
    frame = _prepare_frame(selected_user, df)
    if frame.empty or "only_date" not in frame.columns:
        return pd.DataFrame(columns=["only_date", "message"])

    return (
        frame.groupby("only_date", as_index=False)
        .agg(message=("message", "count"))
        .sort_values("only_date")
        .reset_index(drop=True)
    )


def week_activity_map(
    selected_user: str, df: pd.DataFrame | None
) -> pd.Series:
    """Return message counts indexed by day-of-week in calendar order."""
    frame = _prepare_frame(selected_user, df)
    if frame.empty or "day_name" not in frame.columns:
        return pd.Series(dtype=int)
    counts = frame["day_name"].value_counts()
    return counts.reindex(DAY_ORDER, fill_value=0)


def month_activity_map(
    selected_user: str, df: pd.DataFrame | None
) -> pd.Series:
    """Return message counts indexed by month name in calendar order."""
    frame = _prepare_frame(selected_user, df)
    if frame.empty or "month" not in frame.columns:
        return pd.Series(dtype=int)
    counts = frame["month"].value_counts()
    return counts.reindex(MONTH_ORDER, fill_value=0)


def activity_heatmap(
    selected_user: str, df: pd.DataFrame | None
) -> pd.DataFrame:
    """
    Build a pivot table suitable for ``sns.heatmap``.

    Rows = day names (Monday … Sunday), columns = hour periods (00-01 … 23-00).
    Returns an empty DataFrame if required columns are absent.
    """
    frame = _prepare_frame(selected_user, df)
    required = {"day_name", "period", "message"}
    if frame.empty or not required.issubset(frame.columns):
        return pd.DataFrame()

    heatmap = frame.pivot_table(
        index="day_name",
        columns="period",
        values="message",
        aggfunc="count",
        fill_value=0,
    )
    heatmap = heatmap.reindex(DAY_ORDER)
    # Sort period columns numerically by the starting hour (e.g. "09-10" → 9)
    sorted_cols = sorted(
        heatmap.columns,
        key=lambda c: int(str(c).split("-")[0]) if str(c).split("-")[0].isdigit() else 0,
    )
    return heatmap.reindex(columns=sorted_cols).fillna(0)


def monthly_growth(
    selected_user: str, df: pd.DataFrame | None
) -> pd.DataFrame:
    """
    Return month-over-month message growth.

    Columns: ``month`` (str, e.g. "2024-01"), ``messages`` (int),
    ``growth_pct`` (float).
    """
    frame = _prepare_frame(selected_user, df)
    if frame.empty or "date" not in frame.columns:
        return pd.DataFrame(columns=["month", "messages", "growth_pct"])

    # Convert to YYYY-MM string directly to avoid Period objects in display
    frame = frame.copy()
    frame["month_label"] = frame["date"].dt.to_period("M").astype(str)
    monthly = (
        frame.groupby("month_label")
        .size()
        .reset_index(name="messages")
        .rename(columns={"month_label": "month"})
    )
    monthly["growth_pct"] = (
        monthly["messages"].pct_change().mul(100).round(2).fillna(0.0)
    )
    return monthly[["month", "messages", "growth_pct"]]


# ---------------------------------------------------------------------------
# User-level helpers
# ---------------------------------------------------------------------------


def most_busy_users(
    df: pd.DataFrame | None,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Return (top-10 user message counts, percentage DataFrame).
    Excludes system/group-notification rows.
    """
    frame = _ensure_dataframe(df)
    empty_series = pd.Series(dtype=int)
    empty_df     = pd.DataFrame(columns=["name", "percent"])

    if frame.empty or "user" not in frame.columns:
        return empty_series, empty_df

    filtered = frame[frame["user"].ne(SYSTEM_USER)]
    if filtered.empty:
        return empty_series, empty_df

    counts  = filtered["user"].value_counts().head(10)
    percent = (counts / counts.sum() * 100).round(2).reset_index()
    percent.columns = ["name", "percent"]
    return counts, percent


def compare_users(
    df: pd.DataFrame | None,
    users: list[str] | None = None,
) -> pd.DataFrame:
    """
    Build a per-user statistics table.

    Columns: user, messages, words, media_messages, links, avg_message_length.
    Uses a single vectorised groupby pass instead of per-user loops.
    """
    frame = _ensure_dataframe(df)
    empty_cols = ["user", "messages", "words", "media_messages",
                  "links", "avg_message_length"]
    if frame.empty or "user" not in frame.columns:
        return pd.DataFrame(columns=empty_cols)

    all_users = [
        u for u in frame["user"].dropna().astype(str).unique()
        if u != SYSTEM_USER
    ]
    target_users = [u for u in (users or all_users) if u in all_users]
    if not target_users:
        return pd.DataFrame(columns=empty_cols)

    sub = frame[frame["user"].isin(target_users)].copy()
    sub["message"] = sub["message"].fillna("").astype(str)

    # Vectorised aggregations
    msg_counts      = sub.groupby("user").size().rename("messages")
    word_counts     = (
        sub.assign(
            word_count=sub["message"].str.split().str.len().fillna(0).astype(int)
        )
        .groupby("user")["word_count"]
        .sum()
        .rename("words")
    )
    media_counts    = (
        sub.assign(is_media=_media_mask(sub["message"]))
        .groupby("user")["is_media"]
        .sum()
        .rename("media_messages")
    )
    avg_len         = (
        sub.assign(
            msg_len=sub["message"].str.split().str.len().fillna(0).astype(float)
        )
        .groupby("user")["msg_len"]
        .mean()
        .round(2)
        .rename("avg_message_length")
    )

    # URL counts still require per-message iteration — but only once over sub
    url_per_user: dict[str, int] = {}
    for user_name, grp in sub.groupby("user"):
        url_per_user[str(user_name)] = len(_extract_urls(grp["message"]))
    link_counts = pd.Series(url_per_user, name="links")

    result = (
        pd.concat(
            [msg_counts, word_counts, media_counts, link_counts, avg_len],
            axis=1,
        )
        .fillna(0)
        .astype({"messages": int, "words": int, "media_messages": int, "links": int})
        .reset_index()
        .rename(columns={"index": "user"})
    )

    # Ensure the "user" column has the right name after reset_index
    if "user" not in result.columns and result.index.name == "user":
        result = result.reset_index()

    return result.sort_values("messages", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Text analysis
# ---------------------------------------------------------------------------


def create_wordcloud(
    selected_user: str, df: pd.DataFrame | None
) -> WordCloud:
    """
    Generate a WordCloud from the chat messages.

    Always returns a WordCloud (falls back to a placeholder phrase on empty
    data) so callers never need to handle None.
    """
    frame = _prepare_frame(selected_user, df)
    chat  = _chat_messages(frame)
    stop_words = _load_stop_words()

    if chat.empty:
        source_text = "WhatsApp chat analysis"
    else:
        tokens = _word_tokens(chat["message"])
        if stop_words:
            tokens = tokens[~tokens.isin(stop_words)]
        source_text = " ".join(tokens.tolist()).strip() or "WhatsApp chat analysis"

    return WordCloud(
        width=800,
        height=500,
        min_font_size=10,
        background_color="white",
        collocations=False,
    ).generate(source_text)


def most_common_words(
    selected_user: str, df: pd.DataFrame | None
) -> pd.DataFrame:
    """
    Return the top-20 most common words as a two-column DataFrame [word, count].
    Stop words and single-character tokens are excluded.
    """
    frame = _prepare_frame(selected_user, df)
    chat  = _chat_messages(frame)
    if chat.empty:
        return _empty_count_frame()

    stop_words = _load_stop_words()
    tokens = _word_tokens(chat["message"])

    if stop_words:
        tokens = tokens[~tokens.isin(stop_words)]

    # Drop single-character tokens (noise)
    tokens = tokens[tokens.str.len() > 1]

    if tokens.empty:
        return _empty_count_frame()

    return pd.DataFrame(Counter(tokens).most_common(20))


def emoji_helper(
    selected_user: str, df: pd.DataFrame | None
) -> pd.DataFrame:
    """
    Return emoji frequency as a two-column DataFrame [emoji, count].
    Returns an empty frame when no emojis are found.
    """
    frame = _prepare_frame(selected_user, df)
    if frame.empty:
        return _empty_count_frame()

    emojis = _extract_emojis(frame["message"])
    if not emojis:
        return _empty_count_frame()

    return pd.DataFrame(Counter(emojis).most_common(), columns=[0, 1])


def top_shared_domains(
    selected_user: str, df: pd.DataFrame | None
) -> pd.DataFrame:
    """Return the top-10 most frequently shared domains."""
    frame = _prepare_frame(selected_user, df)
    empty = pd.DataFrame(columns=["domain", "count"])
    if frame.empty:
        return empty

    urls = _extract_urls(_chat_messages(frame)["message"])
    if not urls:
        return empty

    domains: list[str] = []
    for url in urls:
        try:
            parsed = urlparse(url if url.startswith("http") else f"https://{url}")
            domain = parsed.netloc.lower().replace("www.", "")
            if domain:
                domains.append(domain)
        except Exception:  # noqa: BLE001
            continue

    if not domains:
        return empty

    return pd.DataFrame(Counter(domains).most_common(10), columns=["domain", "count"])


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


def build_summary_report(
    selected_user: str, df: pd.DataFrame | None
) -> pd.DataFrame:
    """
    Build a flat metric / value DataFrame suitable for CSV export or display.
    Never raises; returns an empty frame on total failure.
    """
    try:
        stats       = fetch_stats(selected_user, df)
        active_hour = most_active_hour(selected_user, df)
        response    = response_time_analysis(selected_user, df)
        streak      = longest_conversation_streak(selected_user, df)
        avg_per_day = average_messages_per_day(selected_user, df)

        # Guard idxmax on all-zero series
        non_zero = active_hour[active_hour > 0]
        top_hour       = int(non_zero.idxmax()) if not non_zero.empty else None
        top_hour_count = int(non_zero.max())     if not non_zero.empty else 0

        rows = [
            {"metric": "messages",                 "value": stats[0]},
            {"metric": "words",                    "value": stats[1]},
            {"metric": "media_messages",           "value": stats[2]},
            {"metric": "links",                    "value": stats[3]},
            {"metric": "average_messages_per_day", "value": avg_per_day},
            {"metric": "longest_streak_days",      "value": streak["streak_days"]},
            {"metric": "most_active_hour",         "value": top_hour if top_hour is not None else ""},
            {"metric": "most_active_hour_messages","value": top_hour_count},
            {"metric": "average_response_minutes", "value": response["average_minutes"]},
            {"metric": "median_response_minutes",  "value": response["median_minutes"]},
            {"metric": "response_time_samples",    "value": response["samples"]},
            {"metric": "streak_start",             "value": str(streak["start_date"] or "")},
            {"metric": "streak_end",               "value": str(streak["end_date"]   or "")},
        ]
        return pd.DataFrame(rows)
    except Exception:  # noqa: BLE001
        logger.exception("build_summary_report failed.")
        return pd.DataFrame(columns=["metric", "value"])



def interesting_facts(
    selected_user: str, df: pd.DataFrame | None
) -> list[dict]:
    """
    Derive 8–15 human-readable insight cards from the chat data.

    Each card is a dict with keys:
        icon        – emoji or short symbol
        title       – short headline (≤ 5 words)
        description – one or two plain-English sentences
        color       – hex accent colour for the card
        tooltip     – optional extra detail shown on hover

    Returns an empty list on insufficient data.
    """
    frame = _prepare_frame(selected_user, df)
    if frame.empty:
        return []

    chat = _chat_messages(frame)
    facts: list[dict] = []

    # ------------------------------------------------------------------
    # 1. Total messages
    # ------------------------------------------------------------------
    total_msgs = int(frame.shape[0])
    if total_msgs > 0:
        facts.append({
            "icon": "💬",
            "title": "Total Messages Sent",
            "description": f"You exchanged <b>{total_msgs:,}</b> messages in total.",
            "color": "#6366f1",
            "tooltip": "Counts every message including media and system notifications.",
        })

    # ------------------------------------------------------------------
    # 2. Total words
    # ------------------------------------------------------------------
    if not chat.empty:
        total_words = int(_word_tokens(chat["message"]).shape[0])
        if total_words > 0:
            facts.append({
                "icon": "📝",
                "title": "Words Written",
                "description": f"Together you wrote <b>{total_words:,}</b> words — that's a small novel!",
                "color": "#0ea5e9",
                "tooltip": "Word count excludes stop words and very short tokens.",
            })

    # ------------------------------------------------------------------
    # 3. Busiest day of the week
    # ------------------------------------------------------------------
    if "day_name" in frame.columns:
        day_counts = frame["day_name"].value_counts()
        if not day_counts.empty:
            top_day = str(day_counts.idxmax())
            top_day_n = int(day_counts.max())
            facts.append({
                "icon": "📅",
                "title": "Busiest Day of Week",
                "description": f"<b>{top_day}</b> is your busiest day with {top_day_n:,} messages sent.",
                "color": "#f59e0b",
                "tooltip": "Based on all messages across the entire chat history.",
            })

    # ------------------------------------------------------------------
    # 4. Most active time of day
    # ------------------------------------------------------------------
    active_hour_series = most_active_hour(selected_user, df)
    non_zero = active_hour_series[active_hour_series > 0]
    if not non_zero.empty:
        top_h = int(non_zero.idxmax())
        end_h = (top_h + 1) % 24
        def _fmt(h: int) -> str:
            suffix = "AM" if h < 12 else "PM"
            display = h % 12 or 12
            return f"{display} {suffix}"
        facts.append({
            "icon": "🕐",
            "title": "Peak Chat Hour",
            "description": f"Most conversations happen between <b>{_fmt(top_h)}</b> and <b>{_fmt(end_h)}</b>.",
            "color": "#ec4899",
            "tooltip": f"Hour {top_h:02d}:00 had the most messages on average.",
        })

    # ------------------------------------------------------------------
    # 5. Favourite emoji
    # ------------------------------------------------------------------
    emoji_df = emoji_helper(selected_user, df)
    if not emoji_df.empty:
        fav_emoji = str(emoji_df.iloc[0][0])
        fav_count = int(emoji_df.iloc[0][1])
        facts.append({
            "icon": fav_emoji,
            "title": "Favourite Emoji",
            "description": f"<b>{fav_emoji}</b> is your most-used emoji, sent <b>{fav_count:,}</b> times.",
            "color": "#f97316",
            "tooltip": f"You used {len(emoji_df)} unique emojis in total.",
        })

    # ------------------------------------------------------------------
    # 6. Longest chat streak
    # ------------------------------------------------------------------
    streak = longest_conversation_streak(selected_user, df)
    if streak["streak_days"] and streak["streak_days"] > 1:
        facts.append({
            "icon": "🔥",
            "title": "Longest Chat Streak",
            "description": f"Your longest streak was <b>{streak['streak_days']} days</b> in a row without missing a day.",
            "color": "#ef4444",
            "tooltip": (
                f"Streak ran from {streak['start_date']} to {streak['end_date']}."
                if streak["start_date"] else "Keep the conversation going!"
            ),
        })

    # ------------------------------------------------------------------
    # 7. Media files shared
    # ------------------------------------------------------------------
    _, _, num_media, _ = fetch_stats(selected_user, df)
    if num_media > 0:
        facts.append({
            "icon": "📸",
            "title": "Media Files Shared",
            "description": f"You shared <b>{num_media:,}</b> photos, videos, and audio clips.",
            "color": "#10b981",
            "tooltip": "Counts images, videos, audio, and stickers marked as omitted.",
        })

    # ------------------------------------------------------------------
    # 8. Links shared
    # ------------------------------------------------------------------
    _, _, _, num_links = fetch_stats(selected_user, df)
    if num_links > 0:
        facts.append({
            "icon": "🔗",
            "title": "Links Shared",
            "description": f"<b>{num_links:,}</b> links were shared throughout the conversation.",
            "color": "#8b5cf6",
            "tooltip": "Includes http and www links found in messages.",
        })

    # ------------------------------------------------------------------
    # 9. Busiest month
    # ------------------------------------------------------------------
    if "month" in frame.columns:
        month_counts = frame["month"].value_counts()
        if not month_counts.empty:
            top_month = str(month_counts.idxmax())
            top_month_n = int(month_counts.max())
            facts.append({
                "icon": "🗓️",
                "title": "Busiest Month",
                "description": f"<b>{top_month}</b> was your busiest month with {top_month_n:,} messages.",
                "color": "#14b8a6",
                "tooltip": "Based on calendar month names across all years.",
            })

    # ------------------------------------------------------------------
    # 10. Average messages per day
    # ------------------------------------------------------------------
    avg_per_day = average_messages_per_day(selected_user, df)
    if avg_per_day and avg_per_day > 0:
        facts.append({
            "icon": "📊",
            "title": "Messages per Day",
            "description": f"On average, you sent <b>{avg_per_day}</b> messages every active day.",
            "color": "#3b82f6",
            "tooltip": "Calculated over all days that had at least one message.",
        })

    # ------------------------------------------------------------------
    # 11. Most talkative user (Overall mode only)
    # ------------------------------------------------------------------
    if selected_user == "Overall":
        busy_users, _ = most_busy_users(df)
        if not busy_users.empty and len(busy_users) >= 2:
            top_user = str(busy_users.index[0])
            top_user_n = int(busy_users.iloc[0])
            facts.append({
                "icon": "🏆",
                "title": "Most Talkative Person",
                "description": f"<b>{top_user}</b> sent the most messages — <b>{top_user_n:,}</b> in total!",
                "color": "#eab308",
                "tooltip": "Ranked by total message count across the whole chat.",
            })

    # ------------------------------------------------------------------
    # 12. Response time
    # ------------------------------------------------------------------
    response = response_time_analysis(selected_user, df)
    if response["samples"] and response["average_minutes"] > 0:
        avg_min = response["average_minutes"]
        if avg_min < 60:
            time_str = f"{avg_min:.0f} minute{'s' if avg_min != 1 else ''}"
        elif avg_min < 1440:
            hrs = round(avg_min / 60, 1)
            time_str = f"{hrs} hour{'s' if hrs != 1 else ''}"
        else:
            days = round(avg_min / 1440, 1)
            time_str = f"{days} day{'s' if days != 1 else ''}"
        facts.append({
            "icon": "⚡",
            "title": "Average Reply Speed",
            "description": f"Messages are typically replied to within <b>{time_str}</b>.",
            "color": "#06b6d4",
            "tooltip": f"Median response time: {response['median_minutes']:.0f} min. Based on {response['samples']:,} reply pairs.",
        })

    # ------------------------------------------------------------------
    # 13. Most common word
    # ------------------------------------------------------------------
    common_words = most_common_words(selected_user, df)
    if not common_words.empty:
        top_word = str(common_words.iloc[0][0])
        top_word_n = int(common_words.iloc[0][1])
        facts.append({
            "icon": "💡",
            "title": "Most Used Word",
            "description": f"The word <b>'{top_word}'</b> appeared <b>{top_word_n:,}</b> times in the chat.",
            "color": "#a855f7",
            "tooltip": "Stop words and single-character tokens are excluded from the count.",
        })

    # ------------------------------------------------------------------
    # 14. Chat lifespan
    # ------------------------------------------------------------------
    if "date" in frame.columns:
        valid_dates = pd.to_datetime(frame["date"], errors="coerce").dropna()
        if not valid_dates.empty:
            span_days = (valid_dates.max() - valid_dates.min()).days
            if span_days > 0:
                if span_days >= 365:
                    span_str = f"{span_days // 365} year{'s' if span_days // 365 != 1 else ''}, {span_days % 365} days"
                else:
                    span_str = f"{span_days} day{'s' if span_days != 1 else ''}"
                facts.append({
                    "icon": "⏳",
                    "title": "Chat Lifespan",
                    "description": f"This conversation has been going on for <b>{span_str}</b>.",
                    "color": "#64748b",
                    "tooltip": f"First message: {valid_dates.min().date()} · Last message: {valid_dates.max().date()}",
                })

    # ------------------------------------------------------------------
    # 15. Unique days active
    # ------------------------------------------------------------------
    if "only_date" in frame.columns:
        unique_days = int(frame["only_date"].nunique())
        if unique_days > 1:
            facts.append({
                "icon": "📆",
                "title": "Active Days",
                "description": f"You were active on <b>{unique_days:,}</b> different days — always keeping the chat alive!",
                "color": "#84cc16",
                "tooltip": "Number of calendar days that had at least one message.",
            })

    return facts


def generate_pdf_report(
    selected_user: str, df: pd.DataFrame | None
) -> bytes:
    """
    Generate a PDF summary using reportlab.

    Falls back to UTF-8 encoded CSV bytes when reportlab is not installed,
    so the download button always has something to offer.
    """
    try:
        from reportlab.lib import colors  # noqa: PLC0415
        from reportlab.lib.pagesizes import A4  # noqa: PLC0415
        from reportlab.lib.styles import getSampleStyleSheet  # noqa: PLC0415
        from reportlab.platypus import (  # noqa: PLC0415
            Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
        )
    except ImportError:
        logger.warning(
            "reportlab is not installed; returning CSV bytes instead of PDF."
        )
        return build_summary_report(selected_user, df).to_csv(index=False).encode("utf-8")

    try:
        buffer   = io.BytesIO()
        document = SimpleDocTemplate(
            buffer, pagesize=A4,
            rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36,
        )
        styles  = getSampleStyleSheet()
        story: list[Any] = [
            Paragraph("WhatsApp Chat Analyzer Report", styles["Title"]),
            Spacer(1, 12),
        ]

        summary    = build_summary_report(selected_user, df)
        table_data = [["Metric", "Value"]] + summary.astype(str).values.tolist()
        tbl        = Table(table_data, colWidths=[240, 220])
        tbl.setStyle(
            TableStyle([
                ("BACKGROUND",   (0, 0), (-1,  0), colors.HexColor("#1f2937")),
                ("TEXTCOLOR",    (0, 0), (-1,  0), colors.white),
                ("GRID",         (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("FONTNAME",     (0, 0), (-1,  0), "Helvetica-Bold"),
                ("FONTSIZE",     (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING",(0, 0), (-1,  0), 8),
                # Alternate row shading — done row-by-row (reportlab compatible)
                *[
                    ("BACKGROUND", (0, i), (-1, i), colors.HexColor("#eef2ff"))
                    for i in range(2, len(table_data), 2)
                ],
            ])
        )
        story.extend([tbl, Spacer(1, 16)])

        comparison = compare_users(df) if selected_user == "Overall" else compare_users(df, [selected_user])
        if not comparison.empty:
            story.append(Paragraph("User Comparison", styles["Heading2"]))
            comp_data = [comparison.columns.tolist()] + comparison.astype(str).values.tolist()
            comp_tbl  = Table(comp_data)
            comp_tbl.setStyle(
                TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
                    ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
                    ("GRID",       (0, 0), (-1,-1), 0.5, colors.HexColor("#cbd5e1")),
                    ("FONTSIZE",   (0, 0), (-1,-1), 8),
                ])
            )
            story.extend([comp_tbl, Spacer(1, 16)])

        document.build(story)
        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes

    except Exception:  # noqa: BLE001
        logger.exception("PDF generation failed; falling back to CSV.")
        return build_summary_report(selected_user, df).to_csv(index=False).encode("utf-8")