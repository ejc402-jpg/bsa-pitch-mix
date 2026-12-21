"""Chunked MLB Statcast ingestion with idempotent local Parquet caching."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from bsa_pitch_mix.config import (
    ALL_SEASONS,
    DEFAULT_CHUNK_DAYS,
    MAX_CHUNK_DAYS,
    MIN_CHUNK_DAYS,
    RAW_DATA_DIR,
    SEASON_DATE_RANGES,
    STATCAST_DEDUP_KEYS,
)

logger = logging.getLogger(__name__)

StatcastFetcher = Callable[[str, str], pd.DataFrame | None]


def _parse_iso_date(value: str | date) -> date:
    """Convert an ISO YYYY-MM-DD string or date object into a date."""
    if isinstance(value, date):
        return value
    return date.fromisoformat(value)


def generate_date_chunks(
    start_date: str | date,
    end_date: str | date,
    chunk_days: int = DEFAULT_CHUNK_DAYS,
) -> list[tuple[str, str]]:
    """Split an inclusive date range into contiguous non-overlapping chunks.

    Parameters
    ----------
    start_date:
        Inclusive start date (YYYY-MM-DD string or ``datetime.date``).
    end_date:
        Inclusive end date (YYYY-MM-DD string or ``datetime.date``).
    chunk_days:
        Number of inclusive calendar days per chunk (between 1 and 14).

    Returns
    -------
    list[tuple[str, str]]
        Contiguous ``(chunk_start, chunk_end)`` ISO date string pairs covering
        ``[start_date, end_date]``.
    """
    if not (MIN_CHUNK_DAYS <= chunk_days <= MAX_CHUNK_DAYS):
        raise ValueError(
            f"chunk_days must be between {MIN_CHUNK_DAYS} and {MAX_CHUNK_DAYS}, got {chunk_days}."
        )

    start = _parse_iso_date(start_date)
    end = _parse_iso_date(end_date)
    if start > end:
        raise ValueError(
            f"start_date ({start.isoformat()}) must be <= end_date ({end.isoformat()})."
        )

    chunks: list[tuple[str, str]] = []
    cursor = start
    step = timedelta(days=chunk_days - 1)
    while cursor <= end:
        chunk_end = min(cursor + step, end)
        chunks.append((cursor.isoformat(), chunk_end.isoformat()))
        cursor = chunk_end + timedelta(days=1)
    return chunks


def _default_statcast_fetcher(start_dt: str, end_dt: str) -> pd.DataFrame:
    """Lazy wrapper around ``pybaseball.statcast`` for a single date chunk."""
    from pybaseball import statcast

    result = statcast(start_dt=start_dt, end_dt=end_dt)
    if result is None:
        return pd.DataFrame()
    return result


def _fetch_chunk_with_retries(
    fetcher: StatcastFetcher,
    start_dt: str,
    end_dt: str,
    *,
    max_retries: int = 3,
    retry_backoff_seconds: float = 2.0,
) -> pd.DataFrame:
    """Fetch a single date chunk with simple linear backoff on transient failures."""
    if max_retries < 1:
        raise ValueError(f"max_retries must be >= 1, got {max_retries}.")

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            chunk_df = fetcher(start_dt, end_dt)
            if chunk_df is None or chunk_df.empty:
                return pd.DataFrame()
            return chunk_df
        except Exception as exc:  # pragma: no cover - transient network guard
            last_error = exc
            logger.warning(
                "Statcast chunk %s..%s failed on attempt %d/%d: %s",
                start_dt,
                end_dt,
                attempt,
                max_retries,
                exc,
            )
            if attempt < max_retries and retry_backoff_seconds > 0:
                time.sleep(retry_backoff_seconds * attempt)

    assert last_error is not None
    raise RuntimeError(
        f"Failed to fetch Statcast chunk {start_dt}..{end_dt} after {max_retries} attempts."
    ) from last_error


def _concat_and_deduplicate_chunks(chunks: list[pd.DataFrame], season: int) -> pd.DataFrame:
    """Concatenate non-empty Statcast chunks and deduplicate pitch identifiers."""
    non_empty = [chunk for chunk in chunks if not chunk.empty]
    if not non_empty:
        return pd.DataFrame()

    combined = pd.concat(non_empty, ignore_index=True)

    # Deduplicate pitches when Statcast primary keys are present
    if all(col in combined.columns for col in STATCAST_DEDUP_KEYS):
        combined = combined.drop_duplicates(subset=list(STATCAST_DEDUP_KEYS), keep="first")

    if "game_year" not in combined.columns:
        combined["game_year"] = season
    else:
        combined["game_year"] = combined["game_year"].fillna(season)

    # Normalize mixed-type object columns to nullable strings so PyArrow writes cleanly
    for col in combined.columns:
        if combined[col].dtype == object:
            non_null = combined[col].dropna()
            if not non_null.empty and any(isinstance(v, str) for v in non_null):
                combined[col] = combined[col].astype("string")

    return combined.reset_index(drop=True)


def fetch_statcast_season(
    season: int,
    *,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    raw_dir: Path = RAW_DATA_DIR,
    chunk_days: int = DEFAULT_CHUNK_DAYS,
    overwrite: bool = False,
    sleep_seconds: float = 0.5,
    max_retries: int = 3,
    fetcher: StatcastFetcher | None = None,
) -> Path:
    """Download a full season of Statcast data in chunks and cache it as Parquet.

    Idempotent by default: if ``data/raw/statcast_{season}.parquet`` already exists
    and ``overwrite=False``, returns the cached path without querying Statcast.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_path = raw_dir / f"statcast_{season}.parquet"
    if output_path.exists() and not overwrite:
        logger.info("Using cached Statcast Parquet for %d: %s", season, output_path)
        return output_path

    if start_date is None or end_date is None:
        if season not in SEASON_DATE_RANGES:
            raise ValueError(
                f"Unknown season {season}. Provide explicit start_date and end_date "
                f"or choose one of {sorted(SEASON_DATE_RANGES)}."
            )
        default_start, default_end = SEASON_DATE_RANGES[season]
        start_date = start_date or default_start
        end_date = end_date or default_end

    date_chunks = generate_date_chunks(start_date, end_date, chunk_days=chunk_days)
    active_fetcher: StatcastFetcher = fetcher or _default_statcast_fetcher

    frames: list[pd.DataFrame] = []
    for idx, (chunk_start, chunk_end) in enumerate(date_chunks):
        logger.info(
            "Fetching Statcast %d chunk %d/%d (%s to %s)",
            season,
            idx + 1,
            len(date_chunks),
            chunk_start,
            chunk_end,
        )
        chunk_df = _fetch_chunk_with_retries(
            active_fetcher,
            chunk_start,
            chunk_end,
            max_retries=max_retries,
        )
        if not chunk_df.empty:
            frames.append(chunk_df)
        if sleep_seconds > 0 and idx + 1 < len(date_chunks):
            time.sleep(sleep_seconds)

    season_df = _concat_and_deduplicate_chunks(frames, season=season)
    if season_df.empty:
        raise RuntimeError(
            f"No Statcast rows returned for season {season} ({start_date} to {end_date})."
        )

    # Atomic write prevents partial/corrupted Parquet caches on interruption
    tmp_path = raw_dir / f".statcast_{season}.parquet.tmp"
    season_df.to_parquet(tmp_path, engine="pyarrow", index=False)
    tmp_path.replace(output_path)

    logger.info("Cached %d rows for %d to %s", len(season_df), season, output_path)
    return output_path


def ingest_seasons(
    seasons: Sequence[int] = ALL_SEASONS,
    *,
    raw_dir: Path = RAW_DATA_DIR,
    chunk_days: int = DEFAULT_CHUNK_DAYS,
    overwrite: bool = False,
    sleep_seconds: float = 0.5,
    max_retries: int = 3,
    fetcher: StatcastFetcher | None = None,
) -> dict[int, Path]:
    """Fetch and cache Statcast Parquet files for multiple seasons."""
    cached_paths: dict[int, Path] = {}
    for season in seasons:
        cached_paths[season] = fetch_statcast_season(
            season,
            raw_dir=raw_dir,
            chunk_days=chunk_days,
            overwrite=overwrite,
            sleep_seconds=sleep_seconds,
            max_retries=max_retries,
            fetcher=fetcher,
        )
    return cached_paths


def load_raw_season(
    season: int,
    *,
    raw_dir: Path = RAW_DATA_DIR,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load a cached raw Statcast Parquet file for a single season.

    When ``columns`` is provided, checks the Parquet schema first via
    ``pyarrow.parquet.ParquetFile(path).schema.names`` and reads only the
    available subset so missing optional columns (e.g. ``arm_angle``) do not crash.
    """
    path = raw_dir / f"statcast_{season}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Cached Statcast file not found for season {season}: {path}. "
            "Run `bsa-pitch-mix ingest` first."
        )
    if columns is None:
        return pd.read_parquet(path, engine="pyarrow")
    available = set(pq.ParquetFile(path).schema.names)
    selected = [col for col in columns if col in available]
    return pd.read_parquet(path, columns=selected, engine="pyarrow")


def load_raw_seasons(
    seasons: Sequence[int] = ALL_SEASONS,
    *,
    raw_dir: Path = RAW_DATA_DIR,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load and concatenate cached raw Statcast Parquet files across seasons."""
    if not seasons:
        raise ValueError("seasons must be a non-empty sequence.")
    frames = [load_raw_season(season, raw_dir=raw_dir, columns=columns) for season in seasons]
    return pd.concat(frames, ignore_index=True)
