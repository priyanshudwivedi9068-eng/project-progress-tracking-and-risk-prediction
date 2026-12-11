"""Shared helper functions for formatting, date math, and safe calculations."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Optional


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two numbers, returning `default` when denominator is zero or invalid."""
    if denominator is None or denominator == 0:
        return default
    return float(numerator) / float(denominator)


def clamp(value: float, low: float, high: float) -> float:
    """Clamp numeric value into [low, high]."""
    return max(low, min(high, float(value)))


def parse_date_safe(value: Any) -> Optional[date]:
    """Parse common date string formats or date/datetime objects into a `date`."""
    if value is None:
        return None
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()

    text = str(value).strip()
    if not text:
        return None

    formats = (
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%m/%d/%Y",
        "%d/%m/%Y",
        "%Y/%m/%d",
        "%B %d, %Y",
        "%b %d, %Y",
        "%d %B %Y",
        "%d %b %Y",
    )
    for fmt in formats:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def compute_duration_days(start: Any, end: Any) -> Optional[int]:
    """Return inclusive positive day difference between two dates if valid."""
    start_d = parse_date_safe(start)
    end_d = parse_date_safe(end)
    if not start_d or not end_d:
        return None
    diff = (end_d - start_d).days
    return max(diff, 1)


def format_currency(amount: Optional[float], currency: str = "$") -> str:
    """Format monetary amounts cleanly."""
    if amount is None:
        return "N/A"
    return f"{currency}{amount:,.2f}"


def format_percent(value: Optional[float], decimals: int = 1) -> str:
    """Format percentage values cleanly."""
    if value is None:
        return "N/A"
    return f"{float(value):.{decimals}f}%"
