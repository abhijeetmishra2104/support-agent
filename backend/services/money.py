"""Money is integer cents everywhere; this only formats it for messages."""


def format_usd(cents: int) -> str:
    """Format cents as dollars, e.g. 8000 -> "$80.00". Integer arithmetic keeps every cent."""
    sign = "-" if cents < 0 else ""
    dollars, remainder = divmod(abs(cents), 100)
    return f"{sign}${dollars:,}.{remainder:02d}"
