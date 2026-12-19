"""Human-readable page references and source badges."""
from schemas.models import SourceLabel


def format_pages(pages: list[int]) -> str:
    """[3, 4, 5, 9] -> 'pp. 3-5, 9'; [4] -> 'p. 4'; [] -> ''."""
    nums = sorted(set(pages))
    if not nums:
        return ""
    ranges, start, prev = [], nums[0], nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
            continue
        ranges.append((start, prev))
        start = prev = n
    ranges.append((start, prev))
    text = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)
    return ("p. " if len(nums) == 1 else "pp. ") + text


def source_badge(source: SourceLabel, pages: list[int]) -> str:
    if source == SourceLabel.FROM_PDF:
        return f"From PDF · {format_pages(pages)}" if pages else "From PDF"
    if source == SourceLabel.GENERAL_KNOWLEDGE:
        return "General knowledge · not from the uploaded PDF"
    return "Uncertain · source unclear or insufficient"
