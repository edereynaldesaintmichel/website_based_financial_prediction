"""Context-based SEC tagging policy, frozen after the independent review."""

import re

# A slash can be a literal date separator or a rendered line break. Use
# flattened text for phrases, keeping the original for structural checks.
MONTH = (
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?"
    r"|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
)
MONTH_DAY = MONTH + r"\s+\d{1,2}\s*,?"
SPLIT_YEAR = re.compile(MONTH_DAY + r"(?: (?:19|20)\d \d\s*,?\s*and)?$")
YEAR = r"(?:19|20)\d\d"
DATE_PREFIX = re.compile(rf"(?:{MONTH}|{MONTH_DAY})$")
YEAR_PREFIX = re.compile(
    r"\b(?:in|since|during|through|fiscal|calendar|fy|as of|due|ended|ending|until|"
    r"before|after|effective|quarter of|half of|end of|beginning of|act of|"
    r"compared to|versus|vs\.?|(?:calendar|fiscal) year|early|late|mid-?)$"
)
YEAR_SUFFIX = re.compile(
    r"^(?:notes?\b|and thereafter\b|fiscal year\b|proxy statement\b|"
    r"(?:stock|equity|incentive)(?: option| incentive)? plan\b)"
)
YEAR_LIST = re.compile(rf"\b{YEAR},? (?:and|or|to|through)$")
# In '3/ 2024|' the slash belongs to a date, not the start of a header.
HEADER = rf"(?:^|(?<!\d)[/#]|\b(?:years?|notes?)\||\(in (?:millions|thousands)\)\||{MONTH_DAY}\|)"
DATE_START = re.compile(r"^/\s*(\d{1,2})\s*/\s*(?:\d{2}|(?:19|20)\d\d)\b")
DATE_MIDDLE = re.compile(r"(?<![\d.])(\d{1,2})\s*/$")
DATE_END = re.compile(r"(?<![\d.])(\d{1,2})\s*/\s*(\d{1,2})\s*/$")
DASH = r"[-‐‑–]"
REF_PREFIX = re.compile(
    r"\b(?:items?|forms?|exhibits?|sections?|rules?|notes?|pages?|asc|topic|"
    r"regulations?(?: eu)?|directive|file|standards?(?: update)?|asu|sfas|"
    r"ifrs|ias|schedule|article|part|paragraphs?|pcaob id)"
    r"(?:\s+(?:no\.?|number))?(?:\s+[\d.]+\s+and)?$"
)
REF_CHAIN = re.compile(
    rf"\b(?:(?:file|case|registration|registrant|asu|standards update) (?:no\.?|number)"
    rf"|asc|asu)\s*(?:\d+\s*{DASH}\s*)*$"
)
SERIES_ID = re.compile(
    rf"\b(?:form [a-z]{{1,3}}|(?:note|series|class) [a-z]|trust {YEAR})\s*{DASH}$"
)
RULE_PART = re.compile(rf"\b\d{{1,3}}[a-z]\s*{DASH}$")
FORM = re.compile(rf"^{DASH}(?:k|q|f)\b")
EXHIBIT_CONTEXT = re.compile(
    r"\b(?:exhibits?|incorporated (?:herein )?by reference|file no|(?:8|10)[-‑]k|filed (?:as|with))\b"
)
EXHIBIT_TITLE = re.compile(r"\b(?:agreement|indenture|certificate|consent of)\b")
# Alternating labels and standalone numbers can be flattened value columns.
SLASH_LABEL = r"/\s*[a-z][^/|\d]*?/"
SLASH_AMOUNT = r"\s*[$€£(]?\s*\d+(?:\.\d+)?\)?\s*"
# Repeated item | heading | page rows identify a contents table. Merely
# having a small integer at the start or end of a row is insufficient.
CONTENTS_ROW = re.compile(
    r"(?:^|/)\s*(?:[ivx]+\|\s*)?(?:(?:item|note) \d{1,2}[a-z]?\.?\|?|\d{1,2}\|)"
    r"\s*[a-z][^|/]+\|\s*\d{1,3}\|"
)
FINANCE = re.compile(
    r"^(?:%|percent\b|million\b|billion\b|thousand\b|shares?\b|"
    r"basis points?\b|per share\b|employees?\b)"
)
CURRENCY = re.compile(r"(?:[$£€¥]|\b(?:usd|rmb|eur|gbp|cad))\s*\(?$")
COUNT_UNIT = re.compile(
    r"^(?:units|locations|stores|customers|facilities|vehicles|properties|"
    r"patents|accounts|offices|branches|people|workers|members|barrels|"
    r"tons|square feet|acres|miles|days|months|years|x|times)\b"
)


def _numeric_date(left, n, right):
    # Check the other two components too, to leave fractions and isolated
    # numeric cells alone. Support both month/day and day/month order.
    def valid(a, b):
        return 1 <= min(a, b) <= 12 and max(a, b) <= 31

    if 1 <= n <= 31:
        start = DATE_START.match(right)
        if start and valid(n, int(start[1])):
            return True
        middle = DATE_MIDDLE.search(left)
        if (
            middle
            and valid(int(middle[1]), n)
            and re.match(rf"^/\s*(?:\d{{2}}|{YEAR})\b", right)
        ):
            return True
    if 0 <= n <= 99 or 1900 <= n <= 2099:
        end = DATE_END.search(left)
        if end and valid(int(end[1]), int(end[2])):
            return True
    return False


def _year_sequence(left, n, right):
    """Look for successive periods along a header or down a maturity schedule."""
    # Horizontal years need a header cue. Avoid swallowing amounts such as
    # '...| 1/ 2023| 2028| 1889| ...' or 'Revenue| 2024| 2023|'.
    header = re.search(rf"{HEADER}\s*((?:{YEAR}[ |]+)*{YEAR})\|?$", left)
    if header and abs(n - int(header[1][-4:])) == 1:
        return True
    following = re.match(rf"^\|?\s*({YEAR})\b", right)
    if following and abs(n - int(following[1])) == 1 and re.search(HEADER + "$", left):
        return True
    # A row label, followed by a value column and a neighboring row label.
    if (not left or left.endswith(("/", "#"))) and right.startswith("|"):
        prev = re.search(rf"(?:^|[/#])\s*({YEAR})\|[^/]+\|\s*/$", left)
        nxt = re.match(rf"^\|[^/]+\|\s*/\s*({YEAR})\|", right)
        if any(m and abs(int(m[1]) - n) == 1 for m in (prev, nxt)):
            return True
    return False


def _structural_reference(left, value, right, integer):
    # Numbered exhibits have filing cues as well as a distinctive row start.
    row_start = left.endswith(("/", "#"))
    if (
        row_start
        and not integer
        and 1 < value < 100
        and re.match(r"^[*+†]?\|?\s*[a-z]", right)
    ):
        # A contract title can follow its exhibit number. Preceding mentions
        # alone also occur in tables of rates under a credit agreement.
        if (
            EXHIBIT_CONTEXT.search(left)
            or EXHIBIT_CONTEXT.search(right)
            or EXHIBIT_TITLE.search(right)
        ):
            return True
    if integer and 10000 <= value <= 99999 and re.search(r"\bzip code\b", right):
        return True
    if not integer or not 0 < value < 1000:
        return False
    if left.endswith("/") and right.startswith("/"):
        return not (
            re.match(SLASH_LABEL + SLASH_AMOUNT + "/", right)
            or re.search("/" + SLASH_AMOUNT + SLASH_LABEL + "$", left)
        )
    if re.search(r"\bf\s*-\s*$", left) or (
        left.endswith("/ -") and right.startswith("- /")
    ):
        return True
    if left.endswith("|") and right.startswith("| /"):
        if (
            re.match(r"^\| / (?:item|note) \d", right)
            or CONTENTS_ROW.search(left)
            or CONTENTS_ROW.search(right)
        ):
            return True
    if (
        row_start
        and re.match(r"^\|[a-z][^|/]+\|\s*\d{1,3}\|", right)
        and CONTENTS_ROW.search(left)
    ):
        return True
    if value < 100:
        # Require a label boundary or a separate footnote line. In plain
        # text 'loss( 1) tax expense ...' can be a negative amount.
        if right.startswith(")") and (
            (re.search(r"[a-z)]\($", left) and right.startswith((")|", ")(")))
            or (re.search(r"(?:^|[/#]\s*)\(?$", left) and re.match(r"^\) [a-z]", right))
        ):
            return True
        if row_start and re.match(r"^\. [a-z]", right):
            return True
    return False


def classify(before, value, after):
    left = before.lower().strip()
    right = after.lower().strip()
    n = round(value)
    integer = abs(value - n) <= max(1e-7, abs(value) * 1.2e-6)
    year = integer and 1900 <= n <= 2099
    if CURRENCY.search(left) or FINANCE.match(right):
        # A denominator is not itself the reported percentage.
        return "ordinary" if re.search(r"\d/$", left) else "prefer"
    if COUNT_UNIT.match(right.removeprefix(")").lstrip()):
        return "ordinary"
    # Notes outstanding can be a liability row with adjacent period amounts.
    if re.search(r"(?:^|[/#])\s*notes?$", left) and re.match(r"^[$£€(]?\s*\d", right):
        return "ordinary"

    phrase = re.sub(r"\s+/\s*", " ", left).strip()
    if (
        REF_PREFIX.search(phrase)
        or REF_CHAIN.search(phrase)
        or SERIES_ID.search(phrase)
        or (
            re.search(r"\b(?:note|series|class) [a-z]$", phrase)
            and re.match(DASH + r"[a-z]\b", right)
        )
        or (integer and n in (6, 8, 10, 20, 40) and FORM.match(right))
        or (integer and RULE_PART.search(phrase) and re.match(r"^\([a-z]\)", right))
        or (integer and re.match(rf"^[a-z]{DASH}\s*\d+\([a-z]\)", right))
    ):
        return "reference"
    if year and re.match(rf"^{DASH}(?:[a-z]{{1,3}}\b|\s*\d+[a-z]+\b)", right):
        return "reference"
    if integer and _numeric_date(left, n, right):
        return "date"
    if (
        integer
        and 1 <= n <= 31
        and (re.search(MONTH + "$", phrase) or re.match(MONTH + rf"\s+{YEAR}\b", right))
    ):
        return "date"
    # Some filings split a printed year into two numeric tokens.
    if integer and (
        (
            190 <= n <= 209
            and SPLIT_YEAR.search(phrase)
            and re.match(r"^(?:/\s*)?\d\b", right)
        )
        or (0 <= n <= 9 and re.search(MONTH_DAY + r" (?:19|20)\d$", phrase))
    ):
        return "date"
    if year and (
        DATE_PREFIX.search(phrase)
        or YEAR_PREFIX.search(phrase)
        or YEAR_LIST.search(phrase)
        or YEAR_SUFFIX.match(right)
        or re.match(rf"^(?:and|to|through) {YEAR}\b", right)
        or _year_sequence(left, n, right)
    ):
        return "date"
    if _structural_reference(left, n if integer else value, right, integer):
        return "reference"
    # Never discard an unrecognized number or a bare year-shaped amount by default.
    return "ordinary"
