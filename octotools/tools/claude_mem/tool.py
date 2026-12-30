import ipaddress
import json
import os
import re
import zlib
from typing import Any
from urllib.parse import urlsplit

import requests
from dotenv import load_dotenv
from urllib3.exceptions import HTTPError as Urllib3HTTPError

from octotools.tools.base import BaseTool

load_dotenv()

DEFAULT_WORKER_URL = "http://127.0.0.1:37777"
USER_AGENT = "claude-mem-octotools/0.1.0"
LOCAL_MCP_COMMAND = ("npx", "-y", "claude-mem@17.18.1", "mcp")
HOSTED_MCP_URL = "https://cmem.ai/api/mcp"

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_LIMIT = 50
_MAX_DEPTH = 25
_MAX_RESPONSE_BYTES = 1 * 1024 * 1024
_MAX_JSON_DEPTH = 64
_MAX_JSON_INT_DIGITS = 4300
_MAX_OBS_ID_DIGITS = 20
_DEFAULT_TIMEOUT = 10

_MAX_PRIVATE_PASSES = 64
_MAX_PRIVATE_ATTR_SCAN = 4096
_PRIVATE_OPEN_CANDIDATE_RE = re.compile(r"<private(?=\s|>)", re.IGNORECASE)
_PRIVATE_CLOSE_RE = re.compile(r"</private(?:\s[^<>]*)?>", re.IGNORECASE)
_SECRET_PATTERNS = (
    (
        re.compile(
            r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----[\s\S]*?-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
            re.IGNORECASE,
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (re.compile(r"(?<![A-Za-z0-9])sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{16,}(?![A-Za-z0-9])"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?<![A-Za-z0-9])(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})(?![A-Za-z0-9])"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_-]{20,}(?![A-Za-z0-9])"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![A-Za-z0-9])"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"(?<![A-Za-z0-9])xox[bpas]-[A-Za-z0-9-]{10,}(?![A-Za-z0-9])"), "[REDACTED_SLACK_TOKEN]"),
    (re.compile(r"(?i)(?<![A-Za-z0-9])Bearer\s+[A-Za-z0-9._~+/=-]{6,}(?![A-Za-z0-9._~+/=-])"), "Bearer [REDACTED_TOKEN]"),
)
_USER_PROMPT_HEADING_RE = re.compile(
    r"^\s*(?:(?:#{1,6}\s+|💬\s*|\*\*\s*){0,3})User\s+Prompt\s*#\d+\b",
    re.IGNORECASE,
)
_QUERY_ECHO_OPEN_RE = re.compile(
    r"^(?:\s*#{1,6}\s+)?(?:Timeline\s+for\s+query:\s*|No\s+observations\s+found\s+matching\s+|Found\s+observation\s+matching\s+)(.*)$",
    re.IGNORECASE,
)
_QUERY_ECHO_NO_MATCH_END_RE = re.compile(r'"\.\s*Try\s+a\s+different\s+search\s+query\.?$', re.IGNORECASE)
_QUERY_ECHO_NO_CTX_END_RE = re.compile(r'",\s*but\s+no\s+timeline\s+context\s+available\b', re.IGNORECASE)
_SEMANTIC_INDEX_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+\.)\s*(?:\*\*|\[)?#(\d{1,20})\b")
_SEMANTIC_ENTRY_END_RE = re.compile(r" \((?:[0-9]{4}-[0-9]{2}-[0-9]{2})?\)$")
_TIMELINE_LINE_ID_RE = re.compile(
    r"^\s*(?:(?:[-*•]|\d+\.)\s*(?:\*\*|\[)?#(\d{1,20})\b"
    r"|\bObservation\s+#(\d{1,20})\b"
    r"|#(\d{1,20})\s+\S)"
)
_CRLF_SPLIT_RE = re.compile(r"\r\n|\n|\r")
_TABLE_CELL_ID_RE = re.compile(r"^(?:\*\*|\[)?#(\d{1,20})(?:\*\*|\])?$")
_TABLE_SEP_RE = re.compile(r"^\|\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?$")
_WORKER_TABLE_META_COLS = frozenset(
    {"title", "time", "date", "type", "summary", "read", "work", "t", "tokens", "created", "observation"}
)
_WORKER_OBS_TABLE_HEADERS = frozenset(
    {
        ("id", "time", "t", "title", "tokens"),
        ("id", "time", "t", "title", "read"),
        ("id", "time", "t", "title", "read", "work"),
    }
)


def _is_worker_timeline_table_header(stripped_line: str) -> int | None:
    """Return ID column index when line is a recognizable worker timeline table header."""
    if not stripped_line.startswith("|") or _TABLE_SEP_RE.match(stripped_line):
        return None
    cells = [c.strip() for c in stripped_line.strip("|").split("|")]
    header_idx = next(
        (idx for idx, cell in enumerate(cells) if cell.lower() in {"id", "#"}),
        None,
    )
    if header_idx is not None and any(c.lower() in _WORKER_TABLE_META_COLS for c in cells):
        return header_idx
    return None


def _is_full_worker_obs_table_header(stripped_line: str) -> tuple[int, int] | None:
    """Return (id_col_idx, col_count) only for claude-mem's full observation table header."""
    if not stripped_line.startswith("|") or _TABLE_SEP_RE.match(stripped_line):
        return None
    cells = [c.strip().lower() for c in stripped_line.strip("|").split("|")]
    if tuple(cells) in _WORKER_OBS_TABLE_HEADERS:
        return 0, len(cells)
    return None


_WORKER_OBS_TOKENS_CELL_RE = re.compile(
    r"^(?:~?\d+(?:\.\d+)?[kKmM]?(?:\s*tokens?)?|[-—–])$",
    re.IGNORECASE,
)


def _is_matching_table_separator(stripped_line: str, expected_cols: int) -> bool:
    if not _TABLE_SEP_RE.match(stripped_line):
        return False
    cells = [c.strip() for c in stripped_line.strip("|").split("|")]
    return len(cells) == expected_cols


def _parse_complete_worker_obs_row(
    stripped_line: str,
    id_col: int,
    expected_cols: int,
) -> int | None:
    """Return bounded obs ID only for a complete worker observation row including the final Tokens cell."""
    if not (stripped_line.startswith("|") and stripped_line.endswith("|")):
        return None
    if _TABLE_SEP_RE.match(stripped_line):
        return None
    cells = [c.strip() for c in stripped_line[1:-1].split("|")]
    if len(cells) < expected_cols or id_col >= len(cells):
        return None
    if not _WORKER_OBS_TOKENS_CELL_RE.match(cells[-1]):
        return None
    cell_match = _TABLE_CELL_ID_RE.match(cells[id_col])
    if cell_match is None:
        return None
    return _bounded_obs_id(cell_match.group(1))


def _bounded_obs_id(raw: str | int | None) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if 1 <= raw < 10**_MAX_OBS_ID_DIGITS else None
    if isinstance(raw, str):
        s = raw.strip()
        if not s or not s.isascii() or not s.isdigit() or len(s) > _MAX_OBS_ID_DIGITS:
            return None
        val = int(s)
        return val if val > 0 else None
    return None


def _no_netrc_auth(request: requests.PreparedRequest) -> requests.PreparedRequest:
    """Explicit no-op auth so Requests never attaches .netrc credentials."""
    return request


def _is_loopback_host(host: str) -> bool:
    lowered = host.strip().lower()
    if lowered == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(lowered)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped.is_loopback
    return ip.is_loopback


def _validate_worker_url(raw_url: str | None) -> str:
    url = (raw_url or DEFAULT_WORKER_URL).strip().rstrip("/")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise ValueError("CLAUDE_MEM_URL must not contain control characters.")
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("CLAUDE_MEM_URL must use http or https.")
    if "%" in (parsed.netloc or ""):
        raise ValueError("CLAUDE_MEM_URL host must not contain percent-encoding.")
    host = (parsed.hostname or "").lower()
    if not _is_loopback_host(host):
        raise ValueError("CLAUDE_MEM_URL host must be loopback (127.0.0.1, localhost, or ::1).")
    if parsed.username or parsed.password:
        raise ValueError("CLAUDE_MEM_URL must not contain userinfo.")
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError("CLAUDE_MEM_URL must not include a path, query, or fragment.")
    _ = parsed.port
    return url


def _validate_token(raw_token: str | None) -> str | None:
    if raw_token is None or not raw_token:
        return None
    if (
        not isinstance(raw_token, str)
        or (raw_token.startswith("<") and raw_token.endswith(">"))
        or any(not 33 <= ord(char) <= 126 for char in raw_token)
    ):
        raise ValueError("CLAUDE_MEM_TOKEN must contain printable ASCII without whitespace.")
    return raw_token


def _find_private_opener_end(text: str, start: int) -> tuple[int, bool]:
    n = len(text)
    pos = start + 8
    if pos >= n:
        return -1, False
    if text[pos] == ">":
        return pos + 1, False
    if not text[pos].isspace():
        return -1, False
    limit = min(n, pos + _MAX_PRIVATE_ATTR_SCAN)
    quote: str | None = None
    saw_gt_in_quote = False
    j = pos + 1
    while j < limit:
        ch = text[j]
        if quote is None:
            if ch == ">":
                return j + 1, False
            if ch == "<":
                return -1, False
            if ch in ('"', "'"):
                quote = ch
        else:
            if ch == ">":
                saw_gt_in_quote = True
            elif ch == quote:
                quote = None
        j += 1
    return -1, (j >= pos + _MAX_PRIVATE_ATTR_SCAN or (quote is not None and saw_gt_in_quote))


def _strip_private_tags(text: str) -> tuple[str, int]:
    redactions = 0
    cleaned = text
    for _ in range(_MAX_PRIVATE_PASSES):
        ranges: list[tuple[int, int]] = []
        stack: list[int] = []
        pos = 0
        n = len(cleaned)
        while pos < n:
            idx = cleaned.find("<", pos)
            if idx == -1:
                break
            low_slice = cleaned[idx : idx + 10].lower()
            if low_slice.startswith("</private"):
                close_m = _PRIVATE_CLOSE_RE.match(cleaned, idx)
                if close_m is not None:
                    if stack:
                        open_start = stack.pop()
                        if not stack:
                            ranges.append((open_start, close_m.end()))
                    pos = close_m.end()
                    continue
            if low_slice.startswith("<private") and _PRIVATE_OPEN_CANDIDATE_RE.match(cleaned, idx):
                end_pos, hit_cap = _find_private_opener_end(cleaned, idx)
                if hit_cap:
                    outer = stack[0] if stack else idx
                    stack.clear()
                    ranges.append((outer, n))
                    break
                if end_pos != -1:
                    stack.append(idx)
                    pos = end_pos
                    continue
            pos = idx + 1

        if stack:
            ranges.append((stack[0], n))

        if ranges:
            parts: list[str] = []
            prev = 0
            for start_i, end_i in ranges:
                if start_i > prev:
                    parts.append(cleaned[prev:start_i])
                prev = max(prev, end_i)
                redactions += 1
            if prev < n:
                parts.append(cleaned[prev:])
            cleaned = "".join(parts)
            continue

        updated, count = _PRIVATE_CLOSE_RE.subn("", cleaned, count=1)
        if count == 0:
            break
        cleaned = updated
        redactions += count
    else:
        raise ValueError("private-tag normalization exceeded pass limit")
    return cleaned, redactions


def redact_sensitive(text: str) -> tuple[str, int]:
    """Strip nested <private> blocks iteratively and redact secret tokens."""
    cleaned, redactions = _strip_private_tags(text)
    for pattern, replacement in _SECRET_PATTERNS:
        cleaned, sec_count = pattern.subn(replacement, cleaned)
        redactions += sec_count
    return cleaned, redactions


def redact_metadata(value: Any) -> tuple[Any, int]:
    """Recursively redact strings across metadata dictionaries and lists."""
    if isinstance(value, str):
        return redact_sensitive(value)
    if isinstance(value, list):
        items = []
        total = 0
        for item in value:
            cleaned_item, count = redact_metadata(item)
            items.append(cleaned_item)
            total += count
        return items, total
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        total = 0
        for key, item in value.items():
            if isinstance(key, str):
                cleaned_key, k_count = redact_sensitive(key)
            else:
                cleaned_key, k_count = key, 0
            cleaned_val, v_count = redact_metadata(item)
            out[cleaned_key] = cleaned_val
            total += k_count + v_count
        return out, total
    return value, 0


def _parse_semantic_index_ids(text: str, *, count: int | None = None) -> list[int]:
    """Extract only the leading observation ID from semantic index entries."""
    lines = _CRLF_SPLIT_RE.split((text or "").lstrip())
    if lines[0].rstrip() == "## Relevant Past Work (semantic match)" and any(
        _SEMANTIC_ENTRY_END_RE.search(line) for line in lines
    ):
        # The worker appends a date (or empty parentheses) after the entire
        # title and subtitle. Either field can contain bullets or table rows.
        entries = []
        for i, line in enumerate(lines):
            if line.startswith("- #") and (
                not entries or _SEMANTIC_ENTRY_END_RE.search(lines[i - 1])
            ):
                entries.append(line)
        # A title may itself end a line with a date followed by a bullet.
        # If there are too many boundaries, only the first ID is certain.
        if count is not None and len(entries) > count:
            entries = entries[:1] if count > 0 else []
        lines = entries

    seen: set[int] = set()
    ids: list[int] = []
    for line in lines:
        if _USER_PROMPT_HEADING_RE.match(line):
            continue
        stripped = line.strip()
        if stripped.startswith("|") and not _TABLE_SEP_RE.match(stripped):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if cells:
                cell_match = _TABLE_CELL_ID_RE.match(cells[0])
                if cell_match is not None:
                    obs_id = _bounded_obs_id(cell_match.group(1))
                    if obs_id is not None and obs_id not in seen:
                        seen.add(obs_id)
                        ids.append(obs_id)
            continue
        line_match = _SEMANTIC_INDEX_LINE_RE.match(line)
        if line_match is not None:
            obs_id = _bounded_obs_id(line_match.group(1))
            if obs_id is not None and obs_id not in seen:
                seen.add(obs_id)
                ids.append(obs_id)
    return ids


_KEYWORD_FALLBACK_NOTICE_RE = re.compile(
    r"^(?:[ \t]*This search used keyword matching\.[^\n]*\n+)",
    re.IGNORECASE,
)


def _mask_timeline_query_echo(text: str, query: str | None) -> str:
    """Replace an exact echoed timeline query string in the response preamble only."""
    if not text or not isinstance(query, str) or not query:
        return text
    stripped_lead = text.lstrip()
    lead_ws = text[: len(text) - len(stripped_lead)]
    notice = ""
    notice_match = _KEYWORD_FALLBACK_NOTICE_RE.match(stripped_lead)
    if notice_match is not None:
        notice = notice_match.group(0)
        stripped_lead = stripped_lead[len(notice) :]
    for heading_prefix in ("", "# ", "## ", "### "):
        for prefix in (
            "Timeline for query: ",
            "No observations found matching ",
            "Found observation matching ",
        ):
            needle = f'{heading_prefix}{prefix}"{query}"'
            if stripped_lead.startswith(needle):
                return f'{lead_ws}{notice}{heading_prefix}{prefix}""{stripped_lead[len(needle):]}'
    return text


def _is_prompt_section_break_heading(stripped: str) -> bool:
    """Return True for worker section headings that can sit after a blank line before a file heading."""
    if stripped.startswith("### "):
        return True
    if stripped.startswith("**🎯 #S"):
        return True
    return False


def _is_worker_file_heading(stripped: str) -> bool:
    """Return True for the worker's `**<file>**` heading that precedes every post-prompt observation table."""
    if not (stripped.startswith("**") and stripped.endswith("**") and len(stripped) > 4):
        return False
    if stripped.startswith("**Anchor:") or stripped.startswith("**Window:") or stripped.startswith("**🎯 #S"):
        return False
    return True


def _parse_timeline_ids(text: str, *, query: str | None = None) -> list[int]:
    """Extract observation IDs strictly from timeline observation row ID columns."""
    seen: set[int] = set()
    ids: list[int] = []
    in_preamble = True
    in_anchor_header = False
    in_user_prompt = False
    saw_prompt_break = False
    saw_file_heading = False
    in_query_echo = False
    query_echo_quotes = 0
    pending_obs_header: tuple[int, int] | None = None
    pending_obs_row: tuple[int, int] | None = None
    table_id_col: int | None = None

    parse_text = _mask_timeline_query_echo(text or "", query)
    for line in _CRLF_SPLIT_RE.split(parse_text):
        stripped = line.strip()
        if in_query_echo:
            if pending_obs_header is not None:
                id_col, expected_cols = pending_obs_header
                if _is_matching_table_separator(stripped, expected_cols):
                    in_query_echo = False
                    in_preamble = False
                    table_id_col = id_col
                    pending_obs_header = None
                    continue
                pending_obs_header = None
            full_header = _is_full_worker_obs_table_header(stripped)
            if full_header is not None:
                pending_obs_header = full_header
                continue
            query_echo_quotes += stripped.count('"')
            if _QUERY_ECHO_NO_MATCH_END_RE.search(stripped) or _QUERY_ECHO_NO_CTX_END_RE.search(stripped):
                in_query_echo = False
                continue
            if stripped.endswith('"') and query_echo_quotes % 2 == 0:
                in_query_echo = False
                continue
            if stripped.startswith("**Anchor:**"):
                in_query_echo = False
                in_anchor_header = True
                continue
            if stripped.startswith("**Window:**"):
                in_query_echo = False
                in_preamble = False
                continue
            continue

        if in_anchor_header:
            if stripped.startswith("**Window:**"):
                in_anchor_header = False
                in_preamble = False
            continue

        if _USER_PROMPT_HEADING_RE.match(line):
            in_preamble = False
            in_user_prompt = True
            saw_prompt_break = False
            saw_file_heading = False
            pending_obs_header = None
            pending_obs_row = None
            table_id_col = None
            continue
        if in_user_prompt:
            if not stripped:
                saw_prompt_break = True
                saw_file_heading = False
                pending_obs_header = None
                pending_obs_row = None
                continue
            if pending_obs_row is not None:
                id_col, expected_cols = pending_obs_row
                first_obs_id = _parse_complete_worker_obs_row(stripped, id_col, expected_cols)
                if first_obs_id is not None:
                    in_user_prompt = False
                    saw_prompt_break = False
                    saw_file_heading = False
                    pending_obs_row = None
                    table_id_col = id_col
                    if first_obs_id not in seen:
                        seen.add(first_obs_id)
                        ids.append(first_obs_id)
                    continue
                pending_obs_row = None
                saw_prompt_break = False
                saw_file_heading = False
                continue
            if pending_obs_header is not None:
                id_col, expected_cols = pending_obs_header
                if _is_matching_table_separator(stripped, expected_cols):
                    pending_obs_header = None
                    pending_obs_row = (id_col, expected_cols)
                    continue
                pending_obs_header = None
                saw_prompt_break = False
                saw_file_heading = False
                continue
            if saw_file_heading:
                full_header = _is_full_worker_obs_table_header(stripped)
                if full_header is not None:
                    pending_obs_header = full_header
                    continue
                saw_file_heading = False
                saw_prompt_break = False
                continue
            if saw_prompt_break:
                if _is_worker_file_heading(stripped):
                    saw_file_heading = True
                    continue
                if _is_prompt_section_break_heading(stripped):
                    continue
                saw_prompt_break = False
            continue

        if in_preamble:
            if stripped.startswith("**Anchor:**"):
                in_anchor_header = True
                continue
            if stripped.startswith("**Window:**"):
                in_preamble = False
                continue
            echo_match = _QUERY_ECHO_OPEN_RE.match(line)
            if echo_match is not None:
                rest = echo_match.group(1)
                rest_lstrip = rest.lstrip()
                rest_rstrip = rest.rstrip()
                if rest_lstrip.startswith('"'):
                    quote_count = rest_rstrip.count('"')
                    if (
                        _QUERY_ECHO_NO_MATCH_END_RE.search(rest_rstrip)
                        or _QUERY_ECHO_NO_CTX_END_RE.search(rest_rstrip)
                        or (rest_rstrip.endswith('"') and quote_count >= 2 and quote_count % 2 == 0)
                    ):
                        continue
                    in_query_echo = True
                    query_echo_quotes = quote_count
                    pending_obs_header = None
                    table_id_col = None
                    continue
                continue

        if not stripped:
            table_id_col = None
            continue

        header_idx = _is_worker_timeline_table_header(stripped)
        if stripped.startswith("|"):
            in_preamble = False
            if _TABLE_SEP_RE.match(stripped):
                continue
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if header_idx is not None:
                table_id_col = header_idx
                continue

            if table_id_col is not None and table_id_col < len(cells):
                cell_match = _TABLE_CELL_ID_RE.match(cells[table_id_col])
                if cell_match is not None:
                    obs_id = _bounded_obs_id(cell_match.group(1))
                    if obs_id is not None and obs_id not in seen:
                        seen.add(obs_id)
                        ids.append(obs_id)
                continue

            # Headerless timeline table row: inspect only the ID column position (col 0 or col 1 after timestamp)
            for idx in range(min(2, len(cells))):
                cell_match = _TABLE_CELL_ID_RE.match(cells[idx])
                if cell_match is not None:
                    obs_id = _bounded_obs_id(cell_match.group(1))
                    if obs_id is not None and obs_id not in seen:
                        seen.add(obs_id)
                        ids.append(obs_id)
                    break
            continue

        table_id_col = None
        if _is_prompt_section_break_heading(stripped) or _is_worker_file_heading(stripped):
            in_preamble = False
            continue
        line_match = _TIMELINE_LINE_ID_RE.match(line)
        if line_match is not None:
            in_preamble = False
            raw_id = line_match.group(1) or line_match.group(2) or line_match.group(3)
            obs_id = _bounded_obs_id(raw_id)
            if obs_id is not None and obs_id not in seen:
                seen.add(obs_id)
                ids.append(obs_id)
    return ids


def _bounded_parse_int(raw: str) -> int:
    digits = raw.removeprefix("-")
    if len(digits) > _MAX_JSON_INT_DIGITS:
        raise ValueError("JSON integer exceeded maximum digit limit")
    return int(raw)


def _reject_non_finite_constant(val: str) -> Any:
    raise ValueError(f"Invalid non-finite JSON constant: {val}")


def _check_json_depth(value: Any, max_depth: int = _MAX_JSON_DEPTH) -> None:
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if depth > max_depth:
            raise ValueError("JSON nesting depth exceeded maximum limit")
        if isinstance(current, dict):
            for v in current.values():
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
        elif isinstance(current, list):
            for v in current:
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))


def _parse_content_length_headers(response: requests.Response) -> tuple[int | None, str | None]:
    raw_headers = getattr(getattr(response, "raw", None), "headers", None)
    raw_values: list[str] = []
    if raw_headers is not None and hasattr(raw_headers, "get_all"):
        raw_values = [str(v) for v in raw_headers.get_all("Content-Length") or []]
    elif "Content-Length" in response.headers:
        raw_values = [str(response.headers["Content-Length"])]

    if not raw_values:
        return None, None
    if len(raw_values) > 1:
        return None, "Claude-Mem response contained conflicting Content-Length headers."
    token = raw_values[0].strip()
    if not token or not token.isascii() or not token.isdigit():
        return None, "Claude-Mem response contained invalid Content-Length header."
    normalized = token.lstrip("0") or "0"
    if len(normalized) > _MAX_OBS_ID_DIGITS:
        return None, "Claude-Mem response exceeded 1 MiB."
    expected = int(normalized)
    if expected > _MAX_RESPONSE_BYTES:
        return None, "Claude-Mem response exceeded 1 MiB."
    return expected, None


def _parse_content_encoding(response: requests.Response) -> tuple[str | None, str | None]:
    raw_enc = response.headers.get("Content-Encoding")
    if not raw_enc:
        return None, None
    encodings = [
        part.strip().lower()
        for part in str(raw_enc).split(",")
        if part.strip() and part.strip().lower() != "identity"
    ]
    if not encodings:
        return None, None
    if len(encodings) > 1:
        return None, "Claude-Mem worker returned unsupported Content-Encoding."
    enc = encodings[0]
    if enc in {"gzip", "x-gzip"}:
        return "gzip", None
    if enc == "deflate":
        return "deflate", None
    return None, "Claude-Mem worker returned unsupported Content-Encoding."


def _read_bounded_response_body(
    response: requests.Response,
    *,
    expected_length: int | None,
    encoding: str | None,
) -> tuple[bytes | None, dict[str, Any] | None]:
    """Read wire bytes, verify Content-Length on encoded bytes, and cap decoded bytes at 1 MiB."""
    raw_stream = getattr(response, "raw", None)
    if raw_stream is not None and hasattr(raw_stream, "stream"):
        chunks = raw_stream.stream(16384, decode_content=False)
    else:
        chunks = response.iter_content(chunk_size=16384)

    wire_bytes = 0
    decoded = bytearray()
    decompressor: Any | None = None
    if encoding == "gzip":
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)

    try:
        for chunk in chunks:
            if not chunk:
                continue
            wire_bytes += len(chunk)
            if wire_bytes > _MAX_RESPONSE_BYTES:
                return None, {"error": "Claude-Mem response exceeded 1 MiB."}

            if encoding is None:
                decoded.extend(chunk)
                if len(decoded) > _MAX_RESPONSE_BYTES:
                    return None, {"error": "Claude-Mem response exceeded 1 MiB."}
                continue

            pending = chunk
            while pending:
                remaining = _MAX_RESPONSE_BYTES + 1 - len(decoded)
                if encoding == "deflate" and decompressor is None:
                    try:
                        decompressor = zlib.decompressobj()
                        out = decompressor.decompress(pending, remaining)
                    except zlib.error:
                        decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
                        out = decompressor.decompress(pending, remaining)
                else:
                    assert decompressor is not None
                    if decompressor.eof:
                        if encoding == "gzip":
                            decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                        else:
                            return None, {"error": "Claude-Mem worker returned invalid compressed response."}
                    out = decompressor.decompress(pending, remaining)

                decoded.extend(out)
                if len(decoded) > _MAX_RESPONSE_BYTES or decompressor.unconsumed_tail:
                    return None, {"error": "Claude-Mem response exceeded 1 MiB."}

                if decompressor.eof:
                    rem_flush = _MAX_RESPONSE_BYTES + 1 - len(decoded)
                    tail = decompressor.flush(rem_flush)
                    decoded.extend(tail)
                    if len(decoded) > _MAX_RESPONSE_BYTES:
                        return None, {"error": "Claude-Mem response exceeded 1 MiB."}
                    pending = decompressor.unused_data
                    if encoding == "deflate" and pending:
                        return None, {"error": "Claude-Mem worker returned invalid compressed response."}
                else:
                    pending = b""
    except zlib.error:
        if expected_length is not None and wire_bytes != expected_length:
            return None, {"offline": True, "error": "Claude-Mem worker returned truncated response."}
        return None, {"error": "Claude-Mem worker returned invalid compressed response."}

    if expected_length is not None and wire_bytes != expected_length:
        return None, {"offline": True, "error": "Claude-Mem worker returned truncated response."}

    if encoding is not None:
        if decompressor is None:
            return None, {"offline": True, "error": "Claude-Mem worker returned truncated response."}
        try:
            remaining = _MAX_RESPONSE_BYTES + 1 - len(decoded)
            tail = decompressor.flush(remaining)
        except zlib.error:
            return None, {"error": "Claude-Mem worker returned invalid compressed response."}
        decoded.extend(tail)
        if len(decoded) > _MAX_RESPONSE_BYTES:
            return None, {"error": "Claude-Mem response exceeded 1 MiB."}
        if not decompressor.eof or decompressor.unused_data:
            return None, {"offline": True, "error": "Claude-Mem worker returned truncated response."}

    return bytes(decoded), None


def _is_payload_refusal(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    return data.get("isError") is True or data.get("ok") is False or data.get("success") is False


def _filter_by_project(items: Any, project: str, *, require_id: bool = False) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        return []
    filtered: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        item_project = item.get("project")
        if not isinstance(item_project, str) or item_project.strip() != project:
            continue
        if require_id and _bounded_obs_id(item.get("id")) is None:
            continue
        filtered.append(item)
    return filtered


class Claude_Mem_Tool(BaseTool):
    """Optional persistent memory tool backed by the Claude-Mem local worker."""

    load_with_all = False

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        project: str | None = None,
        allow_save: bool | None = None,
    ):
        super().__init__(
            tool_name="Claude_Mem_Tool",
            tool_description=(
                "Persistent cross-session memory backed by Claude-Mem (http://127.0.0.1:37777). "
                "Supports 3-step progressive disclosure ('search' -> 'timeline' -> 'get_observations'), "
                "convenience 'recall', opt-in 'save' with <private>/secret redaction, and 'health' probe. "
                "Requires zero API key for local SQLite/FTS5 reads."
            ),
            tool_version="0.1.0",
            input_types={
                "action": "str - One of 'search', 'timeline', 'get_observations', 'recall', 'save', or 'health'.",
                "project": "str - Non-empty project namespace for strict isolation (required for all actions except 'health').",
                "query": "str - Search query for 'search'/'recall', or 'timeline' when anchor is omitted (default: None).",
                "anchor": "int - Observation ID anchor for 'timeline' (mutually exclusive with query) (default: None).",
                "ids": "list - Non-empty list of positive integer observation IDs for 'get_observations' (default: None).",
                "obs_type": "str - Optional observation type filter for 'search'/'recall' (default: None).",
                "limit": f"int - Maximum results to return, 1 to {_MAX_LIMIT} (default: 10).",
                "depth_before": f"int - Timeline entries before anchor/query, 0 to {_MAX_DEPTH} (default: 5).",
                "depth_after": f"int - Timeline entries after anchor/query, 0 to {_MAX_DEPTH} (default: 5).",
                "text": "str - Observation text to store for opt-in 'save' (default: None).",
                "title": "str - Optional short title for opt-in 'save' (default: None).",
                "metadata": "dict - Optional JSON metadata dict for opt-in 'save' (default: None).",
                "cwd": "str - Optional working directory context for opt-in 'save' (default: None).",
            },
            output_type="list - List of result dictionaries; errors or offline status include an 'error' field.",
            demo_commands=[
                {
                    "command": 'execution = tool.execute(action="health")',
                    "description": "Check whether the local Claude-Mem worker is reachable.",
                },
                {
                    "command": 'execution = tool.execute(action="search", project="my-app", query="auth token", limit=5)',
                    "description": "Run Step 1 progressive-disclosure search scoped to project 'my-app'.",
                },
                {
                    "command": 'execution = tool.execute(action="timeline", project="my-app", anchor=42, depth_before=3, depth_after=3)',
                    "description": "Fetch Step 2 chronological context around observation #42.",
                },
                {
                    "command": 'execution = tool.execute(action="get_observations", project="my-app", ids=[42, 43])',
                    "description": "Fetch Step 3 full observation records with countAccess=False.",
                },
            ],
        )
        self._explicit_url = base_url
        self._explicit_token = token
        self._explicit_project = project
        self._explicit_allow_save = allow_save
        self._session = requests.Session()
        self._session.trust_env = False
        self._session.auth = _no_netrc_auth
        self.default_project = self._validate_project(
            project if project is not None else os.getenv("CLAUDE_MEM_PROJECT")
        )

    def _resolve_config(self) -> tuple[str, str | None]:
        raw_url = self._explicit_url if self._explicit_url is not None else os.getenv("CLAUDE_MEM_URL")
        raw_token = self._explicit_token if self._explicit_token is not None else os.getenv("CLAUDE_MEM_TOKEN")
        return _validate_worker_url(raw_url), _validate_token(raw_token)

    def _resolve_locked_project(self) -> tuple[str | None, str | None]:
        raw = self._explicit_project if self._explicit_project is not None else os.getenv("CLAUDE_MEM_PROJECT")
        if raw is None or raw == "":
            return None, None
        validated = self._validate_project(raw)
        if validated is None:
            return None, "CLAUDE_MEM_PROJECT must be a nonempty string without CR/LF."
        return validated, None

    def _is_save_allowed(self) -> bool:
        if self._explicit_allow_save is not None:
            return self._explicit_allow_save is True
        return os.getenv("CLAUDE_MEM_ALLOW_SAVE", "").strip().lower() in {"1", "true", "yes", "on"}

    def _headers(self, token: str | None, *, include_auth: bool = True) -> dict[str, str]:
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        }
        if include_auth and token is not None:
            headers["X-Claude-Mem-Token"] = token
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        include_auth: bool = True,
    ) -> tuple[Any | None, dict[str, Any] | None]:
        try:
            base_url, token = self._resolve_config()
        except ValueError as exc:
            return None, {"error": str(exc)}

        url = f"{base_url}{path}"
        headers = self._headers(token, include_auth=include_auth)
        try:
            with self._session.request(
                method,
                url,
                params=params,
                json=json_body,
                headers=headers,
                auth=_no_netrc_auth,
                proxies={},
                timeout=_DEFAULT_TIMEOUT,
                allow_redirects=False,
                stream=True,
            ) as response:
                if not 200 <= response.status_code < 300:
                    return None, {
                        "offline": response.status_code >= 500,
                        "status_code": response.status_code,
                        "error": f"Claude-Mem worker returned HTTP {response.status_code}.",
                    }
                expected_length, cl_err = _parse_content_length_headers(response)
                if cl_err is not None:
                    return None, {"error": cl_err}
                encoding, enc_err = _parse_content_encoding(response)
                if enc_err is not None:
                    return None, {"error": enc_err}
                raw, read_err = _read_bounded_response_body(
                    response,
                    expected_length=expected_length,
                    encoding=encoding,
                )
                if read_err is not None or raw is None:
                    return None, read_err
                parsed = json.loads(
                    raw.decode("utf-8"),
                    parse_constant=_reject_non_finite_constant,
                    parse_int=_bounded_parse_int,
                )
                _check_json_depth(parsed)
                return parsed, None
        except (requests.RequestException, Urllib3HTTPError):
            return None, {"offline": True, "error": "Claude-Mem worker is unreachable."}
        except (ValueError, UnicodeDecodeError, RecursionError):
            return None, {"error": "Claude-Mem worker returned invalid JSON."}

    def __repr__(self) -> str:
        return f"Claude_Mem_Tool(project={self.default_project!r}, has_token={bool(self._explicit_token)})"

    @staticmethod
    def _validate_project(project: str | None) -> str | None:
        if not isinstance(project, str) or any(ord(ch) < 32 or ord(ch) == 127 for ch in project):
            return None
        cleaned = project.strip()
        if not cleaned:
            return None
        return cleaned

    @staticmethod
    def _validate_int_range(value: Any, name: str, min_val: int, max_val: int) -> str | None:
        if type(value) is not int or not min_val <= value <= max_val:
            return f"{name} must be an integer between {min_val} and {max_val}."
        return None

    def _health(self) -> list[dict[str, Any]]:
        data, err = self._request_json("GET", "/api/health", include_auth=False)
        if err is not None:
            return [err]
        if not isinstance(data, dict) or _is_payload_refusal(data) or data.get("healthy") is False:
            return [{"offline": True, "error": "Claude-Mem worker returned an unhealthy or malformed payload."}]
        status = data.get("status")
        healthy = (
            data.get("ok") is True
            or data.get("success") is True
            or data.get("healthy") is True
            or (isinstance(status, str) and status.strip().lower() in {"ok", "healthy", "ready"})
        )
        if not healthy:
            return [{"offline": True, "error": "Claude-Mem worker did not confirm healthy status."}]
        return [{"offline": False, **data}]

    def _search(
        self,
        project: str,
        query: str | None,
        obs_type: str | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            return [{"error": "query must be a nonempty string."}]
        clean_query = query.strip()
        params: dict[str, Any] = {
            "query": clean_query,
            "project": project,
            "limit": limit,
            "format": "json",
        }
        if isinstance(obs_type, str) and obs_type.strip():
            cleaned_type = obs_type.strip()
            if cleaned_type in {"observations", "sessions", "prompts", "all"}:
                params["type"] = cleaned_type
            else:
                params["obs_type"] = cleaned_type

        data, err = self._request_json("GET", "/api/search", params=params)
        if err is not None:
            return [err]
        if not isinstance(data, dict) or _is_payload_refusal(data):
            return [{"error": "Claude-Mem search returned an invalid payload."}]

        observations = _filter_by_project(data.get("observations"), project)
        sessions = _filter_by_project(data.get("sessions"), project)
        prompts = _filter_by_project(data.get("prompts"), project)
        if observations or sessions or prompts:
            obs_page = observations[:limit]
            ses_page = sessions[:limit]
            prm_page = prompts[:limit]
            return [
                {
                    "source": "search",
                    "project": project,
                    "query": clean_query,
                    "observations": obs_page,
                    "sessions": ses_page,
                    "prompts": prm_page,
                    "totalResults": len(obs_page) + len(ses_page) + len(prm_page),
                }
            ]

        if len(clean_query) >= 20:
            sem_data, sem_err = self._request_json(
                "POST",
                "/api/context/semantic",
                json_body={
                    "q": clean_query,
                    "project": project,
                    "limit": limit,
                    "format": "index",
                },
            )
            if sem_err is not None:
                return [sem_err]
            if not isinstance(sem_data, dict) or _is_payload_refusal(sem_data):
                return [{"error": "Claude-Mem semantic search returned an invalid payload."}]
            context_text = sem_data.get("context") or ""
            if isinstance(context_text, str) and context_text.strip():
                count = sem_data.get("count")
                expected = min(count, limit) if type(count) is int else None
                parsed_ids = _parse_semantic_index_ids(
                    context_text, count=expected
                )[:limit]
                return [
                    {
                        "source": "semantic",
                        "project": project,
                        "query": clean_query,
                        "context": context_text,
                        "observation_ids": parsed_ids,
                        "count": sem_data.get("count", len(parsed_ids)),
                    }
                ]

        return [
            {
                "source": "search",
                "project": project,
                "query": clean_query,
                "observations": [],
                "sessions": [],
                "prompts": [],
                "totalResults": 0,
            }
        ]

    def _timeline(
        self,
        project: str,
        anchor: int | None,
        query: str | None,
        depth_before: int,
        depth_after: int,
    ) -> list[dict[str, Any]]:
        has_anchor = anchor is not None
        has_query = isinstance(query, str) and bool(query.strip())
        if query is not None and not isinstance(query, str):
            return [{"error": "query must be a string."}]
        if has_anchor == has_query:
            return [{"error": "timeline requires exactly one of anchor or query (mutually exclusive)."}]
        if has_anchor and _bounded_obs_id(anchor) is None:
            return [{"error": "anchor must be a positive integer."}]

        params: dict[str, Any] = {
            "project": project,
            "depth_before": depth_before,
            "depth_after": depth_after,
        }
        if has_anchor:
            params["anchor"] = anchor
        else:
            params["query"] = query.strip()  # type: ignore[union-attr]

        data, err = self._request_json("GET", "/api/timeline", params=params)
        if err is not None:
            return [err]
        if not isinstance(data, dict):
            return [{"error": "Claude-Mem timeline returned an invalid payload."}]
        if _is_payload_refusal(data):
            err_msg = data.get("error") or data.get("reason")
            if not isinstance(err_msg, str) or not err_msg.strip():
                raw_content = data.get("content")
                if isinstance(raw_content, list):
                    err_msg = "\n".join(
                        block["text"]
                        for block in raw_content
                        if isinstance(block, dict) and isinstance(block.get("text"), str)
                    )
            return [
                {
                    "source": "timeline",
                    "project": project,
                    "text": "",
                    "observation_ids": [],
                    "error": (
                        err_msg.strip()
                        if isinstance(err_msg, str) and err_msg.strip()
                        else "Claude-Mem timeline returned an error."
                    ),
                }
            ]

        content = data.get("content")
        text_parts: list[str] = []
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    text_parts.append(block["text"])
        timeline_text = "\n".join(text_parts)
        return [
            {
                "source": "timeline",
                "project": project,
                "text": timeline_text,
                "observation_ids": _parse_timeline_ids(
                    timeline_text,
                    query=params.get("query") if not has_anchor else None,
                ),
            }
        ]

    def _get_observations(self, project: str, ids: list[int] | None, limit: int) -> list[dict[str, Any]]:
        if not isinstance(ids, list) or not ids:
            return [{"error": "ids must be a nonempty list of positive integers."}]
        for item in ids:
            if _bounded_obs_id(item) is None:
                return [{"error": "ids must be a nonempty list of positive integers."}]

        data, err = self._request_json(
            "POST",
            "/api/observations/batch",
            json_body={
                "ids": ids,
                "project": project,
                "countAccess": False,
                "limit": limit,
            },
        )
        if err is not None:
            return [err]

        if isinstance(data, list):
            raw_observations = data
        elif isinstance(data, dict) and not _is_payload_refusal(data) and isinstance(data.get("observations"), list):
            raw_observations = data["observations"]
        else:
            return [{"error": "Claude-Mem observations batch returned an invalid payload."}]

        observations = _filter_by_project(raw_observations, project, require_id=True)[:limit]
        return [
            {
                "source": "observations",
                "project": project,
                "observations": observations,
                "count": len(observations),
            }
        ]

    def _recall(
        self,
        project: str,
        query: str | None,
        obs_type: str | None,
        limit: int,
        depth_before: int,
        depth_after: int,
    ) -> list[dict[str, Any]]:
        search_res = self._search(project=project, query=query, obs_type=obs_type, limit=limit)
        first = search_res[0]
        if "error" in first:
            return search_res

        candidate_ids: list[int] = []
        if first.get("source") == "semantic":
            candidate_ids = list(first.get("observation_ids") or [])
        else:
            for item in first.get("observations") or []:
                obs_id = _bounded_obs_id(item.get("id"))
                if obs_id is not None:
                    candidate_ids.append(obs_id)

        if not candidate_ids:
            return search_res

        timeline_res = self._timeline(
            project=project,
            anchor=candidate_ids[0],
            query=None,
            depth_before=depth_before,
            depth_after=depth_after,
        )
        obs_res = self._get_observations(project=project, ids=candidate_ids[:limit], limit=limit)
        if "error" in obs_res[0]:
            return obs_res

        result: dict[str, Any] = {
            "source": "recall",
            "project": project,
            "query": first.get("query"),
            "timeline": timeline_res[0].get("text", "") if "error" not in timeline_res[0] else "",
            "observations": obs_res[0].get("observations", []),
            "count": obs_res[0].get("count", 0),
        }
        if "error" in timeline_res[0]:
            result["timeline_error"] = timeline_res[0]["error"]
        return [result]

    def _save(
        self,
        project: str,
        text: str | None,
        title: str | None,
        metadata: dict[str, Any] | None,
        cwd: str | None,
    ) -> list[dict[str, Any]]:
        if not self._is_save_allowed():
            return [
                {
                    "saved": False,
                    "skipped": True,
                    "project": project,
                    "reason": "save is disabled by default (opt-in only).",
                    "error": (
                        "Persistent saves are disabled by default (opt-in only). "
                        "Initialize Claude_Mem_Tool(allow_save=True) or set CLAUDE_MEM_ALLOW_SAVE=1."
                    ),
                }
            ]
        if not isinstance(text, str) or not text.strip():
            return [{"error": "text must be a nonempty string."}]
        if title is not None and not isinstance(title, str):
            return [{"error": "title must be a string."}]
        if metadata is not None and not isinstance(metadata, dict):
            return [{"error": "metadata must be a dict."}]
        if cwd is not None and not isinstance(cwd, str):
            return [{"error": "cwd must be a string."}]

        try:
            clean_text, text_redactions = redact_sensitive(text)
            total_redactions = text_redactions
            clean_title: str | None = None
            if title is not None:
                clean_title, title_redactions = redact_sensitive(title)
                total_redactions += title_redactions
            clean_metadata: dict[str, Any] | None = None
            if metadata is not None:
                clean_metadata, meta_redactions = redact_metadata(metadata)
                total_redactions += meta_redactions
        except ValueError as exc:
            return [{"saved": False, "skipped": True, "project": project, "error": str(exc)}]

        if not clean_text.strip():
            return [
                {
                    "saved": False,
                    "skipped": True,
                    "project": project,
                    "redactions": total_redactions,
                    "reason": "text is empty after <private>/secret redaction.",
                }
            ]

        payload: dict[str, Any] = {
            "text": clean_text,
            "project": project,
        }
        if clean_title is not None and clean_title.strip():
            payload["title"] = clean_title
        if clean_metadata is not None:
            payload["metadata"] = clean_metadata
        if cwd is not None and cwd.strip():
            payload["cwd"] = cwd.strip()

        data, err = self._request_json("POST", "/api/memory/save", json_body=payload)
        if err is not None:
            return [err]
        if isinstance(data, dict) and (
            _is_payload_refusal(data) or data.get("saved") is False
        ):
            reason = str(data.get("reason") or data.get("error") or "Claude-Mem worker refused save.")
            return [
                {
                    "saved": False,
                    "skipped": bool(data.get("skipped", False)),
                    "project": project,
                    "redactions": total_redactions,
                    "reason": reason,
                    "error": reason,
                    "response": data,
                }
            ]
        result = {"saved": True, "project": project, "redactions": total_redactions}
        if isinstance(data, dict):
            result["response"] = data
        return [result]

    def execute(
        self,
        action: str = "search",
        project: str | None = None,
        query: str | None = None,
        anchor: int | None = None,
        ids: list[int] | None = None,
        obs_type: str | None = None,
        limit: int = 10,
        depth_before: int = 5,
        depth_after: int = 5,
        text: str | None = None,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        cwd: str | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a Claude-Mem memory operation with strict project isolation."""
        if not isinstance(action, str) or not action.strip():
            return [{"error": "action must be one of: health, search, timeline, get_observations, recall, save."}]
        normalized_action = action.strip().lower()

        if normalized_action == "health":
            return self._health()

        if normalized_action not in {"search", "timeline", "get_observations", "recall", "save"}:
            return [{"error": "action must be one of: health, search, timeline, get_observations, recall, save."}]

        locked_project, lock_err = self._resolve_locked_project()
        if lock_err is not None:
            return [{"error": lock_err}]
        if locked_project is None:
            return [
                {
                    "error": (
                        "CLAUDE_MEM_PROJECT (or Claude_Mem_Tool(project=...)) must be configured "
                        "for strict project isolation."
                    )
                }
            ]
        if project is not None:
            requested = self._validate_project(project)
            if requested != locked_project:
                return [
                    {
                        "error": (
                            f"project is locked to configured project '{locked_project}'; "
                            "cross-project access is denied."
                        )
                    }
                ]
        resolved_project = locked_project

        if err_msg := self._validate_int_range(limit, "limit", 1, _MAX_LIMIT):
            return [{"error": err_msg}]
        if err_msg := self._validate_int_range(depth_before, "depth_before", 0, _MAX_DEPTH):
            return [{"error": err_msg}]
        if err_msg := self._validate_int_range(depth_after, "depth_after", 0, _MAX_DEPTH):
            return [{"error": err_msg}]

        if normalized_action == "search":
            return self._search(resolved_project, query, obs_type, limit)
        if normalized_action == "timeline":
            return self._timeline(resolved_project, anchor, query, depth_before, depth_after)
        if normalized_action == "get_observations":
            return self._get_observations(resolved_project, ids, limit)
        if normalized_action == "recall":
            return self._recall(resolved_project, query, obs_type, limit, depth_before, depth_after)
        return self._save(resolved_project, text, title, metadata, cwd)

    def get_metadata(self):
        return super().get_metadata()
