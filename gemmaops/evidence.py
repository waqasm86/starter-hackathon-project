"""Safe import of untrusted diagnostic evidence: plain logs, JSON, JSONL, or a compact ZIP. Nothing is executed or written to disk.

Every limit is enforced before content is used; secrets and identifiers are redacted before anything else sees the text."""
from __future__ import annotations

import io
import re
import stat
import zipfile
from dataclasses import dataclass, field

MAX_UPLOAD_BYTES = 10_000_000
MAX_MEMBERS = 300
MAX_FILE_BYTES = 2_000_000
MAX_TOTAL_BYTES = 20_000_000
MAX_RATIO = 200
SUFFIXES = (".log", ".txt", ".json", ".jsonl")

_REDACTIONS = (
    ("secret", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)")),
    ("secret", re.compile(r"\bhf_[A-Za-z0-9]{20,}|\befb1\.[A-Za-z0-9_-]{16,}|\bgh[pousr]_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}")),
    ("secret", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|\bsk-[A-Za-z0-9_-]{20,}|\bGOCSPX-[A-Za-z0-9_-]{10,}")),
    ("secret", re.compile(r"\beyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]*|(?i:bearer)\s+[A-Za-z0-9._~+/=-]{8,}")),
    ("secret", re.compile(r"""(?i)\b((?:api[_-]?key|token|secret|password)["']?\s*[:=]\s*["']?)(?!<)[A-Za-z0-9._~+/-]{12,}""")),
    ("gpu-id", re.compile(r"\bGPU-[0-9a-fA-F]{8}-[0-9a-fA-F-]{20,}")),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
)


class EvidenceError(ValueError):
    """The upload is refused. The message is safe to show."""


@dataclass
class Evidence:
    documents: dict[str, str] = field(default_factory=dict)         # name -> redacted text
    skipped: list[str] = field(default_factory=list)
    redactions: dict[str, int] = field(default_factory=dict)

    @property
    def total_bytes(self) -> int:
        return sum(len(t) for t in self.documents.values())


def redact(text: str, counts: dict[str, int] | None = None) -> str:
    for kind, pattern in _REDACTIONS:
        text, n = pattern.subn(lambda m, k=kind: (m.group(1) if m.lastindex else "") + f"<redacted-{k}>", text)
        if n and counts is not None:
            counts[kind] = counts.get(kind, 0) + n
    return text


def safe_name(name: str) -> str:
    clean = name.replace("\x00", "")
    parts = clean.split("/")
    if not clean or clean.startswith("/") or "\\" in clean or ".." in parts or re.match(r"^[A-Za-z]:", clean) or len(clean) > 300:
        raise EvidenceError("refused: unsafe file name in the upload")
    return re.sub(r"[^\w./ -]", "_", clean)


def _add(ev: Evidence, name: str, data: bytes) -> None:
    if not name.lower().endswith(SUFFIXES):
        ev.skipped.append(f"{name}: not a .log/.txt/.json/.jsonl file")
    elif len(data) > MAX_FILE_BYTES:
        ev.skipped.append(f"{name}: larger than {MAX_FILE_BYTES} bytes")
    elif b"\x00" in data:
        ev.skipped.append(f"{name}: binary content")
    elif ev.total_bytes + len(data) > MAX_TOTAL_BYTES:
        raise EvidenceError("refused: the evidence is larger than the total limit")
    else:
        key, n = name, 1
        while key in ev.documents:
            n += 1
            key = f"{name} ({n})"
        ev.documents[key] = redact(data.decode("utf-8", "replace"), ev.redactions)


def _add_zip(ev: Evidence, name: str, data: bytes) -> None:
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise EvidenceError("refused: not a readable ZIP file") from None
    infos = [i for i in z.infolist() if not i.is_dir()]
    if len(infos) > MAX_MEMBERS:
        raise EvidenceError(f"refused: more than {MAX_MEMBERS} files in the ZIP")
    for info in infos:
        member = safe_name(info.filename)
        mode = info.external_attr >> 16
        if mode and stat.S_ISLNK(mode):
            raise EvidenceError("refused: the ZIP contains a symbolic link")
        if info.flag_bits & 0x1:
            raise EvidenceError("refused: encrypted ZIP entry")
        if info.file_size > 100_000 and info.file_size > MAX_RATIO * max(info.compress_size, 1):
            raise EvidenceError("refused: implausible compression ratio (possible ZIP bomb)")
        if not member.lower().endswith(SUFFIXES) or info.file_size > MAX_FILE_BYTES:
            ev.skipped.append(f"{member}: skipped (type or size)")
            continue
        with z.open(info) as fh:
            body = fh.read(MAX_FILE_BYTES + 1)                       # never trust the declared size
        _add(ev, member, body)


def load(files: list[tuple[str, bytes]]) -> Evidence:
    if sum(len(d) for _, d in files) > MAX_UPLOAD_BYTES:
        raise EvidenceError(f"refused: upload larger than {MAX_UPLOAD_BYTES} bytes")
    ev = Evidence()
    for name, data in files:
        name = safe_name(name.rsplit("/", 1)[-1] or "upload.txt")
        if name.lower().endswith(".zip"):
            _add_zip(ev, name, data)
        else:
            _add(ev, name, data)
    if not ev.documents:
        raise EvidenceError("no readable evidence: provide .log, .txt, .json, .jsonl or a .zip of them")
    return ev
