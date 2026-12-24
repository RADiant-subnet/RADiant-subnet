"""Static checks on a solution zip, shared by the SDK and the validator.

These are gates g1 (size), g2 (archive safety), g3 (contract), g4
(obfuscation, radiant_sdk.obfuscation) and the static half of g5 (.env), plus
the descriptor and lockfile rules. Nothing here
imports or runs miner code: the contract check reads the AST.

    report = run_static_checks(zip_bytes, manifest)   # raises SolutionRejected

``manifest`` is a campaign's normalised pin set (what /v1/campaigns/{id}
returns as ``manifest``).
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import re
import shlex
import stat
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Mapping

from . import reasons as R
from .models import REQUIRED_METHODS, RESERVED_METHODS

MAX_FILES = 200
ALLOWED_COMPRESS_TYPES = frozenset({zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED})
REQUIRED_FILES = ("radiant_solution.json", ".env", "requirements.lock", "model.py")
TOP_LEVEL_OPTIONAL = ("README.md", "LICENSE")
SRC_SUFFIXES = (".py", ".json", ".yaml", ".yml", ".txt", ".md")
ARCHIVE_SUFFIXES = (".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".whl", ".egg", ".jar")
ARCHIVE_MAGIC = (b"PK\x03\x04", b"\x1f\x8b", b"BZh", b"\xfd7zXZ", b"7z\xbc\xaf", b"Rar!")
ENV_KEYS = ("HF_REPO_ID", "HF_REVISION", "HF_TOKEN")
HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
LOCK_REQ_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(\[[A-Za-z0-9,._-]+\])?==([A-Za-z0-9.+!_-]+)$")
LOCK_HASH_RE = re.compile(r"^--hash=sha256:[0-9a-f]{64}$")
FORBIDDEN_LOCK_PACKAGES = frozenset({"radiant-subnet", "radiant-sdk"})

# Network and process modules may not be imported by solution code.
BANNED_MODULES = frozenset({
    "socket", "ssl", "http", "urllib", "urllib3", "requests", "httpx", "aiohttp", "ftplib", "smtplib",
    "poplib", "imaplib", "telnetlib", "xmlrpc", "websocket", "websockets", "grpc", "paramiko", "asyncio",
    "subprocess", "multiprocessing", "pty", "ctypes", "cffi", "huggingface_hub", "boto3", "botocore", "modal",
})


@dataclass(frozen=True)
class StaticReport:
    sha256: str            # of the zip bytes, what the commitment carries
    code_sha256: str       # over every file except .env, so a stripped reveal stays checkable
    files: dict[str, int]  # path -> size
    descriptor: dict[str, Any]
    env: dict[str, str]


# ── hashing ─────────────────────────────────────────────────────────────────


def code_sha256(files: Mapping[str, bytes]) -> str:
    """sha256 over "path NUL sha256(content) LF" for every file but .env, sorted by path."""
    h = hashlib.sha256()
    for path in sorted(p for p in files if p != ".env"):
        h.update(f"{path}\0{hashlib.sha256(files[path]).hexdigest()}\n".encode())
    return "sha256:" + h.hexdigest()


# ── g1 / g2: the archive ────────────────────────────────────────────────────


def read_zip(data: bytes, *, max_zip_mb: int, max_unzipped_mb: int) -> dict[str, bytes]:
    if len(data) > max_zip_mb * 1_000_000:
        raise R.SolutionRejected(R.ZIP_TOO_LARGE, f"{len(data)} bytes, over {max_zip_mb} MB")
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
        infos = zf.infolist()
    except zipfile.BadZipFile as exc:
        raise R.SolutionRejected(R.ZIP_INVALID, str(exc)) from None
    if len(infos) > MAX_FILES:
        raise R.SolutionRejected(R.TOO_MANY_FILES, f"{len(infos)} entries, over {MAX_FILES}")
    limit = max_unzipped_mb * 1_000_000
    if sum(i.file_size for i in infos) > limit:
        raise R.SolutionRejected(R.UNZIPPED_TOO_LARGE, f"declared size over {max_unzipped_mb} MB")
    out: dict[str, bytes] = {}
    total = 0
    for info in infos:
        name = info.filename
        if info.is_dir():
            continue
        p = PurePosixPath(name)
        if (name.startswith("/") or "\\" in name or ".." in p.parts or "." in name.split("/")
                or "//" in name or name != p.as_posix() or not p.parts or ":" in p.parts[0]):
            raise R.SolutionRejected(R.PATH_ESCAPE, name)
        if stat.S_ISLNK(info.external_attr >> 16):
            raise R.SolutionRejected(R.SYMLINK, name)
        if name in out:
            raise R.SolutionRejected(R.ZIP_INVALID, f"duplicate entry {name}")
        if info.flag_bits & 0x1:
            raise R.SolutionRejected(R.ZIP_INVALID, f"encrypted entry {name}")
        if info.compress_type not in ALLOWED_COMPRESS_TYPES:
            raise R.SolutionRejected(
                R.ZIP_INVALID,
                f"unsupported compression method {info.compress_type} for {name} (only stored/deflate allowed)",
            )
        try:
            with zf.open(info) as f:
                content = f.read(limit - total + 1)  # never trust the declared size
        except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError) as exc:
            raise R.SolutionRejected(R.ZIP_INVALID, f"{name}: {exc}") from None
        total += len(content)
        if total > limit:
            raise R.SolutionRejected(R.UNZIPPED_TOO_LARGE, f"over {max_unzipped_mb} MB once decompressed")
        out[name] = content
    return out


def check_layout(files: Mapping[str, bytes]) -> None:
    for name, content in files.items():
        lower = name.lower()
        if lower.endswith(ARCHIVE_SUFFIXES) or content.startswith(ARCHIVE_MAGIC):
            raise R.SolutionRejected(R.NESTED_ARCHIVE, name)
        try:
            content.decode("utf-8")
        except UnicodeDecodeError:
            raise R.SolutionRejected(R.OPAQUE_BINARY, f"{name} is not UTF-8 text (weights belong on Hugging Face)") \
                from None
        if b"\x00" in content:
            raise R.SolutionRejected(R.OPAQUE_BINARY, f"{name} contains NUL bytes")
        top = name.split("/", 1)[0]
        if "/" not in name:
            if name not in REQUIRED_FILES and name not in TOP_LEVEL_OPTIONAL:
                raise R.SolutionRejected(R.UNEXPECTED_FILE, name)
        elif top != "src" or not lower.endswith(SRC_SUFFIXES):
            raise R.SolutionRejected(R.UNEXPECTED_FILE, f"{name} (extra files go under src/ as {', '.join(SRC_SUFFIXES)})")
    for required in REQUIRED_FILES:
        if required not in files:
            raise R.SolutionRejected(R.MISSING_FILE, required)


# ── descriptor, .env, lockfile ──────────────────────────────────────────────

MIN_MEMORY_MIB = 128  # Modal Sandbox minimum memory allocation (MiB)
DESCRIPTOR_KEYS = {"base_class", "sdk_version", "gpu", "cpus", "memory_mib"}


def check_descriptor(text: str, manifest: Mapping[str, Any]) -> dict[str, Any]:
    try:
        d = json.loads(text)
    except json.JSONDecodeError as exc:
        raise R.SolutionRejected(R.DESCRIPTOR_INVALID, f"radiant_solution.json: {exc}") from None
    if not isinstance(d, dict) or set(d) != DESCRIPTOR_KEYS:
        raise R.SolutionRejected(
            R.DESCRIPTOR_INVALID,
            f"radiant_solution.json must have exactly {sorted(DESCRIPTOR_KEYS)}",
        )
    sol, hw = manifest["solution"], manifest["hardware"]
    if d["base_class"] != sol["base_class"]:
        raise R.SolutionRejected(R.BASE_CLASS_MISMATCH, f"{d['base_class']!r}, campaign pins {sol['base_class']!r}")
    if d["sdk_version"] != sol["sdk_version"]:
        raise R.SolutionRejected(R.SDK_VERSION_MISMATCH, f"{d['sdk_version']!r}, campaign pins {sol['sdk_version']!r}")
    gpu = d["gpu"]
    allowed_gpus = hw["allowed_gpus"]
    if gpu is not None and (not isinstance(gpu, str) or not allowed_gpus or gpu not in allowed_gpus):
        allowed_desc = f"{allowed_gpus} or null" if allowed_gpus else "null (CPU-only)"
        raise R.SolutionRejected(R.GPU_NOT_ALLOWED, f"{gpu!r}, campaign allows {allowed_desc}")
    cpus = d["cpus"]
    if isinstance(cpus, bool) or not isinstance(cpus, int) or not 1 <= cpus <= hw["max_cpus"]:
        raise R.SolutionRejected(R.CPUS_OVER_LIMIT, f"cpus must be an integer from 1 to {hw['max_cpus']}")
    mem = d["memory_mib"]
    max_mem = hw["max_memory_mib"]
    if isinstance(mem, bool) or not isinstance(mem, int) or not MIN_MEMORY_MIB <= mem <= max_mem:
        raise R.SolutionRejected(
            R.MEMORY_INVALID,
            f"memory_mib must be an integer from {MIN_MEMORY_MIB} to {max_mem} MiB (e.g. 4096 for 4 GiB)",
        )
    return d


def parse_env(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise R.SolutionRejected(R.ENV_INVALID, f".env line {n} is not KEY=value")
        key, value = (s.strip() for s in line.split("=", 1))
        if key.startswith("export "):
            raise R.SolutionRejected(R.ENV_INVALID, f".env line {n}: no 'export'")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if key not in ENV_KEYS:
            raise R.SolutionRejected(R.ENV_UNKNOWN_KEY, f"{key} (only {', '.join(ENV_KEYS)} are allowed)")
        if key in out:
            raise R.SolutionRejected(R.ENV_INVALID, f"{key} appears twice")
        out[key] = value
    if not HF_REPO_RE.match(out.get("HF_REPO_ID", "")):
        raise R.SolutionRejected(R.ENV_BAD_REPO, "HF_REPO_ID must be owner/name")
    if not SHA40_RE.match(out.get("HF_REVISION", "")):
        raise R.SolutionRejected(R.ENV_BAD_REVISION, "HF_REVISION must be a full 40-character commit sha")
    out.setdefault("HF_TOKEN", "")  # optional: only public repos may omit it
    return out


def check_lock(text: str) -> list[str]:
    """Every requirement pinned with ==, every one hashed, no indexes, URLs, paths, or pip options.

    Uses ``shlex.split`` (matching pip's ``requirements`` line parser) so quoted options such as
    ``"--no-binary=:all:"`` or ``"-c"`` can never slip past regex option checks.
    """
    logical, buf = [], ""
    for raw in text.splitlines():
        line = re.split(r"(?:^|\s)#", raw, maxsplit=1)[0].rstrip()
        if line.endswith("\\"):
            buf += line[:-1] + " "
            continue
        buf += line
        if buf.strip():
            logical.append(buf.strip())
        buf = ""
    if buf.strip():
        logical.append(buf.strip())
    pins = []
    for entry in logical:
        if any(ord(ch) < 0x20 and ch not in ("\t",) for ch in entry):
            raise R.SolutionRejected(R.LOCK_FORBIDDEN_OPTION, f"requirements.lock: control character in {entry[:80]!r}")
        try:
            shlex_tokens = shlex.split(entry, comments=False, posix=True)
        except ValueError as exc:
            raise R.SolutionRejected(
                R.LOCK_FORBIDDEN_OPTION,
                f"requirements.lock: invalid quoting in {entry[:80]!r} ({exc})",
            ) from None
        if not shlex_tokens:
            continue
        # Reject ANY option-like token (bare or quoted) other than exact --hash=sha256:<64hex>.
        for tok in shlex_tokens:
            if tok.startswith("-") and not LOCK_HASH_RE.match(tok):
                raise R.SolutionRejected(
                    R.LOCK_FORBIDDEN_OPTION,
                    f"requirements.lock: {entry[:80]} (only name==version lines)",
                )
        # Also verify raw regex scan so unquoted options or hyphen flags can never sneak past.
        raw_options = re.findall(r"(?:^|\s)(-{1,2}[A-Za-z][\w-]*)", entry)
        if any(o != "--hash" for o in raw_options):
            raise R.SolutionRejected(R.LOCK_FORBIDDEN_OPTION, f"requirements.lock: {entry[:80]} (only name==version lines)")

        # Partition shlex tokens into requirement+optional-marker prefix and strictly trailing --hash= tokens.
        first_hash_idx = next((i for i, t in enumerate(shlex_tokens) if t.startswith("--hash=")), None)
        req_tokens = shlex_tokens if first_hash_idx is None else shlex_tokens[:first_hash_idx]
        hash_tokens = [] if first_hash_idx is None else shlex_tokens[first_hash_idx:]
        if not req_tokens:
            raise R.SolutionRejected(R.LOCK_FORBIDDEN_OPTION, f"requirements.lock: {entry[:80]} (only name==version lines)")

        req_part = entry.partition("--hash=")[0].strip()
        if req_part.startswith("-"):
            raise R.SolutionRejected(R.LOCK_FORBIDDEN_OPTION, f"requirements.lock: {entry[:80]} (only name==version lines)")
        if "://" in req_part or "@" in req_part or "/" in req_part.split(";", 1)[0] or "\\" in req_part.split(";", 1)[0]:
            raise R.SolutionRejected(R.LOCK_FORBIDDEN_OPTION, f"requirements.lock: {req_part} (no URLs or paths)")
        # The package pin before ';' must be unquoted and match name==version cleanly.
        raw_name = req_part.split(";", 1)[0].strip()
        if any(q in raw_name for q in ("'", '"')):
            raise R.SolutionRejected(R.LOCK_FORBIDDEN_OPTION, f"requirements.lock: quoted requirement {raw_name!r}")
        m = LOCK_REQ_RE.match(raw_name)
        if not m:
            raise R.SolutionRejected(R.LOCK_UNPINNED, f"requirements.lock: {raw_name} must be name==version")
        pkg_norm = re.sub(r"[-_.]+", "-", m.group(1)).lower()
        if pkg_norm in FORBIDDEN_LOCK_PACKAGES:
            raise R.SolutionRejected(R.LOCK_FORBIDDEN_OPTION, f"requirements.lock: {m.group(1)} may not be overridden")
        if first_hash_idx is None or not hash_tokens or not all(LOCK_HASH_RE.match(t) for t in hash_tokens):
            raise R.SolutionRejected(R.LOCK_MISSING_HASH, f"requirements.lock: {raw_name} needs --hash=sha256:<64 hex>")
        # Reject any extra raw tokens after --hash= (matching pip's token boundary).
        raw_hash_tail = entry.partition("--hash=")[2]
        raw_tail_tokens = ("--hash=" + raw_hash_tail).split()
        if not raw_tail_tokens or not all(LOCK_HASH_RE.match(t) for t in raw_tail_tokens):
            raise R.SolutionRejected(R.LOCK_MISSING_HASH, f"requirements.lock: {raw_name} needs --hash=sha256:<64 hex>")
        pins.append(raw_name)
    return pins


# ── g5: which files a weights repo may hold ─────────────────────────────────

WEIGHT_SUFFIXES = {"safetensors": (".safetensors",)}
REPO_TEXT_SUFFIXES = (".json", ".txt", ".md", ".yaml", ".yml")
REPO_TEXT_NAMES = (".gitattributes", "LICENSE", "README")


def check_weight_files(filenames: list[str], formats: list[str]) -> None:
    """Every file is a weight file in an allowed format or small text (config, card).

    Pickle-based checkpoints (.pt, .pth, .bin, .ckpt, .pkl) run code when
    loaded, so they are refused even though the sandbox would contain them:
    anyone who forks a revealed solution loads these weights on their own machine.
    Hidden dot-directories (e.g. ``.cache/model.safetensors``) are also rejected
    so weights can never be smuggled past Hugging Face pin filters.
    """
    hidden_dirs = [
        n for n in filenames
        if any(part.startswith(".") for part in PurePosixPath(n).parts[:-1])
    ]
    if hidden_dirs:
        raise R.SolutionRejected(
            R.HF_WEIGHTS_FORMAT,
            f"{', '.join(sorted(hidden_dirs)[:5])}: weights repo must not contain hidden dot-directories (e.g. .cache/)",
        )
    allowed = tuple(sfx for f in formats for sfx in WEIGHT_SUFFIXES[f])
    bad = [n for n in filenames
           if not n.lower().endswith(allowed + REPO_TEXT_SUFFIXES) and PurePosixPath(n).name not in REPO_TEXT_NAMES]
    if bad:
        raise R.SolutionRejected(R.HF_WEIGHTS_FORMAT,
                                 f"{', '.join(sorted(bad)[:5])}: weights must be {' or '.join(allowed)}; "
                                 "convert with safetensors.torch.save_file")
    if not any(n.lower().endswith(allowed) for n in filenames):
        raise R.SolutionRejected(R.HF_WEIGHTS_FORMAT, f"no {' or '.join(allowed)} file in the repo")


# ── g3: the contract, by AST ────────────────────────────────────────────────


def _module_root(name: str) -> str:
    return name.split(".", 1)[0]


def _banned_imports(tree: ast.AST, path: str) -> None:
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module]
        elif isinstance(node, ast.Call):
            fn = node.func
            is_dyn = (isinstance(fn, ast.Name) and fn.id == "__import__") or \
                     (isinstance(fn, ast.Attribute) and fn.attr == "import_module")
            if is_dyn:
                arg_node = node.args[0] if node.args else next(
                    (kw.value for kw in node.keywords if kw.arg == "name"), None)
                if isinstance(arg_node, ast.Constant) and isinstance(arg_node.value, str):
                    names = [arg_node.value]
        for n in names:
            if _module_root(n) in BANNED_MODULES:
                raise R.SolutionRejected(R.BANNED_IMPORT, f"{path}:{node.lineno} imports {n}")


def _dotted_name(node: ast.AST) -> str | None:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def _base_aliases(tree: ast.Module, module: str, cls: str) -> tuple[set[str], set[str]]:
    """Names bound to the base class, and dotted/short names bound to its module."""
    direct, modules = set(), set()
    parent, _, leaf = module.rpartition(".")
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 0:
            if node.module == module:
                direct |= {a.asname or a.name for a in node.names if a.name == cls}
            elif parent and node.module == parent:
                modules |= {a.asname or a.name for a in node.names if a.name == leaf}
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name == module:
                    modules.add(a.asname or a.name)
    return direct, modules


def check_contract(files: Mapping[str, bytes], base_class: str) -> str:
    """Return the name of the one subclass in model.py that overrides every required method."""
    trees = {}
    for path, content in files.items():
        if path.endswith(".py"):
            try:
                trees[path] = ast.parse(content.decode("utf-8"), filename=path)
            except SyntaxError as exc:
                raise R.SolutionRejected(R.SYNTAX_ERROR, f"{path}:{exc.lineno}: {exc.msg}") from None
            except (RecursionError, MemoryError):
                raise R.SolutionRejected(R.SYNTAX_ERROR, f"{path}: source could not be parsed") from None
    for path, tree in sorted(trees.items()):
        _banned_imports(tree, path)

    module, cls = base_class.split(":")
    tree = trees["model.py"]
    direct, modules = _base_aliases(tree, module, cls)
    candidates = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for base in node.bases:
            if (isinstance(base, ast.Name) and base.id in direct) or (
                    isinstance(base, ast.Attribute) and base.attr == cls
                    and _dotted_name(base.value) in modules):
                candidates.append(node)
                break
    if not candidates:
        raise R.SolutionRejected(R.CONTRACT_NO_SUBCLASS, f"model.py defines no subclass of {base_class}")
    if len(candidates) > 1:
        raise R.SolutionRejected(R.CONTRACT_MULTIPLE_SUBCLASSES, ", ".join(c.name for c in candidates))
    node = candidates[0]
    defined = {n.name for n in node.body if isinstance(n, ast.FunctionDef)}
    assigned: set[str] = set()
    for stmt in node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            assigned.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    assigned.add(tgt.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            assigned.add(stmt.target.id)
    forbidden = sorted(assigned & RESERVED_METHODS)
    if forbidden:
        raise R.SolutionRejected(
            R.CONTRACT_FORBIDDEN_OVERRIDE,
            f"{node.name} must not override reserved SDK methods: {', '.join(forbidden)}",
        )
    missing = [m for m in REQUIRED_METHODS if m not in defined]
    if missing:
        raise R.SolutionRejected(R.CONTRACT_MISSING_OVERRIDE, f"{node.name} does not override {', '.join(missing)}")
    return node.name


# ── everything static, in gate order ────────────────────────────────────────


def run_static_checks_on_files(
    files: Mapping[str, bytes],
    manifest: Mapping[str, Any],
    *,
    sha256: str = "",
) -> StaticReport:
    check_layout(files)
    descriptor = check_descriptor(files["radiant_solution.json"].decode(), manifest)
    env = parse_env(files[".env"].decode())
    check_lock(files["requirements.lock"].decode())
    check_contract(files, manifest["solution"]["base_class"])
    from .obfuscation import check as check_obfuscation

    check_obfuscation(files, manifest["gates"]["obfuscation_rules"])  # g4
    return StaticReport(
        sha256=sha256,
        code_sha256=code_sha256(files),
        files={p: len(c) for p, c in sorted(files.items())},
        descriptor=descriptor,
        env=env,
    )


def run_static_checks(zip_bytes: bytes, manifest: Mapping[str, Any]) -> StaticReport:
    limits = manifest["limits"]
    files = read_zip(zip_bytes, max_zip_mb=limits["max_solution_zip_mb"],
                     max_unzipped_mb=limits["max_solution_unzipped_mb"])
    return run_static_checks_on_files(
        files,
        manifest,
        sha256="sha256:" + hashlib.sha256(zip_bytes).hexdigest(),
    )
