"""Stable reason codes, shared by the SDK and the validator's gates.

A miner sees the same code from ``radiant-sdk validate`` as from the
validator, because both call the same checks. Codes never change meaning;
add new ones instead.
"""

from __future__ import annotations


class SolutionRejected(Exception):
    """A solution failed a check. ``code`` is one of the constants below."""

    def __init__(self, code: str, detail: str, *, log: str | None = None) -> None:
        self.code = code
        self.detail = detail
        self.log = log
        super().__init__(f"{code}: {detail}")


class InfraUnavailable(Exception):
    """Not the miner's fault (e.g. no GPU capacity). Retry later; never scored."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


# Infrastructure, never a miner fault. In rounds and in g8 qualification these
# make an entry infra_failed: not scored, requeued once, and only
# a second one is terminal. Anything after the harness's start marker is the
# miner's (crash, timeout, bad output).
GPU_UNAVAILABLE = "GPU_UNAVAILABLE"
SANDBOX_START_FAILED = "SANDBOX_START_FAILED"
HF_INFRA_ERROR = "HF_INFRA_ERROR"
BUILD_INFRA_ERROR = "BUILD_INFRA_ERROR"
STORAGE_UNAVAILABLE = "STORAGE_UNAVAILABLE"
INFRA_CODES = frozenset({GPU_UNAVAILABLE, SANDBOX_START_FAILED, HF_INFRA_ERROR, BUILD_INFRA_ERROR,
                         STORAGE_UNAVAILABLE})

# g0 identity and g1 integrity (validator side)
NOT_REGISTERED = "NOT_REGISTERED"
CAMPAIGN_NOT_OPEN = "CAMPAIGN_NOT_OPEN"
DISQUALIFIED = "DISQUALIFIED"
ZIP_MISSING = "ZIP_MISSING"
SHA256_MISMATCH = "SHA256_MISMATCH"
CODE_SHA256_MISMATCH = "CODE_SHA256_MISMATCH"
# g6
DUPLICATE = "DUPLICATE"
# a validator bug, not the miner's: handled like infrastructure
WORKER_ERROR = "WORKER_ERROR"

# g1 integrity / g2 archive safety
ZIP_TOO_LARGE = "ZIP_TOO_LARGE"
ZIP_INVALID = "ZIP_INVALID"
UNZIPPED_TOO_LARGE = "UNZIPPED_TOO_LARGE"
TOO_MANY_FILES = "TOO_MANY_FILES"
PATH_ESCAPE = "PATH_ESCAPE"
SYMLINK = "SYMLINK"
NESTED_ARCHIVE = "NESTED_ARCHIVE"
OPAQUE_BINARY = "OPAQUE_BINARY"
MISSING_FILE = "MISSING_FILE"
UNEXPECTED_FILE = "UNEXPECTED_FILE"
# descriptor (radiant_solution.json)
DESCRIPTOR_INVALID = "DESCRIPTOR_INVALID"
BASE_CLASS_MISMATCH = "BASE_CLASS_MISMATCH"
SDK_VERSION_MISMATCH = "SDK_VERSION_MISMATCH"
GPU_NOT_ALLOWED = "GPU_NOT_ALLOWED"
CPUS_OVER_LIMIT = "CPUS_OVER_LIMIT"
MEMORY_INVALID = "MEMORY_INVALID"
BATCH_SIZE_INVALID = "BATCH_SIZE_INVALID"
# .env (g5's static part)
ENV_INVALID = "ENV_INVALID"
ENV_UNKNOWN_KEY = "ENV_UNKNOWN_KEY"
ENV_BAD_REPO = "ENV_BAD_REPO"
ENV_BAD_REVISION = "ENV_BAD_REVISION"
# requirements.lock
LOCK_INVALID = "LOCK_INVALID"
LOCK_UNPINNED = "LOCK_UNPINNED"
LOCK_MISSING_HASH = "LOCK_MISSING_HASH"
LOCK_FORBIDDEN_OPTION = "LOCK_FORBIDDEN_OPTION"
# g3 contract (AST, no import)
SYNTAX_ERROR = "SYNTAX_ERROR"
CONTRACT_NO_SUBCLASS = "CONTRACT_NO_SUBCLASS"
CONTRACT_MULTIPLE_SUBCLASSES = "CONTRACT_MULTIPLE_SUBCLASSES"
CONTRACT_MISSING_OVERRIDE = "CONTRACT_MISSING_OVERRIDE"
CONTRACT_FORBIDDEN_OVERRIDE = "CONTRACT_FORBIDDEN_OVERRIDE"
BANNED_IMPORT = "BANNED_IMPORT"
# g4 obfuscation
OBFUSCATED = "OBFUSCATED"
# g5 Hugging Face
HF_UNREACHABLE = "HF_UNREACHABLE"
HF_REVISION_MISMATCH = "HF_REVISION_MISMATCH"
HF_WEIGHTS_TOO_LARGE = "HF_WEIGHTS_TOO_LARGE"
HF_HASH_MISMATCH = "HF_HASH_MISMATCH"
HF_WEIGHTS_FORMAT = "HF_WEIGHTS_FORMAT"
HF_TOKEN_WRITE_SCOPE = "HF_TOKEN_WRITE_SCOPE"
# g7 build / g8 qualification (harness)
BUILD_FAILED = "BUILD_FAILED"
BUILD_TIMEOUT = "BUILD_TIMEOUT"
IMPORT_FAILED = "IMPORT_FAILED"
INIT_FAILED = "INIT_FAILED"
LOAD_TIMEOUT = "LOAD_TIMEOUT"
LOAD_CRASH = "LOAD_CRASH"
EVAL_CRASH = "EVAL_CRASH"
EVAL_TIMEOUT = "EVAL_TIMEOUT"
BAD_OUTPUT = "BAD_OUTPUT"
SCORE_DRIFT = "SCORE_DRIFT"
SANDBOX_FAILED = "SANDBOX_FAILED"

# Only these fixed reason codes may ever be accepted from a sandbox harness.
# Enforcing this allowlist on the host prevents a malicious sandbox from
# smuggling evaluation data out through round_entries.reason_code.
SANDBOX_REASON_CODES = frozenset({
    IMPORT_FAILED,
    INIT_FAILED,
    LOAD_TIMEOUT,
    LOAD_CRASH,
    EVAL_CRASH,
    EVAL_TIMEOUT,
    BAD_OUTPUT,
    SCORE_DRIFT,
    SANDBOX_FAILED,
})


def sanitize_sandbox_reason(code: object, default: str = EVAL_CRASH) -> str:
    """Return ``code`` only if it is in ``SANDBOX_REASON_CODES``; otherwise ``default``."""
    return code if isinstance(code, str) and code in SANDBOX_REASON_CODES else default
