"""Structured clinical & acquisition factor extraction from DataHive study metadata."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from data.adapter import (
    DEFAULT_POSITIVE_CERTAINTY,
    INACTIVE_STATUSES,
    NO_FINDING_CONDITIONS,
    extract_labels,
)

DEFAULT_CONDITIONS: tuple[str, ...] = ("tuberculosis", "silicosis", "pneumonia", "fibrosis")
_CERTAINTY_RANK: dict[str, int] = {"definite": 3, "probable": 2, "possible": 1}


def _norm_str(val: Any) -> str:
    return str(val or "").strip().lower()


def _normalize_location(raw: Any) -> str:
    s = _norm_str(raw)
    if not s:
        return ""
    if "upper" in s:
        return "upper zone"
    if "mid" in s:
        return "mid zone"
    if "lower" in s:
        return "lower zone"
    if "diffuse" in s or "general" in s or "whole" in s:
        return "diffuse"
    if "hilar" in s or "hilum" in s:
        return "hilar"
    return s


def _normalize_laterality(raw: Any) -> str:
    s = _norm_str(raw)
    if not s:
        return ""
    if s in ("l", "left", "left lung"):
        return "left"
    if s in ("r", "right", "right lung"):
        return "right"
    if s in ("b", "bilateral", "both"):
        return "bilateral"
    return s


def _normalize_sex(raw: Any) -> str:
    s = str(raw or "").strip().upper()
    if s in ("M", "MALE"):
        return "M"
    if s in ("F", "FEMALE"):
        return "F"
    return "U"


def _active_pathology_findings(findings: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    """Return active non-normal findings (including definite, probable, and possible)."""
    out: list[dict[str, Any]] = []
    for f in findings or ():
        if not isinstance(f, Mapping):
            continue
        status = _norm_str(f.get("status"))
        if status in INACTIVE_STATUSES:
            continue
        cond = _norm_str(f.get("condition"))
        if not cond or cond in NO_FINDING_CONDITIONS:
            continue
        out.append(dict(f))
    return out


@dataclass(frozen=True)
class StudyMetadata:
    token: str
    filename: str
    sha256: str
    country: str
    sex: str
    date: str
    acquisition_date: str
    acquisition_month: str
    size_bytes: int
    width: int
    height: int
    labels: dict[str, int]
    primary_condition: str
    condition_combo: str
    finding_burden: str
    laterality: str
    location: str
    certainty: str
    primary_descriptor: str
    descriptors: tuple[str, ...] = field(default_factory=tuple)
    active_conditions: tuple[str, ...] = field(default_factory=tuple)
    is_normal: bool = False
    is_diseased: bool = False

    def to_json_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["descriptors"] = list(self.descriptors)
        d["active_conditions"] = list(self.active_conditions)
        return d

    @classmethod
    def from_json_dict(cls, raw: Mapping[str, Any]) -> "StudyMetadata":
        return cls(
            token=str(raw["token"]),
            filename=str(raw["filename"]),
            sha256=str(raw.get("sha256", "")),
            country=str(raw.get("country", "")),
            sex=str(raw.get("sex", "U")),
            date=str(raw.get("date", "")),
            acquisition_date=str(raw.get("acquisition_date", "")),
            acquisition_month=str(raw.get("acquisition_month", "unknown")),
            size_bytes=int(raw.get("size_bytes", 0)),
            width=int(raw.get("width", 0)),
            height=int(raw.get("height", 0)),
            labels={str(k): int(v) for k, v in dict(raw.get("labels", {})).items()},
            primary_condition=str(raw.get("primary_condition", "normal")),
            condition_combo=str(raw.get("condition_combo", "normal")),
            finding_burden=str(raw.get("finding_burden", "normal (0)")),
            laterality=str(raw.get("laterality", "normal")),
            location=str(raw.get("location", "normal")),
            certainty=str(raw.get("certainty", "normal")),
            primary_descriptor=str(raw.get("primary_descriptor", "normal")),
            descriptors=tuple(str(x) for x in (raw.get("descriptors") or ())),
            active_conditions=tuple(str(x) for x in (raw.get("active_conditions") or ())),
            is_normal=bool(raw.get("is_normal", False)),
            is_diseased=bool(raw.get("is_diseased", False)),
        )


def parse_study_metadata(
    entry: Mapping[str, Any],
    *,
    token: str,
    width: int = 0,
    height: int = 0,
    target_conditions: Sequence[str] = DEFAULT_CONDITIONS,
    positive_certainty: Sequence[str] = DEFAULT_POSITIVE_CERTAINTY,
) -> StudyMetadata:
    """Parse a DataHive `/files` entry into structured EDA factors for clustering & probing."""
    findings = entry.get("findings") or ()
    labels = extract_labels(findings, target_conditions, positive_certainty=positive_certainty)
    active = _active_pathology_findings(findings)

    pos_targets = sorted(lbl for lbl, val in labels.items() if val == 1)
    active_conds = tuple(sorted({_norm_str(f.get("condition")) for f in active}))

    is_normal = len(active) == 0
    is_diseased = not is_normal

    if len(pos_targets) == 1:
        primary_condition = pos_targets[0]
        condition_combo = pos_targets[0]
        finding_burden = "single (1)"
    elif len(pos_targets) >= 2:
        primary_condition = "co-occurring"
        condition_combo = " + ".join(pos_targets)
        finding_burden = "co-occurring (2+)"
    elif active:
        # Active findings exist, either `possible` only or outside target_conditions.
        certs_present = {_norm_str(f.get("certainty", "definite")) for f in active}
        target_set = set(target_conditions)
        if any(c in target_set for c in active_conds) and certs_present == {"possible"}:
            primary_condition = "possible_only"
            condition_combo = "possible: " + " + ".join(c for c in active_conds if c in target_set)
        else:
            primary_condition = "other_finding"
            condition_combo = " + ".join(active_conds)
        finding_burden = "single (1)" if len(active_conds) == 1 else "co-occurring (2+)"
    else:
        primary_condition = "normal"
        condition_combo = "normal"
        finding_burden = "normal (0)"

    if is_normal:
        laterality = "normal"
        location = "normal"
        certainty = "normal"
        primary_descriptor = "normal"
        all_descriptors: tuple[str, ...] = ()
    else:
        lats = sorted({lat for f in active if (lat := _normalize_laterality(f.get("laterality")))})
        if not lats:
            laterality = "unspecified"
        elif len(lats) == 1:
            laterality = lats[0]
        elif "bilateral" in lats or ("left" in lats and "right" in lats):
            laterality = "bilateral"
        else:
            laterality = "mixed"

        locs = sorted({loc for f in active if (loc := _normalize_location(f.get("location")))})
        if not locs:
            location = "unspecified"
        elif len(locs) == 1:
            location = locs[0]
        else:
            location = "mixed"

        certs = [_norm_str(f.get("certainty", "definite")) for f in active]
        certs = [c for c in certs if c]
        if not certs:
            certainty = "unspecified"
        else:
            certainty = max(certs, key=lambda c: (_CERTAINTY_RANK.get(c, 0), c))

        desc_list: list[str] = []
        for f in active:
            raw_desc = f.get("descriptors") or ()
            if isinstance(raw_desc, str):
                raw_desc = [raw_desc]
            for d in raw_desc:
                nd = _norm_str(d)
                if nd:
                    desc_list.append(nd)
        unique_desc = tuple(sorted(set(desc_list)))
        all_descriptors = unique_desc
        if not unique_desc:
            primary_descriptor = "unspecified"
        elif len(unique_desc) == 1:
            primary_descriptor = unique_desc[0]
        else:
            primary_descriptor = "multi_descriptor"

    acq_date = str(entry.get("acquisition_date") or "").strip()
    study_date = str(entry.get("date") or "").strip()
    date_for_month = acq_date or study_date
    acq_month = date_for_month[:7] if len(date_for_month) >= 7 else "unknown"

    return StudyMetadata(
        token=token,
        filename=str(entry.get("filename", "")),
        sha256=str(entry.get("sha256", "")).strip().lower(),
        country=str(entry.get("country", "")).strip().upper(),
        sex=_normalize_sex(entry.get("sex")),
        date=study_date,
        acquisition_date=acq_date,
        acquisition_month=acq_month,
        size_bytes=int(entry.get("size_bytes") or 0),
        width=int(width),
        height=int(height),
        labels=labels,
        primary_condition=primary_condition,
        condition_combo=condition_combo,
        finding_burden=finding_burden,
        laterality=laterality,
        location=location,
        certainty=certainty,
        primary_descriptor=primary_descriptor,
        descriptors=all_descriptors,
        active_conditions=active_conds,
        is_normal=is_normal,
        is_diseased=is_diseased,
    )


def write_metadata_jsonl(records: Sequence[StudyMetadata], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.to_json_dict(), sort_keys=True) + "\n")


def read_metadata_jsonl(path: Path) -> list[StudyMetadata]:
    out: list[StudyMetadata] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(StudyMetadata.from_json_dict(json.loads(line)))
    return out


def summarize_cohort(records: Sequence[StudyMetadata]) -> dict[str, Any]:
    """Compute cohort distribution counts across all thesis factors for the EDA report."""
    desc_counter: Counter[str] = Counter()
    for r in records:
        if r.descriptors:
            desc_counter.update(r.descriptors)
        elif r.is_normal:
            desc_counter["normal"] += 1
        else:
            desc_counter["unspecified"] += 1

    return {
        "total_studies": len(records),
        "countries": dict(Counter(r.country for r in records).most_common()),
        "sex": dict(Counter(r.sex for r in records).most_common()),
        "primary_condition": dict(Counter(r.primary_condition for r in records).most_common()),
        "condition_combo": dict(Counter(r.condition_combo for r in records).most_common(20)),
        "finding_burden": dict(Counter(r.finding_burden for r in records).most_common()),
        "laterality": dict(Counter(r.laterality for r in records).most_common()),
        "location": dict(Counter(r.location for r in records).most_common()),
        "certainty": dict(Counter(r.certainty for r in records).most_common()),
        "top_descriptors": dict(desc_counter.most_common(15)),
        "acquisition_months": dict(Counter(r.acquisition_month for r in records).most_common(15)),
    }
