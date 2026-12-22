"""radiant-sdk: lock | prepare | validate | submit | status | rounds | serve.

    radiant-sdk lock requirements.in --out requirements.lock
    radiant-sdk prepare ./my-miner --out build
    radiant-sdk prepare --from sha256:<hash> --campaign testnet-cxr-002 --out my-fork
    radiant-sdk validate build/solution.zip --campaign testnet-cxr-002 [--api-url URL | --manifest FILE]
    radiant-sdk submit build/solution.zip --campaign testnet-cxr-002
    radiant-sdk status <sha256>
    radiant-sdk rounds --campaign testnet-cxr-002 [--round latest|<id>]
    radiant-sdk serve ./my-miner --weights ./weights --labels tuberculosis,silicosis,pneumonia,fibrosis

``submit`` checks the validation receipt before it does anything else: it
refuses to presign, upload or pay unless a passing receipt for this exact
zip, campaign manifest and SDK version is under 24 hours old. Then it
uploads, pays the fee from the coldkey and commits with the hotkey.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import DEFAULT_API_URL, SDK_VERSION
from . import reasons as R


def _miner_env(path: str | None) -> None:
    """Load miner.env (RADIANT_API_URL, wallet, network) without overriding the environment."""
    p = Path(path or "miner.env")
    if not p.is_file():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = (s.strip() for s in line.split("=", 1))
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                v = v[1:-1]
            os.environ.setdefault(k, v)


def cmd_prepare(args) -> int:
    from dataclasses import asdict

    from .packaging import fork_revealed, prepare
    from .validate import resolve_api_url

    if args.from_sha256:
        if not args.campaign:
            raise ValueError("prepare --from requires --campaign <campaign_id>")
        base = resolve_api_url(args.api_url)
        short = args.from_sha256.removeprefix("sha256:")[:12]
        out_dir = Path(args.out or args.src or f"fork-{short}")
        forked = fork_revealed(
            args.from_sha256,
            args.campaign,
            out_dir,
            api_url=base,
            force=args.force,
        )
        print(json.dumps(asdict(forked), indent=2))
        return 0

    if not args.src:
        raise ValueError("prepare requires a source directory (or --from <sha256> --campaign <id>)")
    result = prepare(Path(args.src), Path(args.out or "build"))
    print(json.dumps({"zip": result.zip_path, "sha256": result.sha256, "code_sha256": result.code_sha256,
                      "files": result.files, "skipped": result.skipped}, indent=2))
    return 0


def cmd_lock(args) -> int:
    from .lock import main as lock_main

    return lock_main(args.requirements, args.out)


def cmd_validate(args) -> int:
    from .validate import ValidateOptions, validate

    opts = ValidateOptions(
        campaign_id=args.campaign,
        api_url=args.api_url,
        manifest_file=Path(args.manifest) if args.manifest else None,
        modal_environment=args.modal_environment,
        static_only=args.static_only,
        local=args.local,
        weights_dir=Path(args.weights_dir) if args.weights_dir else None,
        gpu_wait_s=args.gpu_wait,
    )
    result = validate(Path(args.zip), opts)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def cmd_submit(args) -> int:
    from .checks import run_static_checks
    from .validate import check_receipt, check_weights_metadata, fetch_campaign

    if args.skip_hf and not args.skip_modal_validate:
        print("radiant-sdk submit: refused: --skip-hf can only be used with --skip-modal-validate", file=sys.stderr)
        return 2

    if args.manifest:  # offline check only: receipt or local static checks
        campaign = fetch_campaign(args.campaign, manifest_file=Path(args.manifest))
        if args.skip_modal_validate:
            report = run_static_checks(Path(args.zip).read_bytes(), campaign["manifest"])
            if not args.skip_hf:
                limits = campaign["manifest"]["limits"]
                formats = (campaign["manifest"].get("gates") or {}).get("weights_formats", ["safetensors"])
                check_weights_metadata(report.env, limits["max_weights_mb"], formats)
            print(
                f"radiant-sdk submit: static checks OK ({report.sha256}, --skip-modal-validate); "
                "submitting needs --api-url, not --manifest. Nothing was sent.",
                file=sys.stderr,
            )
            return 3
        try:
            receipt = check_receipt(Path(args.zip), args.campaign, campaign["manifest_hash"])
        except ValueError as exc:
            print(f"radiant-sdk submit: refused: {exc}", file=sys.stderr)
            return 2
        print(f"radiant-sdk submit: receipt OK ({receipt['validated_at']}, {receipt['sha256']}); "
              "submitting needs --api-url, not --manifest. Nothing was sent.", file=sys.stderr)
        return 3
    from .submit import submit

    try:
        network = args.network or os.environ.get("RADIANT_NETWORK", "test")
        raw_netuid = args.netuid or os.environ.get("RADIANT_NETUID", "706" if network == "test" else "")
        if not raw_netuid:
            raise ValueError(f"--netuid or RADIANT_NETUID must be set for network {network!r}")
        netuid = int(raw_netuid)
        result = submit(
            Path(args.zip),
            args.campaign,
            api_url=args.api_url,
            network=network,
            netuid=netuid,
            wallet_name=args.wallet_name or os.environ.get("WALLET_NAME", "default"),
            wallet_hotkey=args.wallet_hotkey or os.environ.get("WALLET_HOTKEY", "default"),
            yes=args.yes,
            dry_run=args.dry_run,
            max_fee_tao=args.max_fee_tao,
            payment_block=args.payment_block,
            payment_tx=args.payment_tx,
            wait_s=args.wait,
            skip_modal_validate=args.skip_modal_validate,
            skip_hf=args.skip_hf,
        )
    except ValueError as exc:
        print(f"radiant-sdk submit: refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


def _short_hk(hk: str | None) -> str:
    if not hk:
        return "-"
    return f"{hk[:6]}...{hk[-4:]}" if len(hk) > 13 else hk


def _fmt_num(val, fmt: str = ".4f", suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{float(val):{fmt}}{suffix}"


def format_rounds_list(payload: dict) -> str:
    round_size = payload.get("round_size", "?")
    round_max_size = payload.get("round_max_size")
    cap_note = f" (max {round_max_size})" if round_max_size is not None and round_max_size != round_size else ""
    lines = [
        f"Campaign: {payload['campaign_id']} | Queued challengers: {payload.get('queued_challengers', 0)}/{round_size}{cap_note}",
    ]
    rounds = payload.get("rounds") or []
    if not rounds:
        lines.append("(no rounds yet)")
        return "\n".join(lines)
    lines.append(f"{'ROUND':<6} {'ID':<6} {'STATUS':<10} {'SEED_BLOCK':<11} {'ENTRIES':<8} {'LEADER_Q':<9} {'OVERTAKEN':<10} SETTLED_AT")
    for r in rounds:
        settled = r.get("settled_at") or "-"
        extra = f" ({r['void_reason']})" if r.get("void_reason") else ""
        lines.append(
            f"#{r['round_ordinal']:<5} {r['round_id']:<6} {r['status']:<10} {r['seed_block']:<11} "
            f"{r.get('entry_count', 0):<8} {_fmt_num(r.get('leader_quality')):<9} "
            f"{'yes' if r.get('overtaken') else 'no':<10} {settled}{extra}"
        )
    return "\n".join(lines)


def format_round_detail(payload: dict) -> str:
    void_note = f" ({payload['void_reason']})" if payload.get("void_reason") else ""
    lines = [
        f"Round #{payload['round_ordinal']} (id={payload['round_id']}, campaign={payload['campaign_id']}) "
        f"| status={payload['status']}{void_note} | seed_block={payload['seed_block']} "
        f"| overtaken={'yes' if payload.get('overtaken') else 'no'}",
    ]
    elig = payload.get("eligible_labels") or []
    skipped = payload.get("skipped_labels") or []
    if elig:
        lines.append(f"Eligible labels: {', '.join(elig)}" + (f" | Skipped: {', '.join(skipped)}" if skipped else ""))
    entries = payload.get("entries") or []
    if not entries:
        lines.append("(no entries)")
        return "\n".join(lines)
    winner_id = payload.get("winner_submission_id")
    lines.append(
        f"{'RANK':<5} {'ROLE':<11} {'SUB':<6} {'HOTKEY':<14} {'STATUS':<13} "
        f"{'FINAL':<8} {'QUALITY':<8} {'SPEED':<8} {'COST':<8} {'GPU':<6} {'CPU':<4} {'RAM':<7} {'EVAL_S':<8} COST_USD"
    )
    for idx, e in enumerate(entries, start=1):
        tags = []
        if winner_id is not None and e["submission_id"] == winner_id:
            tags.append("*WINNER")
        if e.get("reason_code"):
            tags.append(f"({e['reason_code']})")
        tag_str = ("  " + " ".join(tags)) if tags else ""
        cost_str = f"${float(e['cost_usd']):.5f}" if e.get("cost_usd") is not None else "-"
        cpu_str = str(e["cpus_requested"]) if e.get("cpus_requested") is not None else "-"
        mem_raw = e.get("memory_mib_requested")
        if mem_raw is None:
            ram_str = "-"
        elif int(mem_raw) % 1024 == 0:
            ram_str = f"{int(mem_raw) // 1024}GiB"
        else:
            ram_str = f"{int(mem_raw)}MiB"
        lines.append(
            f"{idx:<5} {e['role']:<11} #{e['submission_id']:<5} {_short_hk(e.get('hotkey')):<14} {e['status']:<13} "
            f"{_fmt_num(e.get('final_score')):<8} {_fmt_num(e.get('quality_score')):<8} "
            f"{_fmt_num(e.get('speed_score')):<8} {_fmt_num(e.get('cost_score')):<8} "
            f"{(e.get('gpu_observed') or e.get('gpu_requested') or '-'):<6} "
            f"{cpu_str:<4} {ram_str:<7} "
            f"{_fmt_num(e.get('host_eval_s'), '.2f', 's'):<8} {cost_str}{tag_str}"
        )
        plm = e.get("per_label_metrics") or {}
        if plm:
            parts = []
            for lbl in sorted(plm):
                m = plm[lbl]
                if isinstance(m, dict):
                    auroc = m.get("auroc") if m.get("auroc") is not None else m.get("raw_metric")
                    q = m.get("quality") if m.get("quality") is not None else m.get("q")
                    if m.get("fbeta") is not None:
                        parts.append(
                            f"{lbl}:auroc={_fmt_num(auroc, '.3f')}/fbeta={_fmt_num(m.get('fbeta'), '.3f')}/q={_fmt_num(q, '.3f')}"
                        )
                    else:
                        parts.append(f"{lbl}:auroc={_fmt_num(auroc, '.3f')}/q={_fmt_num(q, '.3f')}")
                else:
                    parts.append(f"{lbl}={m}")
            lines.append(f"      per-label: {', '.join(parts)}")
    return "\n".join(lines)


def cmd_rounds(args) -> int:
    from .submit import _http
    from .validate import resolve_api_url

    base = resolve_api_url(args.api_url)
    try:
        if args.round:
            if args.round == "latest":
                if not args.campaign:
                    raise ValueError("--round latest requires --campaign <campaign_id>")
                data = _http("GET", f"{base}/v1/campaigns/{args.campaign}/rounds/latest")
            else:
                if not args.round.isdigit():
                    raise ValueError(f"--round must be 'latest' or a numeric round id, got {args.round!r}")
                data = _http("GET", f"{base}/v1/rounds/{int(args.round)}")
            print(json.dumps(data, indent=2) if args.json else format_round_detail(data))
        else:
            if not args.campaign:
                raise ValueError("rounds requires --campaign <campaign_id> (or --round <round_id>)")
            data = _http("GET", f"{base}/v1/campaigns/{args.campaign}/rounds?limit={int(args.limit)}")
            print(json.dumps(data, indent=2) if args.json else format_rounds_list(data))
    except ValueError as exc:
        print(f"radiant-sdk rounds: {exc}", file=sys.stderr)
        return 2
    return 0


def cmd_status(args) -> int:
    from .submit import _http
    from .validate import resolve_api_url

    base = resolve_api_url(args.api_url)
    sha = args.sha256 if args.sha256.startswith("sha256:") else "sha256:" + args.sha256
    try:
        print(json.dumps(_http("GET", f"{base}/v1/submissions/{sha}"), indent=2))
    except ValueError as exc:
        print(f"radiant-sdk status: {exc}", file=sys.stderr)
        return 2
    return 0


def cmd_serve(args) -> int:
    """Run a ``ChestXRayClassifier`` solution as a production HTTP ``/inference`` server."""
    from .harness import _device_info, import_solution
    from .models.v1 import create_inference_http_server, validate_predictions, verify_reserved_methods
    from .png_codec import decode_png_b64_uint16
    from .validate import fetch_campaign

    labels: tuple[str, ...]
    decimals = int(args.decimals)
    if args.labels:
        labels = tuple(lbl.strip().lower() for lbl in args.labels.split(",") if lbl.strip())
    elif args.manifest or args.campaign:
        if not args.campaign:
            raise ValueError("serve with --manifest requires --campaign <campaign_id>")
        camp = fetch_campaign(
            args.campaign,
            api_url=args.api_url,
            manifest_file=Path(args.manifest) if args.manifest else None,
        )
        labels = tuple(camp["manifest"]["labels"])
        decimals = int((camp["manifest"].get("harness") or {}).get("prediction_decimals", decimals))
    else:
        raise ValueError("serve requires --labels <l1,l2,...> or --campaign <campaign_id>")
    if not labels:
        raise ValueError("labels must not be empty")

    solution_dir = Path(args.solution).resolve()
    weights_dir = Path(args.weights).resolve()
    if not (solution_dir / "model.py").is_file():
        raise ValueError(f"no model.py found in {solution_dir}")
    if not weights_dir.is_dir():
        raise ValueError(f"weights directory does not exist: {weights_dir}")

    cls = import_solution(solution_dir)
    verify_reserved_methods(cls)
    cls.labels = labels
    device, _ = _device_info(args.device)
    model = cls()
    model.load_model(weights_dir, device)

    auth_token = args.auth_token if args.auth_token is not None else os.environ.get("RADIANT_INFERENCE_TOKEN", "")
    bind_host = str(args.host).strip()
    is_loopback = bind_host.lower() in ("127.0.0.1", "localhost", "::1")
    if not is_loopback and not auth_token:
        raise ValueError(
            f"refusing to bind {bind_host!r} without authentication; "
            "set RADIANT_INFERENCE_TOKEN / --auth-token or bind to 127.0.0.1 for local testing"
        )
    print(
        f"[radiant-sdk:serve] serving {cls.__name__} on http://{bind_host}:{args.port} "
        f"(device={device}, labels={list(labels)}, auth={'bearer' if auth_token else 'none'})",
        file=sys.stderr,
        flush=True,
    )

    # Dispatch through the SDK's own server and trusted `labels` tuple directly so even
    # instance-attribute monkey-patching inside load_model() (e.g. `self.serve = ...` or
    # `self.labels = ...`) cannot alter production /inference behavior.
    def _prod_infer(payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        image_b64 = payload.get("image_base64")
        if not isinstance(image_b64, str) or not image_b64.strip():
            raise ValueError("request body must contain a non-empty 'image_base64' string")
        pixels = decode_png_b64_uint16(image_b64)
        raw = model.predict(pixels)
        preds = validate_predictions(model.map_to_labels(raw), labels, decimals=decimals)
        return {"predictions": preds, "labels": list(labels)}

    server = create_inference_http_server(
        infer_fn=_prod_infer,
        labels=labels,
        host=args.host,
        port=int(args.port),
        auth_token=auth_token,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="radiant-sdk", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"radiant-sdk {SDK_VERSION}")
    p.add_argument("--miner-env", help="miner settings file (default ./miner.env)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("prepare", help="clean solution directory -> deterministic solution.zip (or --from <sha256> to fork)")
    sp.add_argument("src", nargs="?", default=None)
    sp.add_argument("--out", default=None)
    sp.add_argument("--from", dest="from_sha256", default=None,
                    help="fork a revealed submission sha256 into --out with pre-filled .env.template")
    sp.add_argument("--campaign", default=None, help="campaign id (required with --from)")
    sp.add_argument("--api-url", default=None, help=f"default: RADIANT_API_URL or {DEFAULT_API_URL} (used with --from)")
    sp.add_argument("--force", action="store_true", help="overwrite non-empty --out when forking")
    sp.set_defaults(fn=cmd_prepare)

    sp = sub.add_parser("lock", help="requirements.in -> hash-locked requirements.lock for the sandbox")
    sp.add_argument("requirements", nargs="?", default="requirements.in")
    sp.add_argument("--out", default="requirements.lock")
    sp.set_defaults(fn=cmd_lock)

    for name, fn, helptext in (("validate", cmd_validate, "run the validator's checks and an offline Modal (or --local) self-test"),
                               ("submit", cmd_submit, "upload, pay and commit (needs a fresh receipt, or --skip-modal-validate)")):
        sp = sub.add_parser(name, help=helptext)
        sp.add_argument("zip")
        sp.add_argument("--campaign", required=True)
        sp.add_argument("--api-url", default=None, help=f"default: RADIANT_API_URL or {DEFAULT_API_URL}")
        sp.add_argument("--manifest", help="a saved GET /v1/campaigns/{id} response, instead of the API")
        if name == "submit":
            sp.add_argument("--network", help="default: RADIANT_NETWORK from miner.env (test)")
            sp.add_argument("--netuid", help="default: RADIANT_NETUID from miner.env (706)")
            sp.add_argument("--wallet-name", help="default: WALLET_NAME from miner.env")
            sp.add_argument("--wallet-hotkey", help="default: WALLET_HOTKEY from miner.env")
            sp.add_argument("--yes", action="store_true", help="pay without the confirmation prompt")
            sp.add_argument("--dry-run", action="store_true", help="check everything, send nothing")
            sp.add_argument("--max-fee-tao", help="refuse if the campaign fee is higher")
            sp.add_argument("--payment-block", type=int, help="reuse a fee already paid (after a failed commit)")
            sp.add_argument("--payment-tx", type=int)
            sp.add_argument("--wait", type=float, default=0, metavar="SECONDS",
                            help="after committing, wait this long for the validator to queue or reject it")
            sp.add_argument("--skip-modal-validate", action="store_true",
                            help="skip the Modal validation receipt requirement (still runs local static + HF checks; "
                                 "validator runs all gates g0-g9 and fee is non-refundable if any gate rejects)")
            sp.add_argument("--skip-hf", action="store_true",
                            help="with --skip-modal-validate, also skip local Hugging Face metadata check (g5)")
        if name == "validate":
            sp.add_argument("--modal-environment", default=None)
            sp.add_argument("--static-only", action="store_true", help="skip Hugging Face and Modal")
            sp.add_argument("--local", action="store_true",
                            help="run harness qualification locally without Modal (does not write a Modal receipt)")
            sp.add_argument("--weights-dir", default=None,
                            help="with --local, use a local weights directory instead of downloading from Hugging Face")
            sp.add_argument("--gpu-wait", type=float, default=900.0,
                            help="seconds to wait for Modal GPU capacity before giving up (default 900)")
        sp.set_defaults(fn=fn)

    sp = sub.add_parser("status", help="submission state, gate log, and round scores")
    sp.add_argument("sha256")
    sp.add_argument("--api-url", default=None, help=f"default: RADIANT_API_URL or {DEFAULT_API_URL}")
    sp.set_defaults(fn=cmd_status)

    sp = sub.add_parser("rounds", help="monitor campaign rounds and inspect per-round scorecards")
    sp.add_argument("--campaign", default=None, help="campaign id (required for listing rounds or --round latest)")
    sp.add_argument("--round", default=None, help="'latest' or numeric round id to show full scorecard")
    sp.add_argument("--limit", type=int, default=20, help="number of recent rounds to list (default 20)")
    sp.add_argument("--api-url", default=None, help=f"default: RADIANT_API_URL or {DEFAULT_API_URL}")
    sp.add_argument("--json", action="store_true", help="print raw JSON instead of formatted tables")
    sp.set_defaults(fn=cmd_rounds)

    sp = sub.add_parser("serve", help="serve a ChestXRayClassifier solution over HTTP (/health, /inference)")
    sp.add_argument("solution", help="solution directory containing model.py")
    sp.add_argument("--weights", required=True, help="directory containing safetensors weights")
    sp.add_argument("--labels", default=None, help="comma-separated label list (or omit and pass --campaign)")
    sp.add_argument("--campaign", default=None, help="campaign id to load labels and prediction_decimals from")
    sp.add_argument("--manifest", default=None, help="saved GET /v1/campaigns/{id} response (used with --campaign)")
    sp.add_argument("--api-url", default=None, help=f"default: RADIANT_API_URL or {DEFAULT_API_URL}")
    sp.add_argument("--host", default="127.0.0.1", help="bind host (default 127.0.0.1; non-loopback requires --auth-token or RADIANT_INFERENCE_TOKEN)")
    sp.add_argument("--port", type=int, default=8000, help="bind port (default 8000)")
    sp.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="device passed to load_model")
    sp.add_argument("--decimals", type=int, default=3, help="prediction rounding decimals (default 3)")
    sp.add_argument("--auth-token", default=None, help="optional Bearer token (default: RADIANT_INFERENCE_TOKEN env)")
    sp.set_defaults(fn=cmd_serve)

    args = p.parse_args(argv)
    _miner_env(args.miner_env)
    try:
        return args.fn(args)
    except R.SolutionRejected as exc:
        print(json.dumps({"status": "rejected", "reason_code": exc.code, "detail": exc.detail}, indent=2))
        print(f"radiant-sdk: rejected: {exc.code}: {exc.detail}", file=sys.stderr)
        return 1
    except R.InfraUnavailable as exc:
        print(json.dumps({"status": "infra_unavailable", "reason_code": exc.code, "detail": exc.detail}, indent=2))
        print(f"radiant-sdk: not your solution's fault: {exc.detail}", file=sys.stderr)
        return 4
    except ValueError as exc:
        print(f"radiant-sdk: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
