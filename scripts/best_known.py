#!/usr/bin/env python3
"""The best-known record — the monotone frontier, generated from receipts.

`PROMPT_FORWARD.md` is a monotone loop: the unit of progress is beating the best-known
value on a published axis, not "the card is green" and not "we beat the 1-gram" (that
crossing is milestone M1 — a floor). This script is the record. It reads the CURRENT
receipts, compares each published metric to the stored record, and:

    python3 scripts/best_known.py            # report (read-only)
    python3 scripts/best_known.py --update   # promote any improvement into the record

Rules enforced here, not narrated:
  * a value may enter the record ONLY from a receipt whose `_meta.behavior_hash` matches the
    current tree (a stale receipt cannot set a record);
  * a record is only ever IMPROVED (strictly better, in the metric's own direction);
  * M1 stays in the record forever; new milestones are appended, never substituted;
  * the file records the receipt, the value, and the date that set each record.

The gate definitions stay where they are (`b_spec.py`); this file is a frontier ledger,
never a gate, and nothing in the card's verdicts reads it.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "docs" / "report_cards" / "experiments"
RECORD = EXPERIMENTS / "best_known.json"

sys.path.insert(0, str(ROOT / "scripts"))

#: principle-ok: below this many scored rows a per-class estimate is noise, not a record.
MIN_CLASS_ROWS = 8


def _load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _current_hash() -> str | None:
    try:
        import report_card as RC

        return RC.behavior_hash()
    except Exception:  # noqa: BLE001 - the record must not crash the loop
        return None


def _fresh(rc: dict | None, current: str | None) -> bool:
    if not isinstance(rc, dict) or current is None:
        return False
    return (rc.get("_meta") or {}).get("behavior_hash") == current


def _width_tag(b: dict) -> str:
    """DEC-685: the metric KEY carries the served-object width, so a 179-dim object and a
    200-dim one are different records, never one comparison."""
    import re as _re

    m = _re.search(r"\((\d+) dims\)", str(b.get("served_object") or ""))
    return f"[d{int(m.group(1))}]" if m else ""


def _served_block(receipt_name: str, prefix: str, current: str | None) -> list[dict]:
    """The served object + margin + per-class (same frozen protocol as the record)."""
    out: list[dict] = []
    ew = _load(EXPERIMENTS / receipt_name)
    if not _fresh(ew, current):
        return out
    b = ew.get("encoder_win") or {}
    nll_enc, nll_base = b.get("nll_enc"), b.get("nll_base")
    if not (isinstance(nll_enc, (int, float)) and isinstance(nll_base, (int, float))):
        return out
    k = _width_tag(b)
    out.append(
        {
            "metric": f"{prefix}.next_event.nll_enc{k}",
            "value": float(nll_enc),
            "direction": "lower",
            "receipt": receipt_name,
            "detail": f"nll_base {nll_base:.6f} · n_B {b.get('n_B_rows')}",
        }
    )
    out.append(
        {
            "metric": f"{prefix}.next_event.margin_vs_1gram{k}",
            "value": float(nll_enc) - float(nll_base),
            "direction": "lower",
            "receipt": receipt_name,
            "detail": f"paired CI [{b.get('ci_lo')}, {b.get('ci_hi')}]",
        }
    )
    per_class = b.get("per_class_nll_enc") or {}
    per_n = b.get("per_class_n_B") or {}
    for cls, val in sorted(per_class.items()):
        n_b = per_n.get(cls)
        # A class with almost no rows in the scored split is not a record: a 3-row
        # estimate is noise (DEC-649). Same floor the producer uses to allow a fit.
        if n_b is not None and int(n_b) < MIN_CLASS_ROWS:
            continue
        if isinstance(val, (int, float)):
            out.append(
                {
                    "metric": f"{prefix}.next_event.nll_enc[{cls}]{k}",
                    "value": float(val),
                    "direction": "lower",
                    "receipt": receipt_name,
                    "detail": "per-class nll_enc on split B",
                }
            )
    return out


def _encoder_only_block(receipt_name: str, prefix: str, current: str | None) -> list[dict]:
    """The encoder-ONLY arm (DEC-674): the learned state alone, no hand statistics."""
    out: list[dict] = []
    eo = _load(EXPERIMENTS / receipt_name)
    if not _fresh(eo, current):
        return out
    b = eo.get("encoder_win") or {}
    nll_enc, nll_base = b.get("nll_enc"), b.get("nll_base")
    if not (isinstance(nll_enc, (int, float)) and isinstance(nll_base, (int, float))):
        return out
    out.append(
        {
            "metric": f"{prefix}.next_event.nll_enc[encoder_only]",
            "value": float(nll_enc),
            "direction": "lower",
            "receipt": receipt_name,
            "detail": "learned state only · n_B %s" % b.get("n_B_rows"),
        }
    )
    out.append(
        {
            "metric": f"{prefix}.next_event.margin_vs_1gram[encoder_only]",
            "value": float(nll_enc) - float(nll_base),
            "direction": "lower",
            "receipt": receipt_name,
            "detail": "paired CI [%s, %s]" % (b.get("ci_lo"), b.get("ci_hi")),
        }
    )
    return out


def _universal_donor_block(receipt_name: str, prefix: str, current: str | None) -> list[dict]:
    """The universal donor records — the central records (DEC-760).

    The goal is the universal donor: the encoder works on all the tasks the operator cares
    about and is better than the alternatives. The record carries the simple questions that
    rule out "good": sufficiency (U — the encoder loses nothing that matters), transfer
    (mean_E — beyond the tasks we know), robustness (coverage — honest under shift).
    """
    out: list[dict] = []
    rc = _load(EXPERIMENTS / receipt_name)
    if not _fresh(rc, current):
        return out
    if "sufficiency" in receipt_name:
        # U = worst-case oracle gap of the served object vs the full-history arm at fixed
        # capacity; higher is better (the encoder is closer to the full history).
        u = (rc.get("u") or {}).get("served_object")
        if isinstance(u, (int, float)):
            out.append(
                {
                    "metric": f"{prefix}.universal_donor.sufficiency",
                    "value": float(u),
                    "direction": "higher",
                    "receipt": receipt_name,
                    "detail": "served_object U (worst-case oracle gap, fixed capacity)",
                }
            )
    elif "transfer" in receipt_name:
        # mean_E = the mean E (the encoder's score on the 15 held-out targets); higher is better.
        mean_e = rc.get("mean_E")
        if isinstance(mean_e, (int, float)):
            out.append(
                {
                    "metric": f"{prefix}.universal_donor.transfer",
                    "value": float(mean_e),
                    "direction": "higher",
                    "receipt": receipt_name,
                    "detail": f"mean_E {mean_e:.6f} · win_share {rc.get('win_share')}",
                }
            )
    elif "robustness" in receipt_name:
        # coverage = the measured coverage of the served uncertainty interval; higher is better
        # (closer to nominal).
        coverage = (rc.get("next_time") or {}).get("coverage")
        if isinstance(coverage, (int, float)):
            out.append(
                {
                    "metric": f"{prefix}.universal_donor.robustness",
                    "value": float(coverage),
                    "direction": "higher",
                    "receipt": receipt_name,
                    "detail": f"next-time coverage {coverage:.4f} (nominal {(rc.get('next_time') or {}).get('nominal')})",
                }
            )
    return out


def _candidates(current: str | None) -> list[dict]:
    """(metric key, value, direction, receipt, detail) from the current receipts.

    direction = "lower" means a smaller value is better; "higher" the reverse.
    Only metrics with a protocol that is stable across runs are listed — a metric whose
    definition/N moves between runs is not a record, it is a different measurement.
    """
    out: list[dict] = []

    # ---- the universal donor (the central record — DEC-760) -----------------------------
    # The goal is the universal donor: the encoder works on all the tasks the operator
    # cares about and is better than the alternatives. The record carries the simple
    # questions that rule out "good": sufficiency (U — the encoder loses nothing that matters),
    # transfer (mean_E — beyond the tasks we know), robustness (coverage — honest under shift).
    out += _universal_donor_block("encoder_sufficiency_law.json", "demo_v2", current)
    out += _universal_donor_block("encoder_transfer_law.json", "demo_v2", current)
    out += _universal_donor_block("encoder_robustness_law.json", "demo_v2", current)
    # ---- the demo_v2 outcome receipt (B9.1's producer) — a baseline check, not the goal --
    out += _served_block("encoder_win.json", "demo_v2", current)
    # ---- the encoder-ONLY arm (DEC-674): the learned state alone, no hand statistics ------
    out += _encoder_only_block("encoder_win_encoder_only.json", "demo_v2", current)
    # ---- the real stream (the outcome on real data — DEC-723) ---------------------------
    # The same producer protocol, same A/B split, on the real 12.4M-event store: the
    # served bank and the encoder-only learned state are DIFFERENT surfaces from the
    # synthetic demo_v2 ones, so they get their own namespace and records.
    out += _served_block("real_gpt_win.json", "real_stream", current)
    out += _encoder_only_block("real_gpt_encoder_only_win.json", "real_stream", current)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--update", action="store_true", help="promote improvements into the record")
    a = ap.parse_args(argv)

    current = _current_hash()
    record = _load(RECORD) or {"kind": "best_known", "records": {}, "history": []}
    records: dict = record.setdefault("records", {})
    history: list = record.setdefault("history", [])

    cands = _candidates(current)
    if not cands:
        print(f"best_known: no fresh receipts (current behavior {current}); record untouched")
        return 0

    improved, held = [], []
    for c in cands:
        key, val, direction = c["metric"], c["value"], c["direction"]
        prev = records.get(key)
        better = prev is None or (
            val < float(prev["value"]) if direction == "lower" else val > float(prev["value"])
        )
        status = (
            "NEW"
            if prev is None
            else (
                "BEAT"
                if better
                else ("tie" if abs(val - float(prev["value"])) < 1e-12 else "worse")
            )
        )
        line = (
            f"  {key:46s} {val:+.6f}  "
            + (f"(record {float(prev['value']):+.6f}) " if prev else "")
            + status
        )
        if better:
            improved.append((c, status))
            print(line)
        else:
            held.append(key)
            print(line)

    if a.update and improved:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for c, status in improved:
            # DEC-745: the certified marker — the d179 records are the certified ones
            # (the certified bundle); the untagged records are the 200-dim variant,
            # which is not certifiable (DEC-685: a different artifact).
            certified = "[d179]" in c["metric"]
            records[c["metric"]] = {
                "value": c["value"],
                "direction": c["direction"],
                "receipt": c["receipt"],
                "detail": c["detail"],
                "behavior_hash": current,
                "set_at": now,
                "milestone": status,
                "certified": certified,
            }
            history.append(
                {
                    "metric": c["metric"],
                    "value": c["value"],
                    "receipt": c["receipt"],
                    "behavior_hash": current,
                    "set_at": now,
                }
            )
        RECORD.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        print(f"\nbest_known: {len(improved)} record(s) improved -> {RECORD.relative_to(ROOT)}")
    elif improved:
        print(f"\nbest_known: {len(improved)} improvement(s) available — run --update to record")
    else:
        print(
            f"\nbest_known: no improvement on {len(held)} metric(s) — this run reproduced the record"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
