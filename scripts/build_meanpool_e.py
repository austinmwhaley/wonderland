#!/usr/bin/env python3
"""I1 (DEC-678): append a LAST+MEAN pooled sequence embedding to the served object.

Every top universal-behavioural-profile system pools the sequence BOTH ways; our served E is
the last state only. The mean over valid positions is a property of the SAME frozen forward —
no retraining — so this is a pure serving-side test of the phase hypothesis.

    python scripts/build_meanpool_e.py --src looking_glass/artifacts/cfm_v2k_vf2_bank \
        --dest /tmp/opencode/bank_meanpool

Writes a products dir whose `state_embeddings` = [source E (200 dims) || masked-mean y (256)].
Refuses if the source is missing or the encoder cannot rebuild from its blob.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

DEFAULT_SRC = ROOT / "looking_glass/artifacts/cfm_v2k_vf2_bank"
DEFAULT_DEMO = ROOT / "looking_glass/artifacts/demo_v2"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--demo", default=str(DEFAULT_DEMO))
    ap.add_argument("--dest", default="/tmp/opencode/bank_meanpool")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    src, demo, dest = Path(a.src), Path(a.demo), Path(a.dest)
    if dest.exists() and any(dest.iterdir()):
        if not a.overwrite:
            raise SystemExit(f"{dest} exists; pass --overwrite")
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("cfm_products.duckdb", "meanpool_receipt.json"):
        (dest / name).unlink(missing_ok=True)
    for pat in ("cfm_*.pt", "registry_*.json", "train.log"):
        for p in dest.glob(pat):
            p.unlink()
    shutil.copy2(src / "cfm_products.duckdb", dest / "cfm_products.duckdb")
    for p in src.glob("cfm_*.pt"):
        shutil.copy2(p, dest / p.name)
    for p in ("registry_*.json", "bank_receipt.json", "train.log"):
        for f in src.glob(p):
            shutil.copy2(f, dest / f.name)

    import duckdb

    from looking_glass.cfm_config import CFMConfig
    from looking_glass.cfm_data import _read_stream, assign_split, build_sequences
    from looking_glass.cfm_state import load_frozen_encoder
    from looking_glass.cfm_training import _collate

    regs = sorted(src.glob("registry_*.json"), key=lambda q: q.stat().st_mtime)
    if not regs:
        raise SystemExit(f"{src}: no registry — cannot identify the served encoder")
    tag = json.loads(regs[-1].read_text())["tag"]
    model, cfg = load_frozen_encoder(tag, src)
    model.eval()

    manifest = json.loads((demo / "manifest.json").read_text())
    as_of = datetime.strptime(manifest["as_of"], "%Y-%m-%d")
    df = _read_stream(
        CFMConfig(
            db=str(demo / "path_b" / "path_b_customer_event_stream.parquet"), sample_customers=None
        )
    )
    import polars as pl

    from looking_glass.stream_adapter import to_ts_expr

    df = df.filter(to_ts_expr(pl.col("event_ts")) <= as_of)
    keys = sorted(str(k) for k in df["customer_key"].unique().to_list())
    split = assign_split(keys, cfg)
    seqs = build_sequences(df, keys, cfg, split, with_anchors=False, min_events=1)
    if not seqs:
        raise SystemExit("no sequences — wrong stream or as_of")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    out: dict[str, np.ndarray] = {}
    t0 = time.perf_counter()
    bs = 32
    with torch.no_grad():
        for i in range(0, len(seqs), bs):
            chunk = seqs[i : i + bs]
            t = _collate(chunk, model.vocab, dev)
            y, _h = model.encode(t)  # (B,T,dim)
            m = (t["mask"] > 0).unsqueeze(-1).to(y.dtype)
            mean = (y * m).sum(1) / m.sum(1).clamp(min=1.0)
            for j, sq in enumerate(chunk):
                out[str(sq["customer"])] = mean[j].float().cpu().numpy()
    print(f"mean-pooled {len(out)} customers in {time.perf_counter() - t0:.1f}s", flush=True)

    con = duckdb.connect(str(dest / "cfm_products.duckdb"))
    # carry as_of_epoch + version: `resolve_served_tag` reads `version`, and dropping it
    # made the artifact unidentifiable (AttributeError on a None tag).
    rows = con.execute(
        "select customer_key, as_of_epoch, version, embedding from state_embeddings"
    ).fetchall()
    base_dim = len(rows[0][3]) if rows else 0
    mp_dim = len(next(iter(out.values())))
    upd = []
    for k, asof, ver, e in rows:
        mp = out.get(str(k))
        if mp is None:
            raise SystemExit(f"customer {k} has no mean-pooled vector")
        upd.append(
            (
                str(k),
                asof,
                ver,
                np.concatenate([np.asarray(e, float), mp.astype(float)]).astype(np.float32),
            )
        )
    con.execute("delete from state_embeddings")
    con.executemany(
        "insert into state_embeddings (customer_key, as_of_epoch, version, dim, embedding) "
        "values (?, ?, ?, ?, ?)",
        [(k, a, v, base_dim + mp_dim, e.tolist()) for k, a, v, e in upd],
    )
    con.close()

    body = {
        "kind": "meanpool_extension",
        "complete": True,
        "src": str(src),
        "tag": tag,
        "base_dim": base_dim,
        "mean_dim": mp_dim,
        "served_dim": base_dim + mp_dim,
        "rows": len(upd),
        "note": "state_embeddings = source E || masked-mean of the frozen encoder's y over valid positions (no retrain)",
        "_meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "producer": Path(__file__).name,
        },
    }
    (dest / "meanpool_receipt.json").write_text(json.dumps(body, indent=2, sort_keys=True) + "\n")
    print(f"meanpool -> {dest} ({body['served_dim']} dims, {body['rows']} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
