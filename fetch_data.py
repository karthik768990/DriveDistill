"""Step 0: download ONLY what we need from the 38 GB BDD100K-MOT zip hosted on Hugging Face
(epiphanicc/bdd100k -> bdd100kmot_vehicle.zip) using HTTP byte-range requests.

Takes the first 100 sequences (sorted by name) of the official 'val' split; for each one it fetches
frames 1..N (N = last sample frame + 1) and gt/gt.txt.   ~2 GB total, resumable.

usage: python fetch_data.py [--out raw/bdd100k] [--workers 16]
"""
import argparse
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import truststore

truststore.inject_into_ssl()      # campus/corporate TLS interception: trust the Windows certificate store
from remotezip import RemoteZip   # noqa: E402

import config as C  # noqa: E402

URL = "https://huggingface.co/datasets/epiphanicc/bdd100k/resolve/main/bdd100kmot_vehicle.zip"
PREFIX = "bdd100kmot_vehicle/images/val/"


def fetch_member(sess, info, dest):
    if dest.exists() and dest.stat().st_size == info.file_size:
        return
    end = info.header_offset + 30 + 1024 + info.compress_size
    r = sess.get(URL, headers={"Range": f"bytes={info.header_offset}-{end}"}, timeout=120)
    r.raise_for_status()
    b = r.content
    nlen, elen = struct.unpack("<HH", b[26:30])
    data = b[30 + nlen + elen: 30 + nlen + elen + info.compress_size]
    if info.compress_type == 8:
        data = zlib.decompress(data, -15)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.ROOT / "raw" / "bdd100k"))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    out = Path(args.out)
    last = max(C.SAMPLE_LABEL_IDX) + 1   # number of frames needed per sequence

    print("reading remote zip directory (one-off, ~1 min)...")
    with RemoteZip(URL) as z:
        infos = {i.filename: i for i in z.infolist() if i.filename.startswith(PREFIX)}
    seqs = sorted({n[len(PREFIX):].split("/")[0] for n in infos if n.count("/") >= 5})
    print(f"{len(seqs)} val sequences available, using first {C.NUM_VIDEOS}")
    seqs = seqs[:C.NUM_VIDEOS]

    jobs = []
    for s in seqs:
        jobs.append((infos[f"{PREFIX}{s}/gt/gt.txt"], out / s / "gt" / "gt.txt"))
        for i in range(1, last + 1):
            n = f"{PREFIX}{s}/img1/{s}-{i:07d}.jpg"
            if n in infos:
                jobs.append((infos[n], out / s / "img1" / f"{s}-{i:07d}.jpg"))
    print(f"{len(jobs)} files to fetch -> {out}")

    sess = requests.Session()
    sess.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=args.workers * 2, max_retries=5))
    done = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for _ in ex.map(lambda j: fetch_member(sess, *j), jobs):
            done += 1
            if done % 500 == 0:
                print(f"  {done}/{len(jobs)}", flush=True)
    print("done.")


if __name__ == "__main__":
    main()
