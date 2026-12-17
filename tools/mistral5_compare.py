"""Compare teacher-forced reference logits (.npy) with Basalt's --diag-serial-prompt --diag-logits rows."""
import argparse
import json

import numpy as np


def compare(reference, candidate):
    if reference.ndim != 2 or not reference.size or reference.shape != candidate.shape:
        raise ValueError(f"expected matching nonempty row matrices: {reference.shape}, {candidate.shape}")
    matches, divergences, mismatches = 0, [], []
    for row, (a, b) in enumerate(zip(reference, candidate)):
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"non-finite logits in row {row}")
        x, y = int(a.argmax()), int(b.argmax())
        if x == y:
            matches += 1
        else:
            mismatches.append(dict(row=row, expected=x, got=y, reference_margin=float(a[x] - a[y])))
        p, q = (r.astype(np.float64) - r.max() for r in (a, b))
        p -= np.log(np.exp(p).sum())
        q -= np.log(np.exp(q).sum())
        divergences.append(float((np.exp(p) * (p - q)).sum()))
    return dict(rows=len(reference), top1_matches=matches, mean_kl=float(np.mean(divergences)),
                max_kl=max(divergences), mismatches=mismatches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--max-mean-kl", type=float)
    args = parser.parse_args()
    ref = np.load(args.reference, mmap_mode="r", allow_pickle=False)
    got = np.memmap(args.candidate, mode="r", dtype="<f4").reshape(-1, ref.shape[-1])
    result = compare(ref, got)
    print(json.dumps(result))
    if result["mismatches"] or (args.max_mean_kl is not None and result["mean_kl"] > args.max_mean_kl):
        raise SystemExit(1)
