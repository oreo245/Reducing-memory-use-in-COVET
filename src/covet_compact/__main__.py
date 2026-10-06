"""Build and save compact factors from one AnnData file."""

import argparse
from .compat import compute_covet_compact


def main():
    ap = argparse.ArgumentParser(
        description="Exact compact COVET from a complete AnnData input"
    )
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--genes", type=int, default=64)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--batch-key", default="batch")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    ap.add_argument(
        "--log-transform", action=argparse.BooleanOptionalAction, required=True
    )
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = ap.parse_args()
    import anndata as ad

    data = ad.read_h5ad(args.input)
    model = compute_covet_compact(
        data,
        k=args.k,
        g=args.genes,
        batch_key=args.batch_key,
        batch_size=args.batch_size,
        dtype=args.dtype,
        log_transform=args.log_transform,
        device=args.device,
    )
    model.save(args.output)
    print(f"Saved {model.factors.shape}, alpha={model.alpha:.12g}")


if __name__ == "__main__":
    main()
