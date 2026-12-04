"""Run XCOMPS-NL for one or more causal LMs and save the results.

Examples
--------
    python run_xcomps.py --models GroNLP/gpt2-small-dutch
    python run_xcomps.py --models GroNLP/gpt2-small-dutch BramVanroy/fietje-2 \
        --versions deduped_v30112026 kids --batch-size 16 --dtype bfloat16
    python run_xcomps.py --models-file models.txt          # one model id / local path per line
    python run_xcomps.py --models GroNLP/gpt2-small-dutch --limit 50   # quick smoke test

Output layout (per model and dataset version):
    <output-dir>/<model_slug>/xcomps_nl_<version>/results.json
    <output-dir>/<model_slug>/xcomps_nl_<version>/per_sample.csv
and an overview of every run found in <output-dir>, rebuilt after each run:
    <output-dir>/summary.csv          one row per (model, version), both scoring methods
    <output-dir>/summary_by_type.csv  long format: model, version, method, negative_sample_type, accuracy

Already finished (model, version) runs are skipped unless --overwrite is given.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from xcomps_nl import METHODS, VERSIONS, evaluate_xcomps_nl, xcomps_output_name

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def model_slug(model: str, revision: str | None) -> str:
    slug = model.rstrip("/").replace("/", "__")
    if Path(model).exists():  # local path: last two path components are usually descriptive enough
        slug = "__".join(Path(model).resolve().parts[-2:])
    return f"{slug}@{revision}" if revision else slug


def load_model(name: str, revision: str | None, dtype: torch.dtype, device: torch.device, trust_remote_code: bool):
    # A fast tokenizer is used when there is one; otherwise xcomps_nl aligns tokens by decoding.
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, use_fast=True, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, torch_dtype=dtype, trust_remote_code=trust_remote_code
    )
    return model.to(device).eval(), tokenizer


def write_summaries(output_dir: Path) -> None:
    rows, by_type = [], []
    for path in sorted(output_dir.glob("*/xcomps_nl_*/results.json")):
        res = json.loads(path.read_text())
        meta = {
            "model": res.get("model", path.parent.parent.name),
            "revision": res.get("revision"),
            "slug": path.parent.parent.name,
            "version": res["version"],
        }
        row = {**meta, "n_examples": res["n_examples"], "n_skipped": res["n_skipped"]}
        row.update({f"accuracy_{m}": res[f"accuracy_{m}"] for m in METHODS})
        rows.append(row)
        for m in METHODS:
            prefix = f"accuracy_{m}_"
            by_type += [
                {**meta, "method": m, "negative_sample_type": k[len(prefix) :], "accuracy": v,
                 "n_examples": res.get(f"n_examples_{k[len(prefix):]}")}
                for k, v in res.items()
                if k.startswith(prefix)
            ]
    if rows:
        pd.DataFrame(rows).to_csv(output_dir / "summary.csv", index=False)
        pd.DataFrame(by_type).to_csv(output_dir / "summary_by_type.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=[], help="HF model ids or local paths")
    parser.add_argument("--models-file", type=Path, help="text file with one model per line (# = comment)")
    parser.add_argument("--revision", default=None, help="HF revision / checkpoint branch (applies to all models)")
    parser.add_argument("--versions", nargs="+", default=["deduped_v30112026"], choices=VERSIONS)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1, mps")
    parser.add_argument("--dtype", default="float32", choices=DTYPES)
    parser.add_argument("--no-bos", action="store_true", help="don't prepend a BOS token if the tokenizer lacks one")
    parser.add_argument("--limit", type=int, default=None, help="only the first N pairs (for testing)")
    parser.add_argument("--overwrite", action="store_true", help="re-run (model, version) pairs that already have results")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    models = list(args.models)
    if args.models_file:
        lines = (l.split("#")[0].strip() for l in args.models_file.read_text().splitlines())
        models += [l for l in lines if l]
    if not models:
        parser.error("give --models and/or --models-file")

    device = pick_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device} dtype={args.dtype} versions={args.versions}")

    for name in dict.fromkeys(models):
        slug = model_slug(name, args.revision)
        out_dirs = {v: args.output_dir / slug / xcomps_output_name({"version": v}) for v in args.versions}
        todo = [v for v, d in out_dirs.items() if args.overwrite or not (d / "results.json").exists()]
        if not todo:
            print(f"[{name}] all versions done, skipping (use --overwrite to re-run)")
            continue

        print(f"[{name}] loading ...")
        model, tokenizer = load_model(name, args.revision, DTYPES[args.dtype], device, args.trust_remote_code)
        for version in todo:
            out_dir = out_dirs[version]
            out_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            result = evaluate_xcomps_nl(
                model,
                tokenizer,
                device,
                str(out_dir),
                version=version,
                model_name=name,
                save_per_sample=True,
                batch_size=args.batch_size,
                prepend_bos=not args.no_bos,
                limit=args.limit,
            )
            result = {
                "model": name,
                "revision": args.revision,
                "dtype": args.dtype,
                "limit": args.limit,
                "seconds": round(time.time() - t0, 1),
                **result,
            }
            (out_dir / "results.json").write_text(json.dumps(result, indent=2))
            accs = "  ".join(f"{m}={result[f'accuracy_{m}']:.4f}" for m in METHODS)
            print(f"[{name}] {version}: n={result['n_examples']}  {accs}  ({result['seconds']}s)")
            write_summaries(args.output_dir)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()

    print(f"summary: {args.output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
