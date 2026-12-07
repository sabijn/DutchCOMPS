"""Evaluate the BabyLM 2026 multilingual-track models (+ Llama 3.1 8B) on XCOMPS-NL.

Both scoring methods from xcomps_nl.py are computed in one pass: `conditional`
(log P(property | concept)) and `mean_sentence` (mean per-token log-prob of the full sentence).

The model list below is a frozen copy of the multilingual table of the BabyLM 2026 leaderboard
(https://huggingface.co/spaces/BabyLM-community/babylm-leaderboard-2026, fetched 2026-12-04),
restricted to rows with an XCOMPS (nl) score and a known HF repo (44 rows). Rows that point to the
same repo + revision are evaluated once (39 unique). Two repos were not found on the Hub at that
time and are left out (see MISSING). Leaderboard scores are kept so they can be compared with ours.

Usage (on the cluster)
----------------------
    # all models, both dataset versions, one after another
    python run_babylm2026.py --versions deduped_v30112026 kids --trust-remote-code

    # split over a SLURM array (e.g. #SBATCH --array=0-7): every task takes every 8th model
    python run_babylm2026.py --shard $SLURM_ARRAY_TASK_ID --num-shards 8 --trust-remote-code

    # free disk space: remove each model from the HF cache once it has been evaluated
    python run_babylm2026.py --trust-remote-code --delete-after

    # list the models (with their index), run a subset, or rebuild the summaries
    python run_babylm2026.py --list
    python run_babylm2026.py --only Qwenfant llama --trust-remote-code
    python run_babylm2026.py --summarize-only

Notes
-----
- --trust-remote-code is needed for the models that ship their own modeling / tokenizer code
  (Hawk / MorPiece, ParadigmFinder, GPT-BERT, URCHIN, armor-dp). It runs Python code from
  those repos on your machine.
- meta-llama/Llama-3.1-8B is gated: accept the license on its HF page and log in on the cluster
  (`huggingface-cli login` or HF_TOKEN). It runs in bfloat16 (~16 GB of GPU memory).
- Point HF_HOME (or --cache-dir) to a scratch disk with enough space for the downloads.

Output (same layout as run_xcomps.py)
-------------------------------------
    <output-dir>/<model_slug>/xcomps_nl_<version>/{results.json, per_sample.csv}
    <output-dir>/<model_slug>/error.txt        traceback if loading or evaluating failed
    <output-dir>/summary.csv                   one row per (model, version), both methods
    <output-dir>/summary_by_type.csv           accuracy per negative_sample_type
    <output-dir>/summary_babylm2026.csv        summary.csv + leaderboard names / XCOMPS (nl) score
    <output-dir>/failures.csv                  models that failed, with the error
Finished (model, version) runs are skipped unless --overwrite is given, so a failed or interrupted
job can simply be restarted.
"""

import argparse
import contextlib
import gc
import sys
import json
import shutil
import time
import traceback
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_xcomps import DTYPES, model_slug, pick_device, write_summaries
from xcomps_nl import METHODS, VERSIONS, evaluate_xcomps_nl, xcomps_output_name

# (HF repo, revision, leaderboard eval names, leaderboard XCOMPS (nl) scores, dtype or None = --dtype)
MODELS = [
    # ("leukas/Qwenfant-0.4B", "main", ["Qwenfant-0.4B"], [55.21], None),
    # ("leukas/Qwenfant-0.1B", "main", ["Qwenfant-0.1B"], [54.28], None),
    # ("1ghub/babylm-2026-mtl-bigckpt", "main", ["babylm-2026-mtl-bigckpt"], [55.29], None),
    # ("1ghub/babylm-2026-mtl-stage2", "main", ["babylm-2026-mtl-stage2"], [55.97], None),
    # ("1ghub/babylm-2026-mtl-candDmtpcurr", "main", ["babylm-2026-mtl-candDmtpcurr"], [54.59], None),
    # ("NeTSlab/gpt2_parfind_en_nl_zh_equal", "main", ["NeTSlab_gpt2_parfind_en_nl_zh_equal"], [54.26], None),
    # ("drooryck/babylm-macaroni", "main", ["babylm-macaroni-curriculum-", "babylm-macaroni-curriculum"], [52.4, 52.4], None),
    # ("exusiaiw/emnlp-babylm-2026-v2", "main", ["emnlp-babylm-2026-v2"], [53.71], None),
    # ("jinx2321/qwen3-babylm2026-multilingual", "main", ["qwen-mixed-dutch60"], [53.33], None),
    # ("zondaxyz/babyconceptLM-multi", "12d023b28c3007693e890c1a9d6030922e80f5be", ["babyconceptLM-multi"], [50.93], None),
    # ("NeTSlab/hawk_switch_mopbf_en_nl_zh_equal", "main", ["NeTS-lab_hawkS_MoPb_en_nl_zh_equal"], [56.32], None),
    # ("NeTSlab/hawk_mopbf_en_nl_zh_equal", "main", ["NeTS-lab_hawk_MoPb_en_nl_zh_equal"], [56.13], None),
    # ("BabyLM-community/BabyLM-2026-Baseline-GPT2-en_nld_zho_equal", "main", ["BabyLM-2026-Baseline-GPT2-en_nld_zho_equal"], [53.04], None),
    # ("knalin55/gpt2-merged", "main", ["gpt2-merged"], [50.7], None),
    # ("missUG/MissUniverse-p-cr", "main", ["MissUniverse-p-cr"], [50.12], None),
    # ("NeTSlab/hawk_film_mopbf_en_nl_zh_equal", "main", ["NeTS-lab_hawkF_MoPb_en_nl_zh_equal"], [56.5], None),
    # ("baby-curriculum-multi/Baby-Curriculum-Multi", "main", ["Baby-Curriculum-Multi-V2", "Baby-Curriculum-Multi-V1"], [51.22, 51.53], None),
    # ("missUG/MissUniverse-c-p-cr", "main", ["MissUniverse-c-p-cr"], [50.77], None),
    # ("missUG/MissUniverse-c-p", "main", ["MissUniverse-c-p"], [50.95], None),
    # ("yan-vei/huds_structural_transfer_babylm2026", "main", ["huds_structural_transfer_babylm2026"], [52.99], None),
    # ("URCHINBABY/URCHIN_BabyLM2026_Multilingual", "main", ["URCHIN_BabyLM2026_Multilingual"], [49.71], None),
    # ("NeTS-lab/babylm26_multiling_hawk_MoP16K_baseline", "main", ["NeTS-1ab_hawk_base1ine_MoP_eng_n1d_zho_equa1", "NeTS-lab_hawk_MoP_en_nl_zh_equal", "NeTS-lab_hawk_baseline_MoP_eng_nld_zho_equal"], [56.12, 56.5, 56.5], None),
    # ("NeTSlab/hawk_A_mopbf_en_nl_zh_equal", "main", ["NeTSlab-hawkA_MoPb_en_nl_zh_equal"], [55.64], None),
    # ("exusiaiw/emnlp-babylm-2026", "main", ["emnlp-babylm-2026"], [54.64], None),
    # ("liaocccccc/armor-dp-babylm-2026-d768-currdyn", "22108457f61e9c5ebb7fb24f7e8fa02a3cfd7534", ["armor-dp-d768-currdyn-100m-budget-full"], [51.34], None),
    # ("NeTS-lab/babylm26_multiling_gpt2_MoP16K_baseline", "main", ["NeTS-lab_gpt2_baseline_MoP_eng_nld_zho_equal"], [54.83], None),
    # ("Shamima/babylm-2026-multilingual-v3-quality-filter", "main", ["kowloon-3"], [51.78], None),
    # ("koki324/babylm-multilingual-gpt2-baseline", "main", ["babylm-multilingual-gpt2-baseline"], [52.07], None),
    # ("Shamima/babylm-2026-multilingual-uniform-100M-v2", "main", ["kowloon-2"], [51.26], None),
    # ("zhzh98/code-switch-eng-nld", "main", ["code-switch-eng-nld"], [53.91], None),
    ("achille-fusco/gpt2_ParFindFast_eng_nl_zho", "main", ["NeTS-lab_gpt2_ParFindFast_eng_nl_zho"], [79.16], None),
    # ("BabyLM-community/BabyLM-2026-Baseline-GPT2-en_nld_equal", "main", ["BabyLM-2026-Baseline-GPT2-en_nld_equal"], [53.87], None),
    # ("liaocccccc/armor-dp-babylm-2026-d768-currdyn", "89f1f5e14aaa46cdb6f9a42f3b6904abf781280a", ["armor-dp-d768-currdyn-100m-budget"], [51.34], None),
    # ("BabyLM-community/BabyLM-2026-Baseline-GPT2-nld_zho_equal", "main", ["BabyLM-2026-Baseline-GPT2-nld_zho_equal"], [52.68], None),
    # ("BabyLM-community/gpt2-baseline-en_nld_equal", "main", ["gpt2-baseline-en_nld_equal"], [53.87], None),
    # ("amosluna/babylm-2026-b0-seed42", "main", ["b0-seed42-zho-nld-en"], [48.57], None),
    # ("amosluna/babylm-2026-taam_v2-seed42", "main", ["taam_v2-seed42-zho-nld-en", "babylm-2026-taam_v2-seed42"], [49.29, 49.29], None),
    # # Not on the leaderboard: large reference model.
    # ("meta-llama/Llama-3.1-8B", "main", [], [], "bfloat16"),
]

# On the leaderboard, but the repo returned 404 on the Hub (private or removed) on 2026-12-04.
MISSING = [
    ("BabyLM-community/gpt2-baseline-en_nld_zho_equal", "main", ["gpt2-baseline-en_nld_zho_equal"], [52.68]),
    ("BabyLM-community/gpt2-baseline-nld_zho_equal", "main", ["gpt2-baseline-nld_zho_equal"], [52.87]),
]


def slug_for(repo: str, revision: str) -> str:
    return model_slug(repo, None if revision == "main" else revision[:12])


# Weights and other large files that aren't needed to build the tokenizer or import repo code.
_WEIGHT_PATTERNS = ["*.safetensors", "*.bin", "*.pt", "*.pth", "*.ckpt", "*.h5", "*.msgpack", "*.onnx", "*.gguf",
                    "checkpoints/*", "original/*", "_run/*", "eval_results/*"]


def download_repo_files(repo: str, revision: str, cache_dir: str | None) -> str:
    """Download everything in the repo except the weights (tokenizer files, configs, .py files)
    and return the local folder. The tokenizer is loaded from this folder: some custom tokenizers
    (e.g. ParFindFast) look for tokenizer.json / paradigms.json under the path they are given and
    fail with "Unable to load vocabulary from file" when that is a Hub id instead of a folder."""
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, revision=revision, cache_dir=cache_dir, ignore_patterns=_WEIGHT_PATTERNS)


@contextlib.contextmanager
def repo_code_on_path(files_dir: str):
    """Make a repo's own .py files importable while its model is in use.

    Some custom tokenizers import sibling files as if they were installed packages (e.g.
    `from boundary_discovery import ...` in the ParadigmFinder repos). transformers only copies
    relatively imported files, so it asks you to `pip install boundary_discovery`, which doesn't
    exist. Putting the downloaded repo folder on sys.path fixes this. Afterwards the folder and
    its modules are removed again, so files with the same name in other repos (tokenizer.py,
    modeling_hawk.py, ...) can't clash.
    """
    if not any(Path(files_dir).glob("*.py")):
        yield
        return
    sys.path.insert(0, files_dir)
    try:
        yield
    finally:
        sys.path.remove(files_dir)
        for name, mod in list(sys.modules.items()):
            if (getattr(mod, "__file__", None) or "").startswith(files_dir):
                del sys.modules[name]


def load(repo, revision, files_dir, dtype, device, cache_dir, trust_remote_code):
    # A fast tokenizer is used when there is one; otherwise xcomps_nl aligns tokens by decoding.
    tokenizer = AutoTokenizer.from_pretrained(files_dir, use_fast=True, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=revision, cache_dir=cache_dir, torch_dtype=dtype, trust_remote_code=trust_remote_code
    )
    return model.to(device).eval(), tokenizer


def delete_from_cache(repo: str, cache_dir: str | None) -> None:
    from huggingface_hub.constants import HF_HUB_CACHE

    path = Path(cache_dir or HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}"
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
        print(f"  removed {path}")


def write_babylm_summaries(output_dir: Path) -> None:
    write_summaries(output_dir)
    summary = output_dir / "summary.csv"
    if summary.exists():
        meta = pd.DataFrame(
            [
                {
                    "slug": slug_for(repo, rev),
                    "leaderboard_names": "; ".join(names),
                    "leaderboard_xcomps_nl": max(scores) if scores else None,
                }
                for repo, rev, names, scores, _ in MODELS
            ]
        )
        df = pd.read_csv(summary).merge(meta, on="slug", how="left")
        df.sort_values(["version", "accuracy_conditional"], ascending=[True, False]).to_csv(
            output_dir / "summary_babylm2026.csv", index=False
        )

    errors = sorted(output_dir.glob("*/error.txt"))
    if errors:
        rows = [{"slug": p.parent.name, "error": p.read_text().strip().splitlines()[-1]} for p in errors]
        pd.DataFrame(rows).to_csv(output_dir / "failures.csv", index=False)
    elif (output_dir / "failures.csv").exists():
        (output_dir / "failures.csv").unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--versions", nargs="+", default=["deduped_v30112026"], choices=VERSIONS)
    parser.add_argument("--output-dir", type=Path, default=Path("results/babylm2026"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1, mps")
    parser.add_argument("--dtype", default="float32", choices=DTYPES, help="for models without their own dtype in MODELS")
    parser.add_argument("--no-bos", action="store_true", help="don't prepend a BOS token if the tokenizer lacks one")
    parser.add_argument("--limit", type=int, default=None, help="only the first N pairs (for testing)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--cache-dir", default=None, help="HF cache dir (default: $HF_HOME/hub)")
    parser.add_argument("--delete-after", action="store_true", help="remove each model from the HF cache after use")
    parser.add_argument("--only", nargs="+", default=None, help="run models whose repo contains any of these strings (case-insensitive)")
    parser.add_argument("--shard", type=int, default=0, help="index of this job when splitting the models over jobs")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--list", action="store_true", help="print the models and exit")
    parser.add_argument("--summarize-only", action="store_true", help="only rebuild the summary files")
    args = parser.parse_args()

    models = MODELS
    if args.only:
        keys = [k.lower() for k in args.only]
        models = [m for m in models if any(k in m[0].lower() for k in keys)]
    models = models[args.shard :: args.num_shards]

    if args.list:
        for i, (repo, rev, names, scores, dtype) in enumerate(models):
            print(f"{i:3d}  {repo}@{rev[:12]}  {dtype or args.dtype}  leaderboard={max(scores) if scores else '-'}")
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        write_babylm_summaries(args.output_dir)
        return

    device = pick_device(args.device)
    print(f"device={device} versions={args.versions} models={len(models)} (shard {args.shard}/{args.num_shards})")

    for k, (repo, revision, names, scores, dtype_name) in enumerate(models, 1):
        slug = slug_for(repo, revision)
        model_dir = args.output_dir / slug
        out_dirs = {v: model_dir / xcomps_output_name({"version": v}) for v in args.versions}
        todo = [v for v, d in out_dirs.items() if args.overwrite or not (d / "results.json").exists()]
        if not todo:
            print(f"[{k}/{len(models)}] {repo}@{revision[:12]}: done, skipping")
            continue

        print(f"[{k}/{len(models)}] {repo}@{revision[:12]}: loading ...", flush=True)
        dtype_name = dtype_name or args.dtype
        model = tokenizer = None
        repo_code = contextlib.ExitStack()
        try:
            files_dir = download_repo_files(repo, revision, args.cache_dir)
            if args.trust_remote_code:
                repo_code.enter_context(repo_code_on_path(files_dir))
            model, tokenizer = load(
                repo, revision, files_dir, DTYPES[dtype_name], device, args.cache_dir, args.trust_remote_code
            )
            for version in todo:
                out_dir = out_dirs[version]
                out_dir.mkdir(parents=True, exist_ok=True)
                t0 = time.time()
                result = evaluate_xcomps_nl(
                    model, tokenizer, device, str(out_dir),
                    version=version, model_name=repo, save_per_sample=True,
                    batch_size=args.batch_size, prepend_bos=not args.no_bos, limit=args.limit,
                )  # fmt: skip
                result = {
                    "model": repo,
                    "revision": revision,
                    "leaderboard_names": names,
                    "leaderboard_xcomps_nl": scores,
                    "dtype": dtype_name,
                    "limit": args.limit,
                    "seconds": round(time.time() - t0, 1),
                    **result,
                }
                (out_dir / "results.json").write_text(json.dumps(result, indent=2))
                accs = "  ".join(f"{m}={result[f'accuracy_{m}']:.4f}" for m in METHODS)
                print(f"    {version}: n={result['n_examples']}  {accs}  align={result['alignment_counts']}  ({result['seconds']}s)", flush=True)
            (model_dir / "error.txt").unlink(missing_ok=True)
        except Exception:
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "error.txt").write_text(traceback.format_exc())
            print(f"    FAILED: {traceback.format_exc().strip().splitlines()[-1]}  (see {model_dir / 'error.txt'})", flush=True)
        finally:
            del model, tokenizer
            repo_code.close()
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if args.delete_after:
                delete_from_cache(repo, args.cache_dir)
            write_babylm_summaries(args.output_dir)

    print(f"summary: {args.output_dir / 'summary_babylm2026.csv'}")


if __name__ == "__main__":
    main()
