"""XCOMPS-NL: zero-shot conceptual-property minimal pairs.

Each pair shares a property ("absorbeert zweet") and differs in the concept ("een sok" vs
"een kous"). Two scoring methods are computed from the same forward pass:

1. conditional (as in COMPS, Misra et al., 2023): the summed log-prob of the property tokens
   (incl. the final ".") given the concept phrase (incl. its article, if any) as prefix:

       log P("absorbeert zweet." | "een sok")  >  log P("absorbeert zweet." | "een kous")

   The property is identical within a pair, so no length normalisation is needed.

2. mean_sentence: the mean per-token log-prob of the whole sentence (concept + property):

       mean_t log P(w_t | w_<t) over "een sok absorbeert zweet."  >  same for "een kous ..."

   Averaging corrects for concepts that are split into different numbers of tokens.

Accuracy = fraction of pairs where the acceptable sentence wins under the given method.

To score the first word of a sentence, a BOS token is prepended when the tokenizer doesn't add
one itself (`prepend_bos=True`, default; for GPT-2 style models that is <|endoftext|>). Without
a BOS token the first token can't be predicted and is left out of the sentence mean.

Dataset versions (`version` kwarg; a single name or a list, e.g. `version: [deduped, kids]`
runs the task once per version in the same eval):
- "deduped":           data/deduped_NL_xcomps.csv (cleaned)
- "deduped_v30112026": data/deduped_NL_xcomps_V30112026.xlsx (cleaned, version of 30-11-2026)
- "kids":              data/kids_NL_xcomps.csv   (cleaned, child-relevant concepts)
- "original":          raw GitHub JSON (LinyangHe/XCOMPS). Some rows there are malformed
                       (missing final ".", or the concept missing from the sentence); sentences
                       are rebuilt as "<prefix> <property>." and rows with an empty concept
                       prefix are skipped (reported as n_skipped).

Results land in tasks/xcomps_nl_<version>/. With `save_per_sample: true`, a per_sample.csv with
the scores of both methods per pair is written next to results.json.
"""

import json
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import torch

_ORIGINAL_URL = "https://raw.githubusercontent.com/LinyangHe/XCOMPS/main/data/comps_nl.json"
_HERE = Path(__file__).resolve()
_DATA_DIR = _HERE.parent / "data"  # data/ next to this file, independent of the working directory
_VERSION_FILES = {
    "deduped_v30112026": "deduped_NL_xcomps_V30112026.xlsx",
    "kids": "kids_NL_xcomps.csv",
}
VERSIONS = (*_VERSION_FILES, "original")
METHODS = ("conditional", "mean_sentence")


def _check_version(version) -> str:
    if version not in VERSIONS:
        raise ValueError(f"xcomps_nl needs `version` set to one of {VERSIONS} in the eval yaml, got {version!r}")
    return version


def xcomps_expand_kwargs(task_kwargs: dict) -> list[dict]:
    """Split `version: [a, b, ...]` into one kwargs dict per version (a single string -> one)."""
    versions = task_kwargs.get("version")
    if isinstance(versions, (list, tuple)):
        if not versions:
            raise ValueError("xcomps_nl `version` list is empty")
        return [{**task_kwargs, "version": _check_version(v)} for v in dict.fromkeys(versions)]
    return [{**task_kwargs, "version": _check_version(versions)}]


def xcomps_output_name(task_kwargs: dict) -> str:
    """Output folder / results key for the task runner: xcomps_nl_<version>."""
    return f"xcomps_nl_{_check_version(task_kwargs.get('version'))}"


def _split_prefix(sentence: str, prop: str) -> str | None:
    """Return the concept prefix (everything before the property), or None if the sentence
    doesn't end in the property or has no concept before it."""
    body = sentence.strip()
    if body.endswith("."):
        body = body[:-1].rstrip()
    if not body.lower().endswith(prop.lower()):
        return None
    prefix = body[: len(body) - len(prop)].rstrip()
    return prefix or None


def _load_raw_rows(version: str) -> list[dict]:
    if version == "original":
        with urllib.request.urlopen(_ORIGINAL_URL) as response:
            data = json.load(response)
        return [{"id": key, **row} for key, row in data.items()]
    path = _DATA_DIR / _VERSION_FILES[version]
    df = pd.read_excel(path, index_col=0) if path.suffix == ".xlsx" else pd.read_csv(path, index_col=0)
    return [{"id": idx, **row} for idx, row in df.to_dict(orient="index").items()]


def load_xcomps_nl(version: str) -> tuple[list[dict], int]:
    """Returns (pairs, n_skipped). Each pair has prefix_acceptable, prefix_unacceptable and
    stimulus (" <property>.") plus metadata columns."""
    pairs, n_skipped = [], 0
    for row in _load_raw_rows(_check_version(version)):
        prop = str(row["property"]).strip()
        prefix_a = _split_prefix(row["acceptable_sent"], prop)
        prefix_b = _split_prefix(row["unacceptable_sent"], prop)
        if prefix_a is None or prefix_b is None:
            n_skipped += 1
            continue
        pairs.append(
            {
                "id": row["id"],
                "property": prop,
                "acceptable_concept": row.get("acceptable_concept"),
                "unacceptable_concept": row.get("unacceptable_concept"),
                "negative_sample_type": row.get("negative_sample_type"),
                "prefix_acceptable": prefix_a,
                "prefix_unacceptable": prefix_b,
                "stimulus": f" {prop}.",
            }
        )
    return pairs, n_skipped


# --------------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------------


def _spans_from_offsets(tokenizer, text: str):
    """Fast tokenizers: character spans straight from the offset mapping."""
    enc = tokenizer(text, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    spans = [tuple(o) if o[1] > o[0] else None for o in enc["offset_mapping"]]  # specials: (0, 0)
    return ids, spans


def _spans_from_decoding(tokenizer, text: str, special: set[int]):
    """Slow / custom tokenizers: a token's span ends where decoding ids[:k] ends. Returns None
    if decoding doesn't reproduce the text (then the prefix and stimulus are encoded apart)."""
    try:
        ids = list(tokenizer(text)["input_ids"])
        dec = lambda k: tokenizer.decode(ids[:k], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        full = dec(len(ids))
    except Exception:
        return None
    if not isinstance(full, str) or full.strip() != text.strip():
        return None
    shift = (len(full) - len(full.lstrip())) - (len(text) - len(text.lstrip()))
    spans, prev = [], 0
    for k, tid in enumerate(ids, 1):
        if tid in special:
            spans.append(None)
            continue
        end = max(len(dec(k)) - shift, prev)  # a partial UTF-8 byte may add no characters
        spans.append((prev, end))
        prev = end
    return ids, spans


def _spans_from_separate(tokenizer, prefix: str, stimulus: str, special: set[int]):
    """Last resort: encode prefix and stimulus separately and concatenate (as minicons does)."""
    ids_p = list(tokenizer(prefix)["input_ids"])
    while ids_p and ids_p[-1] in special:  # drop trailing </s>, [SEP], ...
        ids_p.pop()
    ids_s = [t for t in tokenizer(stimulus, add_special_tokens=False)["input_ids"] if t not in special]
    b, n = len(prefix), len(prefix) + len(stimulus)
    spans = [None if t in special else (0, b) for t in ids_p] + [(b, n)] * len(ids_s)
    return ids_p + ids_s, spans


def _rewrites_input(tokenizer) -> bool:
    """True for (custom) tokenizers that override __call__, e.g. to segment or normalise the text
    first (ParadigmFinder: "absorbeert" -> "absorb eert"). Their offsets and decoded text refer
    to the rewritten string, not to ours, so they can't be used to find the property tokens."""
    from transformers import PreTrainedTokenizerBase

    return type(tokenizer).__call__ is not PreTrainedTokenizerBase.__call__


def _locate_stimulus(text: str, boundary: int, ids, spans, prepend_bos: bool, bos) -> tuple[list, list[int], list[int]]:
    """(ids, content token indices, stimulus token indices). Raises ValueError if the stimulus
    tokens can't be separated cleanly from the prefix tokens."""
    if prepend_bos and bos is not None and (not ids or ids[0] != bos):
        ids, spans = [bos] + ids, [None] + spans
    content = [t for t, sp in enumerate(spans) if sp is not None]
    stim = [t for t in content if spans[t][1] > boundary]
    if not stim:
        raise ValueError(f"No property tokens found in {text!r}")
    s0 = spans[stim[0]][0]
    if s0 < boundary and text[s0:boundary].strip():
        raise ValueError(f"Token straddles the concept/property boundary in {text!r}")
    if stim[0] == 0:
        raise ValueError(f"No context token before the property in {text!r}")
    return ids, content, stim


def _encode(tokenizer, prefix: str, stimulus: str, prepend_bos: bool) -> dict:
    """Token ids of prefix + stimulus, the indices of real (non-special) tokens and of the
    stimulus tokens, and which alignment method was used.

    Preferred: tokenize the full sentence and find the stimulus tokens via character offsets
    (fast tokenizers) or incremental decoding (other tokenizers). If that isn't possible for the
    tokenizer, or for this sentence a token straddles the concept/property boundary, the prefix
    and stimulus are tokenized separately and concatenated ("separate", as minicons does)."""
    text, boundary = prefix + stimulus, len(prefix)
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    bos = tokenizer.bos_token_id

    found, method = None, None
    if not _rewrites_input(tokenizer):
        if getattr(tokenizer, "is_fast", False):
            found, method = _spans_from_offsets(tokenizer, text), "offsets"
        else:
            found, method = _spans_from_decoding(tokenizer, text, special), "decode"
    if found is not None:
        try:
            ids, content, stim = _locate_stimulus(text, boundary, *found, prepend_bos, bos)
            return {"ids": ids, "content": content, "stim": stim, "alignment": method}
        except ValueError:
            pass  # fall back to separate tokenization for this sentence

    found = _spans_from_separate(tokenizer, prefix, stimulus, special)
    ids, content, stim = _locate_stimulus(text, boundary, *found, prepend_bos, bos)
    return {"ids": ids, "content": content, "stim": stim, "alignment": "separate"}


def _logits(model, input_ids, attention_mask):
    """Logits from HF-style or custom models (ModelOutput, tuple, or a bare tensor)."""
    try:
        out = model(input_ids=input_ids, attention_mask=attention_mask)
    except TypeError:  # custom models without an attention_mask argument; right padding is
        out = model(input_ids=input_ids)  # harmless for causal models anyway
    if hasattr(out, "logits"):
        return out.logits
    return out[0] if isinstance(out, (tuple, list)) else out


@torch.no_grad()
def _token_logprobs(model, batch_ids: list[list[int]], pad_id: int, device) -> list[torch.Tensor]:
    """For each sequence, a tensor whose entry t-1 is log P(token t | tokens < t)."""
    max_len = max(len(ids) for ids in batch_ids)
    input_ids = torch.full((len(batch_ids), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for i, ids in enumerate(batch_ids):  # right padding: positions of real tokens are unchanged
        input_ids[i, : len(ids)] = torch.tensor(ids)
        attention_mask[i, : len(ids)] = 1
    input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)

    logits = _logits(model, input_ids, attention_mask)[:, :-1, :].float()
    targets = input_ids[:, 1:]
    token_lp = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)
    token_lp = token_lp.cpu()
    return [token_lp[i, : len(ids) - 1] for i, ids in enumerate(batch_ids)]


def _score(enc: dict, token_lp: torch.Tensor) -> dict:
    """Both scores for one sentence. Token 0 has no prediction, so it can't be scored."""
    scored = [t for t in enc["content"] if t > 0]
    sent_lp = token_lp[[t - 1 for t in scored]]
    return {
        "logp_cond": token_lp[[t - 1 for t in enc["stim"]]].sum().item(),
        "n_property_tokens": len(enc["stim"]),
        "logp_sent": sent_lp.sum().item(),
        "mean_logp_sent": sent_lp.mean().item(),
        "n_sent_tokens": len(scored),
        "alignment": enc["alignment"],
    }


def score_sentences(
    model, tokenizer, items: list[tuple[str, str]], device, *, batch_size: int = 32, prepend_bos: bool = True
) -> list[dict]:
    """Score (prefix, stimulus) items; returns one dict per item with logp_cond (summed
    log P(stimulus | prefix)), logp_sent / mean_logp_sent (summed / mean log-prob of the whole
    sentence prefix + stimulus) and token counts. Each text is tokenized as a whole, so the
    tokenizer sees natural word boundaries; stimulus tokens are located via character offsets
    (fast tokenizers) or incremental decoding (other tokenizers). If decoding doesn't reproduce
    the text, prefix and stimulus are tokenized separately. `alignment` says which was used."""
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    pad_id = int(pad_id) if not isinstance(pad_id, list) else int(pad_id[0])

    encoded = [_encode(tokenizer, prefix, stimulus, prepend_bos) for prefix, stimulus in items]
    order = sorted(range(len(items)), key=lambda i: len(encoded[i]["ids"]))  # less padding per batch
    results: list[dict | None] = [None] * len(items)
    for b in range(0, len(order), batch_size):
        idx = order[b : b + batch_size]
        lps = _token_logprobs(model, [encoded[i]["ids"] for i in idx], pad_id, device)
        for i, lp in zip(idx, lps):
            results[i] = _score(encoded[i], lp)
    return results


def conditional_logprob(model, tokenizer, prefix: str, stimulus: str, device) -> tuple[float, int]:
    """Summed log P(stimulus | prefix) for a single item. Returns (logprob, n stimulus tokens)."""
    r = score_sentences(model, tokenizer, [(prefix, stimulus)], device, batch_size=1)[0]
    return r["logp_cond"], r["n_property_tokens"]


# --------------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------------


def evaluate_xcomps_nl(
    model,
    tokenizer,
    device,
    output_dir: str,
    *,
    version: str,
    model_name: str = "model",
    save_per_sample: bool = False,
    batch_size: int = 32,
    prepend_bos: bool = True,
    limit: int | None = None,
) -> dict:
    pairs, n_skipped = load_xcomps_nl(version)
    if limit is not None:
        pairs = pairs[:limit]

    items = [(p[f"prefix_{side}"], p["stimulus"]) for p in pairs for side in ("acceptable", "unacceptable")]
    scores = score_sentences(model, tokenizer, items, device, batch_size=batch_size, prepend_bos=prepend_bos)

    rows = []
    for k, pair in enumerate(pairs):
        a, b = scores[2 * k], scores[2 * k + 1]
        rows.append(
            {
                **pair,
                "logp_cond_acceptable": a["logp_cond"],
                "logp_cond_unacceptable": b["logp_cond"],
                "n_property_tokens": a["n_property_tokens"],
                "correct_conditional": int(a["logp_cond"] > b["logp_cond"]),
                "logp_sent_acceptable": a["logp_sent"],
                "logp_sent_unacceptable": b["logp_sent"],
                "mean_logp_sent_acceptable": a["mean_logp_sent"],
                "mean_logp_sent_unacceptable": b["mean_logp_sent"],
                "n_sent_tokens_acceptable": a["n_sent_tokens"],
                "n_sent_tokens_unacceptable": b["n_sent_tokens"],
                "correct_mean_sentence": int(a["mean_logp_sent"] > b["mean_logp_sent"]),
                "alignment": a["alignment"] if a["alignment"] == b["alignment"] else f'{a["alignment"]}/{b["alignment"]}',
            }
        )

    n_examples = len(rows)
    result = {"version": version, "n_examples": n_examples, "n_skipped": n_skipped, "prepend_bos": prepend_bos}
    for method in METHODS:
        n_correct = sum(r[f"correct_{method}"] for r in rows)
        result[f"accuracy_{method}"] = n_correct / n_examples if n_examples else float("nan")
        result[f"n_correct_{method}"] = n_correct
    result["accuracy"] = result["accuracy_conditional"]  # backwards compatible headline number
    result["alignment_counts"] = dict(Counter(r["alignment"] for r in rows))

    by_type = defaultdict(list)
    for r in rows:
        by_type[r["negative_sample_type"]].append(r)
    for neg_type, group in sorted(by_type.items(), key=lambda kv: str(kv[0])):
        result[f"n_examples_{neg_type}"] = len(group)
        for method in METHODS:
            result[f"accuracy_{method}_{neg_type}"] = sum(r[f"correct_{method}"] for r in group) / len(group)

    if save_per_sample:
        df = pd.DataFrame(rows)
        df.insert(0, "model", model_name)
        df.to_csv(Path(output_dir) / "per_sample.csv", index=False)

    return result
