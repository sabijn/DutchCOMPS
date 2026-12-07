"""LLM annotation of the Dutch COMPS translations, next to the human annotation.

Two tasks, with the same input and instructions as the annotation app (annotation_app.py):
  translations  one request per translation (old, and new if there is one): label the MQM mistakes as a JSON list
  pairs         one request per pair: does the unacceptable concept also have the property? (yes / no)

For every request the prompt, the raw output, the log probs (with the top alternatives per token) and the parsed answer
are saved; an answer that cannot be parsed is recorded with the reason. Runs can be interrupted: finished requests are
skipped when you start again.

Examples
--------
    python llm_annotate.py --model qwen3.6:27b --dry-run                  # show example prompts, no server needed
    python llm_annotate.py --model qwen3.6:27b --limit 20                 # quick test
    python llm_annotate.py --model qwen3.6:27b                            # everything (Ollama on localhost:11434)
    python llm_annotate.py --model Qwen/Qwen3.6-27B --api openai --url http://localhost:8000   # vLLM and the like
    LLM_API_KEY=sk-... python llm_annotate.py --model Qwen3.8-27B --api openai --url http://localhost:8080   # LiteLLM
    python llm_annotate.py --model Qwen/Qwen3-8B --api hf --batch-size 8  # directly with transformers, no server
    python llm_annotate.py --model qwen3.6:27b --summarize                # only rebuild the csv files

Output (per model):
    <output-dir>/<model>/translations.jsonl, pairs.jsonl   one line per request, everything
    <output-dir>/<model>/translations.csv, pairs.csv       one row per request, parsed answers
"""

import argparse
import ast
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
load_dotenv()

HERE = Path(__file__).resolve().parent

# --- prompts --------------------------------------------------------------------------------------------------------
def load_mqm(app: Path = HERE / "annotation_app.py") -> dict:
    """The MQM categories of the annotation app, read from its source so that streamlit is not needed here."""
    for node in ast.parse(app.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(target, "id", None) == "MQM" for target in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"no MQM in {app}")


MQM = load_mqm()
# the same labels as in the annotations of the app: 'Accuracy: Addition', and 'Other' for a category without subtypes
LABELS = {(f"{category}: {error}" if error != category else category): description
          for category, errors in MQM.items() for error, description in errors.items()}

SYSTEM = "You are an expert annotator of English to Dutch translations. Follow the instructions exactly."

TRANSLATION_PROMPT = """\
Below is an English text and its Dutch translation. Judge only the part between [[ and ]].
{what}
All text is lowercased, so ignore capitals. If the English has several versions (separated by " / "), decide for \
yourself whether the Dutch is correct.

{text}

Label every mistake in the Dutch part between [[ and ]], using these categories:
{categories}

Answer with a JSON list of the labels of all mistakes, for example ["Accuracy: Mistranslation", "Fluency: Grammar"]. \
If there are no mistakes, answer []. Answer with the JSON list only."""

WHAT = {
    "concept": "This is a concept (a single word or name). The context sentence only shows its meaning; do not judge it.",
    "property": "This is a property of a concept. The concept at the start of the sentence is given; do not judge it.",
}

PAIR_PROMPT = """\
The following Dutch sentence is true:
{acceptable}

Is the following Dutch sentence also true?
{unacceptable}

Answer with yes or no only."""


def translation_messages(item: dict, step: str) -> list[dict]:
    if item["item_type"] == "concept":
        text = f"english: [[{item['english_text']}]]\ncontext (english): {item['english_context']}\ndutch: [[{item[f'dutch_{step}']}]]"
    else:
        text = (f"english: {item['english_prefix']} [[{item['english_text']}]]\n"
                f"dutch: {item['dutch_prefix']} [[{item[f'dutch_{step}']}]]")
    categories = "\n".join(f"- {label}: {description}" for label, description in LABELS.items())
    prompt = TRANSLATION_PROMPT.format(what=WHAT[item["item_type"]], text=text, categories=categories)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


def pair_messages(pair: dict) -> list[dict]:
    prompt = PAIR_PROMPT.format(acceptable=pair["acceptable_sent"], unacceptable=pair["unacceptable_sent"])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


# --- parsing --------------------------------------------------------------------------------------------------------
THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def clean(output: str) -> str:
    text = THINK.sub("", output).strip()
    match = FENCE.match(text)
    return match.group(1).strip() if match else text


def parse_errors(output: str) -> tuple[list[str] | None, str | None]:
    """The labels, or None and the reason the answer cannot be parsed."""
    try:
        answer = json.loads(clean(output))
    except json.JSONDecodeError:
        return None, "invalid json"
    if not isinstance(answer, list) or not all(isinstance(label, str) for label in answer):
        return None, "not a list of labels"
    unknown = [label for label in answer if label not in LABELS]
    if unknown:
        return None, f"unknown labels: {unknown}"
    return sorted(set(answer), key=list(LABELS).index), None


def parse_yes_no(output: str) -> tuple[str | None, str | None]:
    answer = re.sub(r"[^a-z]", "", clean(output).lower())
    if answer in {"yes", "no"}:
        return answer, None
    return None, "not yes or no"


def first_token_probability(logprobs: list[dict], wanted, among) -> float | None:
    """Probability of the first token being `wanted`, among the first-token alternatives that are `among`."""
    if not logprobs or not logprobs[0]["top"]:
        return None
    alternatives = {}
    for entry in logprobs[0]["top"]:  # the same text can appear more than once (' yes', 'yes')
        token = entry["token"].strip().lower()
        alternatives[token] = alternatives.get(token, 0) + math.exp(entry["logprob"])
    total = sum(p for token, p in alternatives.items() if among(token))
    return sum(p for token, p in alternatives.items() if wanted(token)) / total if total else None


def p_no_mistakes(logprobs: list[dict]) -> float | None:
    """'[]' against every other answer that starts a list ('["', '[')."""
    return first_token_probability(logprobs, lambda t: t.startswith("[]"), lambda t: t.startswith("["))


def p_yes(logprobs: list[dict]) -> float | None:
    return first_token_probability(logprobs, lambda t: t == "yes", lambda t: t in {"yes", "no"})


# --- server ---------------------------------------------------------------------------------------------------------
class Server:
    """Ollama (/api/chat) or an OpenAI-compatible server such as vLLM (/v1/chat/completions). Greedy decoding."""

    def __init__(self, api: str, url: str, model: str, top_logprobs: int, think: bool, seed: int, timeout: int):
        self.api, self.url, self.model = api, url.rstrip("/"), model
        self.top_logprobs, self.think, self.seed, self.timeout = top_logprobs, think, seed, timeout
        self.session = requests.Session()
        if os.environ.get("LLM_API_KEY"):  # a key from the environment, so it is not saved with the results
            self.session.headers["Authorization"] = f"Bearer {os.getenv('LLM_API_KEY')}"

    def settings(self) -> dict:
        return {"api": self.api, "url": self.url, "model": self.model, "temperature": 0, "seed": self.seed,
                "top_logprobs": self.top_logprobs, "think": self.think}

    def chat(self, messages: list[dict], max_tokens: int) -> tuple[str, list[dict]]:
        """The output and per token: {'token', 'logprob', 'top': [{'token', 'logprob'}, ...]}."""
        if self.api == "ollama":
            body = {"model": self.model, "messages": messages, "stream": False, "think": self.think,
                    "logprobs": True, "top_logprobs": self.top_logprobs,
                    "options": {"temperature": 0, "seed": self.seed, "num_predict": max_tokens}}
            data = self._post("/api/chat", body)
            output, tokens = data["message"]["content"], data.get("logprobs") or []
        else:
            body = {"model": self.model, "messages": messages, "temperature": 0, "seed": self.seed,
                    "max_tokens": max_tokens, "logprobs": True, "top_logprobs": self.top_logprobs,
                    "chat_template_kwargs": {"enable_thinking": self.think}}
            choice = self._post("/v1/chat/completions", body)["choices"][0]
            output, tokens = choice["message"]["content"], (choice.get("logprobs") or {}).get("content") or []
        logprobs = [{"token": t["token"], "logprob": t["logprob"],
                     "top": [{"token": a["token"], "logprob": a["logprob"]} for a in t.get("top_logprobs") or []]}
                    for t in tokens]
        return output or "", logprobs

    def _post(self, path: str, body: dict) -> dict:
        for attempt in range(3):
            try:
                response = self.session.post(self.url + path, json=body, timeout=self.timeout)
                if not response.ok:
                    raise RuntimeError(f"{response.status_code} from {self.url + path}: {response.text[:500]}")
                return response.json()
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 2:
                    raise
                time.sleep(5 * (attempt + 1))
        raise AssertionError("unreachable")


class HFModel:
    """A Hugging Face model run directly with transformers. Greedy decoding, in batches (left padding)."""

    def __init__(self, model: str, top_logprobs: int, think: bool, seed: int, device: str, dtype: str):
        import torch  # only needed for this backend
        import transformers
        self.torch, self.model_name, self.top_logprobs, self.think, self.seed = torch, model, top_logprobs, think, seed
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        torch_dtype = "auto" if dtype == "auto" else getattr(torch, dtype)
        if device == "cuda":  # spread over all GPUs if it does not fit on one
            self.model = transformers.AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch_dtype, device_map="auto")
        else:
            self.model = transformers.AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch_dtype).to(device)
        self.model.eval()
        self.device = self.model.device
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos]) | {self.tokenizer.eos_token_id}
        self.info = {"device": device, "dtype": str(self.model.dtype).removeprefix("torch."),
                     "revision": getattr(self.model.config, "_commit_hash", None),
                     "transformers": transformers.__version__, "torch": torch.__version__}

    def settings(self) -> dict:
        return {"api": "hf", "model": self.model_name, "temperature": 0, "seed": self.seed,
                "top_logprobs": self.top_logprobs, "think": self.think, **self.info}

    def prompt(self, messages: list[dict]) -> str:
        try:  # enable_thinking is used by Qwen3 templates and ignored by others
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=self.think)
        except Exception:  # templates without a system role: put the system message in front of the question
            system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            rest = [dict(m) for m in messages if m["role"] != "system"]
            rest[0]["content"] = f"{system}\n\n{rest[0]['content']}"
            return self.tokenizer.apply_chat_template(rest, tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=self.think)

    def chat_many(self, conversations: list[list[dict]], max_tokens: int) -> list[tuple[str, list[dict]]]:
        """Like Server.chat, for a batch of conversations at once."""
        torch = self.torch
        torch.manual_seed(self.seed)
        inputs = self.tokenizer([self.prompt(m) for m in conversations], return_tensors="pt", padding=True,
                                add_special_tokens=False).to(self.device)
        with torch.no_grad():
            generated = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, temperature=None,
                                            top_p=None, top_k=None, return_dict_in_generate=True, output_logits=True,
                                            pad_token_id=self.tokenizer.pad_token_id)
        new = generated.sequences[:, inputs["input_ids"].shape[1]:].tolist()
        # raw logits (before any processing), as log probs over the whole vocabulary: (batch, steps, top_logprobs)
        logprobs = torch.stack(generated.logits, dim=1).float().log_softmax(-1)
        top = logprobs.topk(max(self.top_logprobs, 1), dim=-1)
        results = []
        for row, ids in enumerate(new):
            tokens = []
            for step, token_id in enumerate(ids):
                if token_id in self.eos:
                    break
                tokens.append({"token": self.tokenizer.decode([token_id]),
                               "logprob": logprobs[row, step, token_id].item(),
                               "top": [{"token": self.tokenizer.decode([alt]), "logprob": value}
                                       for alt, value in zip(top.indices[row, step].tolist(),
                                                             top.values[row, step].tolist())][: self.top_logprobs]})
            output = self.tokenizer.decode(ids[: len(tokens)], skip_special_tokens=True)
            results.append((output, tokens))
        return results


# --- tasks ----------------------------------------------------------------------------------------------------------
def translation_tasks(items: pd.DataFrame) -> list[dict]:
    tasks = []
    for item in items.to_dict("records"):
        for step in ["old", "new"] if item["dutch_new"] else ["old"]:
            tasks.append({"task_id": f"{item['item_id']}_{step}", "item_id": item["item_id"], "item_type": item["item_type"],
                          "translation": step, "messages": translation_messages(item, step)})
    return tasks


def pair_tasks(pairs: pd.DataFrame) -> list[dict]:
    return [{"task_id": f"{pair['item_id']}_{pair['og_comps_index']}", "item_id": pair["item_id"],
             "og_comps_index": pair["og_comps_index"], "negative_sample_type": pair["negative_sample_type"],
             "messages": pair_messages(pair)} for pair in pairs.to_dict("records")]


TASKS = {
    "translations": {"build": translation_tasks, "parse": parse_errors, "p": p_no_mistakes, "max_tokens": 200},
    "pairs": {"build": pair_tasks, "parse": parse_yes_no, "p": p_yes, "max_tokens": 5},
}


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as file:
        return {json.loads(line)["task_id"] for line in file if line.strip()}


def run(name: str, tasks: list[dict], server: Server | HFModel, folder: Path, workers: int, batch_size: int) -> None:
    path = folder / f"{name}.jsonl"
    todo = [task for task in tasks if task["task_id"] not in done_ids(path)]
    print(f"{name}: {len(tasks) - len(todo)} done, {len(todo)} to go")
    spec = TASKS[name]

    def record(task: dict, output: str, logprobs: list[dict]) -> dict:
        answer, parse_error = spec["parse"](output)
        return {**task, "settings": server.settings(), "output": output, "logprobs": logprobs,
                "answer": answer, "parse_error": parse_error, "p": spec["p"](logprobs)}

    def results():
        if isinstance(server, HFModel):  # one model in memory: batches one after the other
            for start in range(0, len(todo), batch_size):
                batch = todo[start: start + batch_size]
                answers = server.chat_many([task["messages"] for task in batch], spec["max_tokens"])
                yield from (record(task, *answer) for task, answer in zip(batch, answers))
        else:  # a server: several requests at the same time
            with ThreadPoolExecutor(workers) as pool:
                futures = [pool.submit(lambda t: record(t, *server.chat(t["messages"], spec["max_tokens"])), task)
                           for task in todo]
                yield from (future.result() for future in as_completed(futures))

    with path.open("a", encoding="utf-8") as file:
        for n, result in enumerate(results(), 1):
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
            file.flush()  # every finished request is kept, also when the run stops
            if n % 100 == 0 or n == len(todo):
                print(f"  {name}: {n}/{len(todo)}")


def summarize(folder: Path) -> None:
    """One csv per task with the parsed answers; prompts and log probs stay in the jsonl files."""
    for name in TASKS:
        path = folder / f"{name}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as file:
            rows = [json.loads(line) for line in file if line.strip()]
        table = pd.DataFrame(rows).drop(columns=["messages", "logprobs", "settings"])
        if name == "translations":
            table["correct"] = table["answer"].map(lambda labels: None if labels is None else ("yes" if not labels else "no"))
            table["answer"] = table["answer"].map(lambda labels: None if labels is None else "; ".join(labels))
            table = table.rename(columns={"answer": "errors", "p": "p_no_mistakes"})
        else:
            table = table.rename(columns={"answer": "unacceptable_has_property", "p": "p_yes"})
        table.sort_values("task_id").to_csv(folder / f"{name}.csv", index=False)
        print(f"{name}: {len(table)} answers, {table['parse_error'].notna().sum()} could not be parsed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="model name as the server knows it, or a Hugging Face model (--api hf)")
    parser.add_argument("--api", choices=["ollama", "openai", "hf"], default="ollama",
                        help="hf: load the model with transformers, no server")
    parser.add_argument("--url", default=None, help="default: http://localhost:11434 (ollama), http://localhost:8000 (openai). "
                        "An API key is read from the LLM_API_KEY environment variable")
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    parser.add_argument("--items", type=Path, default=HERE / "data" / "llm_items.csv")
    parser.add_argument("--pairs", type=Path, default=HERE / "data" / "llm_pairs.csv")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results_llm_annotation")
    parser.add_argument("--limit", type=int, help="only the first n requests per task, for testing")
    parser.add_argument("--workers", type=int, default=4, help="requests at the same time (server)")
    parser.add_argument("--batch-size", type=int, default=1, help="prompts per batch (hf)")
    parser.add_argument("--device", default="auto", help="hf: auto, cuda, mps or cpu")
    parser.add_argument("--dtype", default="auto", help="hf: auto (as the model was saved), bfloat16, float16, float32")
    parser.add_argument("--top-logprobs", type=int, default=10)
    parser.add_argument("--think", action="store_true", help="let the model reason first (off by default)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=300, help="seconds per request")
    parser.add_argument("--dry-run", action="store_true", help="print one prompt per task and stop")
    parser.add_argument("--summarize", action="store_true", help="only rebuild the csv files")
    args = parser.parse_args()

    folder = args.output_dir / re.sub(r"[^\w.-]+", "_", args.model) / ("think" if args.think else "")
    if args.summarize:
        summarize(folder)
        return

    items = pd.read_csv(args.items, keep_default_na=False)
    pairs = pd.read_csv(args.pairs, keep_default_na=False)
    tasks = {"translations": TASKS["translations"]["build"](items), "pairs": TASKS["pairs"]["build"](pairs)}
    if args.dry_run:
        for name in args.tasks:
            print(f"===== {name}: {len(tasks[name])} requests")
            for message in tasks[name][0]["messages"]:
                print(f"--- {message['role']}\n{message['content']}")
        return

    if args.api == "hf":
        server = HFModel(args.model, args.top_logprobs, args.think, args.seed, args.device, args.dtype)
    else:
        url = args.url or ("http://localhost:11434" if args.api == "ollama" else "http://localhost:8000")
        server = Server(args.api, url, args.model, args.top_logprobs, args.think, args.seed, args.timeout)
    folder.mkdir(parents=True, exist_ok=True)
    for name in args.tasks:
        run(name, tasks[name][: args.limit], server, folder, args.workers, args.batch_size)
    summarize(folder)


if __name__ == "__main__":
    main()
