"""Annotation app for the Dutch COMPS translations.

Install once:  pip install streamlit pandas openpyxl
Start:         python annotation_app.py

Upload the Excel file of your set, annotate, and send the downloaded Excel file back.
Answers are saved after every step in the folder 'annotation_progress' next to this file.
"""
import hashlib
import html
import io
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

try:
    import openpyxl  # noqa: F401  (used by pandas to read and write Excel)
    import pandas as pd
    import streamlit as st
    from streamlit.runtime.scriptrunner import get_script_run_ctx
except ImportError as error:
    sys.exit(f"Missing package ({error.name}). Run: pip install streamlit pandas openpyxl")

PROGRESS_DIR = Path(__file__).resolve().parent / "annotation_progress"

# MQM hierarchy: category -> {error: description}
MQM = {
    "Accuracy": {
        "Addition": "Translation includes information not present in the source.",
        "Omission": "Translation is missing content from the source.",
        "Mistranslation": "Translation does not accurately represent the source.",
        "Untranslated text": "Source text has been left untranslated.",
    },
    "Fluency": {
        "Punctuation": "Incorrect punctuation (for locale or style).",
        "Spelling": "Incorrect spelling or capitalization. Ignore capitals here: all text is lowercased.",
        "Grammar": "Problems with grammar, other than orthography (orthography is a set of conventions for writing a language, including norms of spelling, punctuation, word boundaries, capitalization, hyphenation, and emphasis).",
        "Register": "Wrong grammatical register (i.e. some constructions are only acceptable in certain contexts, such as legal. language)",
        "Inconsistency": "Internal inconsistency (not related to terminology), e.g. e-mail switches to email within the sentence.",
        "Character encoding": "Characters are garbled due to incorrect encoding.",
    },
    "Terminology": {
        "Inappropriate for context": "Terminology is non-standard or does not fit context.",
        "Inconsistent use": "Terminology is used inconsistently.",
    },
    "Style": {"Awkward": "Translation has stylistic problems."},
    "Locale convention": {
        "Address format": "Wrong format for addresses.",
        "Currency format": "Wrong format for currency.",
        "Date format": "Wrong format for dates.",
        "Name format": "Wrong format for names.",
        "Telephone format": "Wrong format for telephone numbers.",
        "Time format": "Wrong format for time expressions.",
    },
    "Other": {"Other": "Any other issues."},
    "Source error": {"Source error": "An error in the source."},
    "Non-translation": {"Non-translation": "Impossible to reliably characterize distinct errors."},
}

INSTRUCTIONS = """
For every item you see an English text and a Dutch translation.

1. **Is the translation correct?** Judge only the **coloured** part. If it is not correct, tick every type of mistake you see.
   Hover over the question mark for an explanation.
2. Sometimes a **second translation** follows. Judge it in the same way, on its own.
3. For sentences, you then see other concepts. **Tick every concept that also has the property.**

Note that:
- All text is lowercased, so **ignore capitals**.
-  If the English has several versions (separated by " / "), decide for yourself
whether the Dutch is correct.
- You cannot go back after clicking *Confirm*; if you made a mistake, mention it in a comment.
- If you believe that the main concept does not have the property, you can mention it in the comment.
"""


# --- data -------------------------------------------------------------------------------------------------------------
def load_set(content: bytes):
    text = {"set_id": int, "position": int}
    items = pd.read_excel(io.BytesIO(content), sheet_name="items", dtype=str, keep_default_na=False).astype(text)
    pairs = pd.read_excel(io.BytesIO(content), sheet_name="pairs", dtype=str, keep_default_na=False)
    return items.sort_values("position").to_dict("records"), pairs


def steps_of(item: dict) -> list[str]:
    steps = ["old"]
    if item["dutch_new"]:
        steps.append("new")
    if item["item_type"] == "property":
        steps.append("pairs")
    return steps


def progress_path(set_id: int, annotator: str, content: bytes) -> Path:
    name = re.sub(r"[^\w-]+", "_", annotator.strip().lower())
    # the hash keeps progress of different versions of a set apart
    return PROGRESS_DIR / f"set_{set_id:02d}_{name}_{hashlib.sha256(content).hexdigest()[:8]}.json"


def save(path: Path, answers: dict) -> None:
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")
    temporary.replace(path)


def to_excel(items: list[dict], pairs: pd.DataFrame, answers: dict, annotator: str) -> bytes:
    translations, pair_rows = [], []
    for item in items:
        for step, answer in answers.get(item["item_id"], {}).items():
            base = {"set_id": item["set_id"], "annotator": annotator, "position": item["position"], "item_id": item["item_id"]}
            end = {"comment": answer["comment"], "time": answer["time"]}
            if step == "pairs":
                for pair in pairs[pairs["item_id"] == item["item_id"]].to_dict("records"):
                    has_property = pair["og_comps_index"] in answer["has_property"]
                    pair_rows.append({**base, **pair, "unacceptable_has_property": "yes" if has_property else "no", **end})
            else:
                translations.append({
                    **base, "item_type": item["item_type"], "translation": step,
                    "english": f"{item['english_prefix']} {item['english_text']}".strip(),
                    "dutch": f"{item['dutch_prefix']} {item['dutch_' + step]}".strip(),
                    "correct": answer["correct"], "errors": "; ".join(answer["errors"]), **end,
                })
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame(translations).to_excel(writer, sheet_name="translations", index=False)
        pd.DataFrame(pair_rows).to_excel(writer, sheet_name="pairs", index=False)
        for sheet in writer.book:  # a comment that starts with '=' is text, not a formula
            for cell in (cell for row in sheet.iter_rows() for cell in row if cell.data_type == "f"):
                cell.data_type = "s"
    return buffer.getvalue()


# --- interface --------------------------------------------------------------------------------------------------------
def sentence(label: str, prefix: str, focus: str, colour: str, context: str = "") -> None:
    context = f"<div style='opacity:.65'>context: {html.escape(context)}</div>" if context else ""
    st.markdown(
        f"<div style='margin:.2rem 0 1rem'><div style='opacity:.65;font-size:.85rem'>{label}</div>"
        f"<div style='font-size:1.4rem'>{html.escape(prefix)} "
        f"<span style='color:{colour};font-weight:600'>{html.escape(focus)}</span></div>{context}</div>",
        unsafe_allow_html=True,
    )


def show_translation(item: dict, step: str) -> None:
    label = "Dutch" if step == "old" else "Dutch, second translation"
    sentence(label, item["dutch_prefix"], item[f"dutch_{step}"], "#d9480f")


def ask_translation(key: str) -> dict | None:
    """The answer, or None if it is not complete yet."""
    correct = st.radio("Is this translation correct?", ["yes", "no"], index=None, horizontal=True, key=f"{key}_correct")
    errors = []
    if correct == "no":
        st.write("**What is wrong? Tick everything that applies.**")
        columns = st.columns(3)
        for i, (category, options) in enumerate(MQM.items()):
            with columns[i % 3]:
                st.markdown(f"**{category}**")
                for error, description in options.items():
                    label = f"{category}: {error}" if error != category else category
                    if st.checkbox(error, help=description, key=f"{key}_{label}"):
                        errors.append(label)
    if correct is None or (correct == "no" and not errors):
        return None
    return {"correct": correct, "errors": errors}


def ask_pairs(item: dict, pairs: pd.DataFrame, key: str) -> dict | None:
    st.write("**Which of these also have the property? Tick every sentence that is true.**")
    rows = pairs[pairs["item_id"] == item["item_id"]].to_dict("records")
    chosen = []
    for row in rows:
        acceptable, unacceptable = st.columns(2)
        acceptable.markdown(f"<span style='color:#2b8a3e'>✓ {html.escape(row['acceptable_sent'])}</span>", unsafe_allow_html=True)
        if unacceptable.checkbox(row["unacceptable_sent"], key=f"{key}_{row['og_comps_index']}"):
            chosen.append(row["og_comps_index"])
    none = st.checkbox("None of these", key=f"{key}_none")
    if none and chosen:
        st.warning("You ticked 'None of these' and a sentence. Please untick one.")
    if none == bool(chosen):  # nothing chosen at all, or contradicting
        return None
    return {"has_property": chosen}


def main() -> None:
    st.set_page_config(page_title="Dutch COMPS annotation", layout="wide")
    st.title("Dutch COMPS annotation")

    with st.sidebar:
        annotator = st.text_input("Your name or code", key="annotator").strip()
        upload = st.file_uploader("Excel file of your set", type="xlsx", key="upload")
    with st.expander("Instructions", expanded=not (annotator and upload)):
        st.markdown(INSTRUCTIONS)
    if not annotator or upload is None:
        st.info("Fill in your name and upload the Excel file of your set on the left.")
        return
    run_set(annotator, upload.getvalue())


def run_set(annotator: str, content: bytes) -> None:
    try:
        items, pairs = load_set(content)
    except (ValueError, KeyError):
        st.error("This file is not a set file. Please upload the Excel file you received (not the one with your answers).")
        return
    path = progress_path(items[0]["set_id"], annotator, content)
    # read from disk every time, so that answers survive a refresh or a restart
    answers = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    done = [all(step in answers.get(item["item_id"], {}) for step in steps_of(item)) for item in items]
    with st.sidebar:
        st.progress(sum(done) / len(items), text=f"Set {items[0]['set_id']}: {sum(done)} of {len(items)} items done")
        st.download_button(
            "Download annotations", to_excel(items, pairs, answers, annotator),
            file_name=f"annotations_{path.stem.rsplit('_', 1)[0]}.xlsx", type="primary" if all(done) else "secondary",
        )
    if all(done):
        st.success("You finished this set, thank you! Download your annotations on the left and send the Excel file back.")
        return

    item = items[done.index(False)]
    given = answers.get(item["item_id"], {})
    step = next(s for s in steps_of(item) if s not in given)
    key = f"{path.stem}_{item['item_id']}_{step}"

    st.subheader(f"Item {item['position']} of {len(items)}")
    sentence("English", item["english_prefix"], item["english_text"], "#1971c2", item["english_context"])
    if step == "pairs":
        show_translation(item, "new" if item["dutch_new"] else "old")
        answer = ask_pairs(item, pairs, key)
    else:
        show_translation(item, step)
        answer = ask_translation(key)
    comment = st.text_input("Comment (optional)", key=f"{key}_comment")

    if st.button("Confirm", type="primary", disabled=answer is None, key=f"{key}_confirm"):
        answer |= {"comment": comment.strip(), "time": datetime.now().isoformat(timespec="seconds")}
        answers.setdefault(item["item_id"], {})[step] = answer
        save(path, answers)
        st.rerun()


if __name__ == "__main__":
    if get_script_run_ctx(suppress_warning=True) is None:  # started with 'python annotation_app.py'
        subprocess.run([sys.executable, "-m", "streamlit", "run", __file__, "--server.address", "localhost",
                        "--browser.gatherUsageStats", "false"])
    else:
        main()
