"""Quality checks for all XCOMPS languages (https://github.com/LinyangHe/XCOMPS).

Every sentence gets at most one category, checked in this order:
  leaked_output        tab/newline, a colon ("concept: ...", "X kan Y: Een X kan Y."), placeholders (corrected_item)
  not_target_language  letters outside the language's script (also in the concept), words that are frequent
                       in another XCOMPS language or are English/German function words but never occur in this
                       language, or (ja/zh) characters that only occur in the other language.
                       XCOMPS was translated with English, German and Chinese seeds, so those are the usual suspects;
                       the `source` column holds the guessed language(s) of the foreign material.
  -- only when the concept is not literally in the sentence: --
  concept_dropped      the sentence is (almost) just the property
  different_word_form  the concept slot holds an inflected/misspelled form of the concept
  different_word       the concept slot holds another word
"""
import json
import unicodedata
import urllib.request
from collections import Counter
from difflib import SequenceMatcher

import pandas as pd
import regex  # supports \p{Script=...}

XCOMPS_URL = "https://raw.githubusercontent.com/LinyangHe/XCOMPS/main/data/comps_{lang}.json"
LANGS = ["ar", "ca", "de", "el", "es", "fa", "fr", "he", "hu", "ja", "ko", "nl", "ru", "tr", "uk", "vi", "zh"]
NO_SPACE_LANGS = {"ja", "zh"}  # no whitespace tokenisation -> compare characters instead of words

# scripts the letters of a sentence may be written in
SCRIPTS = {
	**{l: {"Latin"} for l in ["ca", "de", "es", "fr", "hu", "nl", "tr", "vi"]},
	"ar": {"Arabic"}, "fa": {"Arabic"}, "he": {"Hebrew"}, "el": {"Greek"},
	"ru": {"Cyrillic"}, "uk": {"Cyrillic"}, "ko": {"Hangul"},  # no Hanja anywhere in XCOMPS-ko
	"ja": {"Han", "Hiragana", "Katakana"}, "zh": {"Han"},
}
SCRIPT_RE = {s: regex.compile(rf"\p{{Script={s}}}") for s in {s for v in SCRIPTS.values() for s in v} | {"Common", "Inherited"}}
# language guessed for foreign-script text that is in no XCOMPS vocabulary
SCRIPT_DEFAULT = {"Latin": "en", "Han": "zh", "Hiragana": "ja", "Katakana": "ja", "Hangul": "ko", "Greek": "el",
                  "Hebrew": "he", "Cyrillic": "ru/uk", "Arabic": "ar/fa"}

# function words of the seed languages (XCOMPS was translated from English COMPS with English, German and
# Chinese as seeds); words that also exist in the target language are removed per language
SEED_WORDS = {
	"en": {"the", "a", "an", "can", "be", "is", "are", "has", "have", "used", "to", "of", "for", "with",
	       "it", "and", "in", "on", "by", "made", "found", "often", "usually", "this", "that"},
	"de": {"der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "einer", "ist", "sind",
	       "kann", "können", "werden", "wird", "wurde", "hat", "haben", "und", "oder", "mit", "von", "zu", "zum",
	       "zur", "für", "auf", "aus", "bei", "nicht", "sein", "verwendet", "benutzt", "gefunden", "man", "sich"},
}

# tabs/newlines, placeholders like corrected_item, any colon: "concept: ...", "tugboat: römorkör",
# "Oor kan gebogen worden: Een oor kan gebogen worden."
LEAK_RE = regex.compile(r"\t|\n|\w_\w|(?<!\d):(?!\d)")
HARAKAT = regex.compile(r"[\u0591-\u05C7\u064B-\u065F\u0670\u0640\u200c\u200d]")  # Hebrew/Arabic vowel marks, tatweel, ZWNJ/ZWJ
KANA_RE = regex.compile(r"[\p{Hiragana}\p{Katakana}]")
WORD_RE = regex.compile(r"\w+(?:['’]\w+)*")  # keep Turkish/French apostrophes inside words


def load_xcomps(lang: str) -> dict:
	with urllib.request.urlopen(XCOMPS_URL.format(lang=lang)) as response:
		return json.load(response)


def clean(text: str) -> str:
	text = unicodedata.normalize("NFKC", text)
	text = text.replace("İ", "i").replace("I", "i").lower().replace("ı", "i")  # Turkish dotted/dotless i
	return HARAKAT.sub("", text)


def tokens(text: str) -> list[str]:
	return WORD_RE.findall(clean(text))


def key(text: str) -> str:
	"""Letters only, no spaces/punctuation: robust containment check, also for ja/zh."""
	return "".join(tokens(text))


def concept_variants(concept: str) -> list[str]:
	"""'家船 (いえぶね)' / 'ἵππος (hippos)' -> full form, form without and inside the brackets."""
	outside = regex.sub(r"\(.*?\)", "", concept)
	inside = regex.findall(r"\((.*?)\)", concept)
	return [k for k in {key(concept), key(outside), *map(key, inside)} if k]


def contains_concept(concept: str, sent: str) -> bool:
	return any(v in key(sent) for v in concept_variants(concept))


class Lexicon:
	"""Vocabulary of every XCOMPS language, and per language the foreign 'marker' words/characters:
	frequent in another language (same script) or seed-language function words, never seen in this language."""

	def __init__(self, data: dict[str, dict], top_n: int = 40, min_char_count: int = 5, char_ratio: int = 20):
		self.vocab, freq, chars = {}, {}, {}
		for lang, rows in data.items():
			props = {r["property"] for r in rows.values()}
			texts = props | {r[f"{s}_concept"] for r in rows.values() for s in ("acceptable", "unacceptable")}
			self.vocab[lang] = {t for text in texts for t in tokens(text)}
			freq[lang] = Counter(t for p in props for t in set(tokens(p)))
			chars[lang] = Counter(ch for r in rows.values() for f in ("property", "acceptable_sent", "unacceptable_sent")
			                      for ch in key(r[f]))
		self.markers: dict[str, dict[str, set[str]]] = {}  # lang -> foreign word -> source languages
		for lang in data:
			cand: dict[str, set[str]] = {}
			if SCRIPTS[lang] == {"Latin"}:
				for seed, words in SEED_WORDS.items():
					for w in words:
						cand.setdefault(w, set()).add(seed)
			for other in data:
				if other != lang and SCRIPTS[other] & SCRIPTS[lang]:
					for w, _ in freq[other].most_common(top_n):
						cand.setdefault(w, set()).add(other)
			self.markers[lang] = {w: src for w, src in cand.items() if w not in self.vocab[lang]}
		# ja <-> zh share the Han script: characters frequent in one and (almost) never used in the other
		# (simplified Chinese in Japanese, Japanese-only kanji in Chinese); 'almost', because the leaks
		# themselves put a few in the data (e.g. 鸟 occurs 4x in XCOMPS-ja, all in '七面鸟')
		self.foreign_chars = {
			lang: {ch for ch, n in chars[other].items() if n >= min_char_count and chars[lang][ch] * char_ratio <= n
			       and SCRIPT_RE["Han"].match(ch)}
			for lang, other in [("ja", "zh"), ("zh", "ja")] if lang in data and other in data
		}

	def guess_source(self, run: str, lang: str) -> set[str]:
		"""Candidate languages of a run of foreign-script letters."""
		scripts = [s for s in SCRIPT_DEFAULT if SCRIPT_RE[s].search(run)]
		if len(run) <= 2 and not ({"Han", "Hangul"} & set(scripts)):  # stray letter / homoglyph ('πίρουνo')
			return {f"({scripts[0].lower()} letters)"} if scripts else {"?"}
		seeds = {seed for seed, words in SEED_WORDS.items() if run in words}
		if seeds:
			return seeds
		users = {l for l, v in self.vocab.items() if l != lang and run in v}
		if 1 <= len(users) <= 2:
			return users
		# unknown, or used in many languages (international words: 'frisbee', 'tuba'): default of the script
		if KANA_RE.search(run):
			return {"ja"}
		return {SCRIPT_DEFAULT[scripts[0]]} if scripts else {"?"}


def foreign_sources(text: str, prop: str, lang: str, lex: Lexicon, concept_tokens: set[str] = frozenset(),
                    check_kana: bool = True) -> set[str]:
	"""Guessed languages of the foreign material in `text`; empty set = looks like the target language."""
	allowed = SCRIPTS[lang] | {"Common", "Inherited"}
	prop_tokens = set(tokens(prop))
	text_tokens = tokens(text)
	votes = Counter()  # source language -> number of foreign words/runs pointing to it
	for tok in text_tokens:
		if tok in prop_tokens or tok.isdigit():  # e.g. 'CD' in a Japanese property is fine
			continue
		# runs of foreign-script letters: 'mushy' in 'さつまいもはmushyです', 'itar' in 'جيitar'
		foreign_mask = "".join("x" if ch.isalpha() and not any(SCRIPT_RE[s].match(ch) for s in allowed) else " "
		                       for ch in tok)
		for m in regex.finditer(r"x+", foreign_mask):
			run = tok[m.start():m.end()]
			if run not in prop_tokens:
				votes.update(lex.guess_source(run, lang))
	# words of another language; short ones ('a', 'de', 'in') only count when they come with another one
	markers = lex.markers.get(lang, {})
	foreign = {w: markers[w] for w in set(text_tokens) - concept_tokens if w in markers}
	if len(foreign) >= 2 or any(len(w) >= 4 for w in foreign):
		for src in foreign.values():
			votes.update(src)
	# ja/zh: characters of the other language
	other = {"ja": "zh", "zh": "ja"}.get(lang)
	if other:
		votes[other] += len((set(key(text)) - set(key(prop))) & lex.foreign_chars.get(lang, set()))
	if check_kana and lang == "ja" and KANA_RE.search(clean(prop)) and not KANA_RE.search(clean(text)):
		votes["zh"] += 1  # Japanese property, but kana-less sentence
	# the language(s) explaining most of the foreign material ('des' is German and French; 'peut être des' is French)
	top = max(votes.values(), default=0)
	return {src for src, n in votes.items() if n == top and n > 0}


def is_word_form(concept: str, word: str, lang: str) -> bool:
	concept, word = key(concept), key(word)
	if not concept or not word:
		return False
	if lang in NO_SPACE_LANGS:  # characters carry meaning: a shared character counts
		return bool(set(concept) & set(word)) or SequenceMatcher(None, concept, word).ratio() >= 0.5
	if len(word) >= 3 and (concept.startswith(word) or word.startswith(concept)):
		return True
	if len(concept) >= 4 and len(word) >= 4 and concept[:4] == word[:4]:  # stem + suffix (hu/tr/ru)
		return True
	return SequenceMatcher(None, concept, word).ratio() >= 0.7


def concept_slot(sent: str, prop: str, lang: str) -> list[str]:
	"""The part of the sentence that is not the property: where the concept should be."""
	if lang in NO_SPACE_LANGS:
		s, p = key(sent), key(prop)
		return [s.replace(p, "", 1)] if p in s else [s[: max(len(s) - len(p), 2)]]
	prop_tokens = Counter(tokens(prop))
	slot = []
	for tok in tokens(sent):
		if prop_tokens[tok] > 0:
			prop_tokens[tok] -= 1
		else:
			slot.append(tok)
	return slot


def is_dropped(sent: str, prop: str, lang: str) -> bool:
	s, p = key(sent), key(prop)
	if SequenceMatcher(None, s, p).ratio() >= 0.9:
		return True
	if lang in NO_SPACE_LANGS:
		return s[:2] == p[:2]
	st, pt = tokens(sent), tokens(prop)
	return bool(st and pt) and st[0] == pt[0]


def classify(row: dict, role: str, lang: str, lex: Lexicon) -> tuple[str | None, set[str]]:
	"""(category, guessed source languages of foreign material); category None = no problem found."""
	concept, sent, prop = row[f"{role}_concept"], row[f"{role}_sent"], row["property"]
	concept_tokens = {t for s in ("acceptable", "unacceptable") for t in tokens(row[f"{s}_concept"])}
	sources = (foreign_sources(sent, prop, lang, lex, concept_tokens)
	           or foreign_sources(regex.sub(r"\(.*?\)", "", concept), prop, lang, lex, check_kana=False))
	if any(LEAK_RE.search(unicodedata.normalize("NFKC", t)) for t in (sent, concept)):  # NFKC: full-width colon
		return "leaked_output", sources
	if sources:
		return "not_target_language", sources
	if contains_concept(concept, sent):
		return None, sources
	if is_dropped(sent, prop, lang):
		return "concept_dropped", sources
	slot = concept_slot(sent, prop, lang)[:3]
	if any(is_word_form(c, w, lang) for c in [concept, *concept_variants(concept)] for w in slot):
		return "different_word_form", sources
	return "different_word", sources


def analyse(data: dict[str, dict]) -> pd.DataFrame:
	lex = Lexicon(data)
	records = []
	for lang, rows in data.items():
		for pair_id, row in rows.items():
			for role in ("acceptable", "unacceptable"):
				category, sources = classify(row, role, lang, lex)
				if category is None:
					continue
				sent = row[f"{role}_sent"]
				records.append({
					"lang": lang, "pair_id": pair_id, "role": role, "category": category,
					"source": ", ".join(sorted(sources)),
					"concept": row[f"{role}_concept"], "sentence": sent, "property": row["property"],
					"foreign_words": ", ".join(sorted(set(tokens(sent)) & lex.markers[lang].keys())),
				})
	return pd.DataFrame(records)
