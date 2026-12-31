"""WordNet dictionary — Genesis's primary word reference.

It looks up words in WordNet (via NLTK) to find definitions,
hypernyms (IS_A), meronyms (PART_OF), similar-to, and antonyms.
This is its dictionary — it uses it to build its own concept
network from what it finds.

No web access required. WordNet is a local database.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

logger = logging.getLogger(__name__)


@dataclass
class WordNetEntry:
    """A single WordNet sense for a word."""

    word: str
    definition: str
    part_of_speech: str
    examples: list[str]
    hypernyms: list[str]  # IS_A — what this is a kind of
    meronyms: list[str]  # PART_OF — parts of this
    similar_to: list[str]  # noqa: V107 — SIMILAR_TO — read via getattr in learning.py's relation map
    antonyms: list[str]  # OPPOSITE_OF — opposites


def lookup_word(word: str, max_senses: int = 2) -> list[WordNetEntry]:
    """Look up a word in WordNet and return its senses.

    Returns up to max_senses entries, prioritizing nouns then verbs
    then adjectives. Each entry has the definition, part of speech,
    and semantic relations (hypernyms, meronyms, similar, antonyms).

    Returns empty list if the word is not in WordNet.
    """
    try:
        from nltk.corpus import wordnet as wn
    except ImportError:
        logger.warning("NLTK WordNet not available")
        return []

    clean = word.lower().strip().replace(" ", "_")
    try:
        synsets = wn.synsets(clean)
    except LookupError:
        logger.warning("NLTK WordNet corpus not downloaded; returning no senses")
        return []
    if not synsets:
        return []

    # Prioritize: nouns first, then verbs, then others
    prioritized = _prioritize_synsets(synsets, max_senses)

    pos_map = {
        "n": "noun",
        "v": "verb",
        "a": "adjective",
        "s": "adjective",
        "r": "adverb",
    }

    entries: list[WordNetEntry] = []
    for synset in prioritized:
        entries.append(_build_wordnet_entry(synset, word, pos_map))

    return entries


def _prioritize_synsets(synsets, max_senses: int):
    """Prioritize synsets by part of speech: nouns, then verbs, then others.

    Returns up to ``max_senses`` synsets in priority order.
    """
    noun_synsets = [s for s in synsets if s.pos() == "n"]
    verb_synsets = [s for s in synsets if s.pos() == "v"]
    other_synsets = [s for s in synsets if s.pos() not in ("n", "v")]
    return (noun_synsets + verb_synsets + other_synsets)[:max_senses]


def _build_wordnet_entry(synset, word: str, pos_map: dict[str, str]) -> WordNetEntry:
    """Build a WordNetEntry from a synset, extracting all semantic relations.

    Extracts hypernyms (IS_A), meronyms (PART_OF), similar-to terms,
    and antonyms, filtering out the query word itself and very short terms.
    """
    # Hypernyms (IS_A)
    hypernyms = []
    for h in synset.hypernyms()[:2]:
        lemmas = h.lemma_names()
        if lemmas:
            h_word = lemmas[0].replace("_", " ").lower()
            if h_word != word.lower() and len(h_word) > 2:
                hypernyms.append(h_word)

    # Meronyms (PART_OF)
    meronyms = []
    for m in (synset.part_meronyms() + synset.substance_meronyms())[:2]:
        lemmas = m.lemma_names()
        if lemmas:
            m_word = lemmas[0].replace("_", " ").lower()
            if m_word != word.lower() and len(m_word) > 2:
                meronyms.append(m_word)

    # Similar to
    similar = []
    for s in synset.similar_tos()[:2]:
        lemmas = s.lemma_names()
        if lemmas:
            s_word = lemmas[0].replace("_", " ").lower()
            if s_word != word.lower() and len(s_word) > 2:
                similar.append(s_word)

    # Antonyms
    antonyms = []
    for lemma in synset.lemmas():
        for ant in lemma.antonyms():
            a_word = ant.name().replace("_", " ").lower()
            if a_word != word.lower() and len(a_word) > 2:
                antonyms.append(a_word)

    return WordNetEntry(
        word=word.lower(),
        definition=synset.definition(),
        part_of_speech=pos_map.get(synset.pos(), "concept"),
        examples=synset.examples()[:1],
        hypernyms=hypernyms,
        meronyms=meronyms,
        similar_to=similar,
        antonyms=antonyms,
    )


def lookup_definition(word: str) -> str | None:
    """Look up just the primary definition for a word.

    Returns the first noun sense definition, or the first sense
    if no noun sense exists. Returns None if not in WordNet.
    """
    entries = lookup_word(word, max_senses=1)
    if entries:
        return entries[0].definition
    return None


# ─── Copula-complement classification ─────────────────────────────
#
# "X are sensitive" attributes a property; it does not make X a kind
# of sensitive. The relation parser cannot tell a category noun from
# an adjectival complement without POS, and mistaking one for the
# other fills the graph with is_a edges like ``eyes is_a sensitive``
# that she then recites as knowledge. WordNet's synset inventory is
# the POS oracle: a word whose property readings (adjective 'a',
# adjective satellite 's', adverb 'r') clearly dominate its noun
# readings cannot head a category, so the complement is a property.


@lru_cache(maxsize=8192)
def _pos_profile(clean: str) -> tuple[int, int, int] | None:
    """(noun, property, verb) synset counts for a lowercase word.

    ``property`` counts adjective, adjective-satellite, and adverb
    synsets — the readings a bare copula complement takes. Returns
    None when WordNet is unavailable so callers can stay conservative.
    """
    try:
        from nltk.corpus import wordnet as wn
    except ImportError:
        return None
    try:
        synsets = wn.synsets(clean)
    except LookupError:
        return None
    noun = prop = verb = 0
    for synset in synsets:
        pos = synset.pos()
        if pos == "n":
            noun += 1
        elif pos in ("a", "s", "r"):
            prop += 1
        elif pos == "v":
            verb += 1
    return noun, prop, verb


def is_property_complement(word: str) -> bool:
    """True when a bare copula complement is adjectival/adverbial.

    Used to keep "X are sensitive" out of IS_A — it is a property
    attribution (``has_property``), not a category claim. The check
    is deliberately conservative: unknown words and noun-dominant
    words (``manual``, ``present``, ``animal``, ``liquid``,
    ``mammals``, ``generals``) keep IS_A, so a real category is
    never demoted by a lexical guess. Plural-looking targets are
    left alone too — "X are mammals" is a category claim even when
    the singular lemmatizes to an adjective-dominant word ("means"
    → "mean").
    """
    clean = word.strip().lower()
    # Single alphabetic token only — multiword complements are noun
    # phrases ("sensitive uv photomultipliers") where is_a can stand.
    if not clean or not clean.isalpha():
        return False
    # Plural-noun guard: a trailing -s (outside the -ous/-less/-ss/
    # -us/-is endings, which are mostly adjectives or non-plural
    # nouns) marks a plural noun, not a property word.
    if clean.endswith("s") and not clean.endswith(("ous", "less", "ss", "us", "is")):
        return False
    profile = _pos_profile(clean)
    if profile is None:
        return False
    noun, prop, _verb = profile
    if prop and prop >= 2 * max(noun, 1):
        return True
    # Participles with no noun reading at all ("diagnosed",
    # "provided", "reached") are adjectival complements too — "X are
    # diagnosed" cannot mean "X is a kind of diagnosed".
    if prop == 0 and noun == 0 and clean.endswith(("ed", "en")):
        try:
            from nltk.corpus import wordnet as wn

            return bool(wn.synsets(clean))
        except Exception:  # noqa: BLE001
            return False
    return False
