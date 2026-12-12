"""Query understanding for a multi-turn travel chat (Module 4, iteration 2).

* `EntityLinker`   - finds which guides a question is about, using the `aliases` annotation of each guide
                     (its place names, alternative spellings and the landmarks named in it). Matching is
                     token-based with a small edit-distance tolerance for typos. A mention right after
                     "from / near / around" is a reference point ("from Almaty"), not a destination.
* `ConversationState` - the destinations currently under discussion and the last standalone question.
* `QueryAnalyzer.analyze` - rewrites the user turn into a standalone question:
     - ellipsis:   "What about Big Almaty Lake?" after "Tell me about the Kolsai Lakes."
                   -> "Tell me about the Big Almaty Lake."
     - anaphora / omitted destination: "How do I get there?" while Charyn Canyon is under discussion
                   -> "How do I get there? (Charyn Canyon)" and the Charyn guide becomes a retrieval target
     - topic switch: a turn that names a place no guide knows ("Best hotels in Paris?") is not a follow-up,
                   so nothing is carried over and the relevance gate judges the question as asked
"""
import re
from dataclasses import dataclass, field

from .chunking import Chunk

REFERENCE_WORDS = {"from", "near", "around"}
# "in Paris", "for Uzbekistan", "in the Swiss Alps": a capitalised place after a preposition that no guide knows
UNKNOWN_PLACE_RE = re.compile(r"\b(?:in|to|at|near|from|around|of|for)\s+(?:the\s+)?([A-Z][a-z]+(?:[ -][A-Z][a-z]+)*)")
NOT_A_FOREIGN_PLACE = set(
    "kazakhstan kazakh central asia silk road unesco caspian kyrgyz january february march april may june july august "
    "september october november december monday tuesday wednesday thursday friday saturday sunday spring summer "
    "autumn winter".split()
)
# words that may surround a destination in an elliptical follow-up ("And in the Kolsai Lakes?", "What about Astana?")
FILLER = {"and", "what", "about", "how", "the", "in", "at", "to", "for", "of", "also", "then", "now", "ok", "okay", "so",
          "well", "a", "an", "or"}


def _norm_tokens(text: str) -> list[tuple[str, int, int]]:
    """Lower-case alphanumeric tokens with their character spans (hyphens split tokens: Kok-Tobe -> kok, tobe)."""
    return [(m.group(0).lower(), m.start(), m.end()) for m in re.finditer(r"[A-Za-z0-9]+", text)]


def _edit_distance(a: str, b: str, limit: int) -> int:
    """Damerau-Levenshtein (optimal string alignment) distance, early exit above `limit`."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


def _token_match(q: str, alias: str) -> bool:
    if q == alias:
        return True
    if len(alias) < 5 or len(q) < 5 or q[0] != alias[0]:
        return False  # short words must match exactly (avoids "many" ~ "manty")
    return _edit_distance(q, alias, 1 if len(alias) < 8 else 2) <= (1 if len(alias) < 8 else 2)


@dataclass
class Mention:
    doc_id: str
    surface: str
    start: int
    end: int
    role: str  # "target" | "reference"


class EntityLinker:
    def __init__(self, chunks: list[Chunk]):
        self.titles: dict[str, str] = {}
        entries: list[tuple[list[str], str]] = []
        for c in chunks:
            if c.doc_id in self.titles:
                continue
            self.titles[c.doc_id] = c.title
            for alias in c.metadata.get("aliases", []):
                toks = [t for t, _, _ in _norm_tokens(alias)]
                if toks:
                    entries.append((toks, c.doc_id))
        self.entries = sorted(entries, key=lambda e: -len(e[0]))  # longest alias first

    def link(self, text: str) -> list[Mention]:
        toks = _norm_tokens(text)
        used = [False] * len(toks)
        found: list[Mention] = []
        for alias, doc in self.entries:
            n = len(alias)
            for i in range(len(toks) - n + 1):
                if any(used[i : i + n]):
                    continue
                if all(_token_match(toks[i + j][0], alias[j]) for j in range(n)):
                    for j in range(i, i + n):
                        used[j] = True
                    before = {toks[j][0] for j in range(max(0, i - 2), i)}
                    role = "reference" if before & REFERENCE_WORDS else "target"
                    found.append(Mention(doc, text[toks[i][1] : toks[i + n - 1][2]], toks[i][1], toks[i + n - 1][2], role))
        return sorted(found, key=lambda m: m.start)


@dataclass
class ConversationState:
    active_docs: list[str] = field(default_factory=list)
    last_question: str = ""
    turns: int = 0


@dataclass
class Analysis:
    question: str
    standalone: str
    targets: list[str]          # guides the turn is about (explicit or carried over), in mention order
    explicit: bool               # targets named in this turn (vs. carried over from the conversation)
    rewrite: str = "none"        # none | ellipsis | carry-over


class QueryAnalyzer:
    def __init__(self, chunks: list[Chunk], topic_switch: bool = True):
        self.linker = EntityLinker(chunks)
        self.topic_switch = topic_switch

    def targets_of(self, mentions: list[Mention]) -> list[str]:
        return list(dict.fromkeys(m.doc_id for m in mentions if m.role == "target"))

    def analyze(self, question: str, state: ConversationState | None) -> Analysis:
        mentions = self.linker.link(question)
        targets = self.targets_of(mentions)
        if targets:
            if state and state.last_question and self._is_elliptical(question, mentions):
                return Analysis(question, self._fill_ellipsis(state.last_question, mentions), targets, True, "ellipsis")
            return Analysis(question, question, targets, True)
        if state and state.active_docs and self.topic_switch and self.names_unknown_place(question, mentions):
            return Analysis(question, question, [], False, "topic-switch")
        if state and state.active_docs:
            titles = ", ".join(self.linker.titles[d] for d in state.active_docs)
            return Analysis(question, f"{question} ({titles})", list(state.active_docs), False, "carry-over")
        return Analysis(question, question, [], False)

    @staticmethod
    def update(state: ConversationState | None, analysis: Analysis, top_doc: str | None) -> None:
        """After retrieval: remember what the conversation is about now."""
        if state is None:
            return
        if analysis.targets:
            state.active_docs = list(analysis.targets)
        elif top_doc:  # nothing named and nothing carried: the best-supported guide becomes the topic
            state.active_docs = [top_doc]
        state.last_question = analysis.standalone
        state.turns += 1

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def names_unknown_place(question: str, mentions: list[Mention]) -> bool:
        for m in UNKNOWN_PLACE_RE.finditer(question):
            start, end = m.span(1)
            if any(x.start < end and start < x.end for x in mentions):
                continue  # it is one of ours (alias), e.g. "in Astana"
            if all(w.lower() in NOT_A_FOREIGN_PLACE for w in re.split(r"[ -]", m.group(1))):
                continue
            return True
        return False

    @staticmethod
    def _is_elliptical(question: str, mentions: list[Mention]) -> bool:
        rest = question
        for m in sorted(mentions, key=lambda m: -m.start):
            rest = rest[: m.start] + " " + rest[m.end :]
        content = [t for t, _, _ in _norm_tokens(rest) if t not in FILLER and t not in HEAD_NOUNS]
        return not content

    def _fill_ellipsis(self, previous: str, mentions: list[Mention]) -> str:
        new = " and ".join(m.surface for m in mentions if m.role == "target")
        old = [m for m in self.linker.link(previous) if m.role == "target"]
        if not old:
            return f"{previous.rstrip(' ?.!')} {new}?"
        spans = [(m.start, _swallow_head_nouns(previous, m.end)) for m in old]
        out = previous
        for i, (s, e) in sorted(enumerate(spans), key=lambda x: -x[1][0]):  # right to left keeps offsets valid
            out = out[:s] + (new if i == 0 else "") + out[e:]
        return re.sub(r"\s+", " ", out).strip()


HEAD_NOUNS = {"lake", "lakes", "canyon", "national", "park", "city", "mountains", "mausoleum", "ski", "resort", "desert", "region"}


def _swallow_head_nouns(text: str, end: int) -> int:
    """Extend a mention over generic head nouns ("Kolsai| Lakes", "Burabay| National Park") before replacing it."""
    m = re.match(r"((?:\s+(?:%s)\b)+)" % "|".join(sorted(HEAD_NOUNS)), text[end:], re.I)
    return end + (len(m.group(1)) if m else 0)
