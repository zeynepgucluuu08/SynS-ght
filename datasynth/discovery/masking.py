"""Local-only sensitive-span masking with source-offset preservation."""

from __future__ import annotations

import unicodedata
from collections import deque
from dataclasses import dataclass
from typing import Iterable

from datasynth.discovery.sensitive import SensitiveSpan, detect_sensitive_spans


def _canonical(value: str) -> str:
    """NFC plus Turkish-aware case folding; accents are never stripped."""
    return unicodedata.normalize("NFC", value).replace("I", "ı").replace("İ", "i").casefold()


def _canonical_with_offsets(value: str) -> tuple[str, list[tuple[int, int]]]:
    canonical: list[str] = []
    offsets: list[tuple[int, int]] = []
    index = 0
    while index < len(value):
        end = index + 1
        while end < len(value) and unicodedata.combining(value[end]):
            end += 1
        part = _canonical(value[index:end])
        canonical.extend(part)
        offsets.extend([(index, end)] * len(part))
        index = end
    return "".join(canonical), offsets


@dataclass(frozen=True)
class MaskedSensitiveSpan:
    start: int
    end: int
    category: str
    validation_status: str


class SensitiveIdentityMatcher:
    """A per-job Aho-Corasick matcher for already-classified identity values."""

    def __init__(self, values: Iterable[tuple[str, str]]) -> None:
        self._goto: list[dict[str, int]] = [{}]
        self._failure: list[int] = [0]
        self._outputs: list[list[tuple[int, str]]] = [[]]
        for raw, category in values:
            canonical = _canonical(str(raw).strip())
            if len(canonical) < 3:
                continue
            state = 0
            for character in canonical:
                if character not in self._goto[state]:
                    self._goto[state][character] = len(self._goto)
                    self._goto.append({})
                    self._failure.append(0)
                    self._outputs.append([])
                state = self._goto[state][character]
            output = (len(canonical), category)
            if output not in self._outputs[state]:
                self._outputs[state].append(output)

        queue: deque[int] = deque()
        for state in self._goto[0].values():
            queue.append(state)
        while queue:
            state = queue.popleft()
            for character, child in self._goto[state].items():
                queue.append(child)
                fallback = self._failure[state]
                while fallback and character not in self._goto[fallback]:
                    fallback = self._failure[fallback]
                self._failure[child] = self._goto[fallback].get(character, 0)
                self._outputs[child].extend(self._outputs[self._failure[child]])

    def find(self, text: str) -> list[MaskedSensitiveSpan]:
        canonical, offsets = _canonical_with_offsets(text)
        matches: list[MaskedSensitiveSpan] = []
        state = 0
        for index, character in enumerate(canonical):
            while state and character not in self._goto[state]:
                state = self._failure[state]
            state = self._goto[state].get(character, 0)
            for length, category in self._outputs[state]:
                canonical_start = index - length + 1
                source_start = offsets[canonical_start][0]
                source_end = offsets[index][1]
                if source_start and _is_word_character(text[source_start - 1]):
                    continue
                if source_end < len(text) and _is_word_character(text[source_end]):
                    continue
                matches.append(MaskedSensitiveSpan(source_start, source_end, category, "review_required"))
        return matches


def _is_word_character(character: str) -> bool:
    return character == "_" or character.isalnum()


def merge_sensitive_spans(
    spans: Iterable[MaskedSensitiveSpan],
) -> list[MaskedSensitiveSpan]:
    ordered = sorted(spans, key=lambda span: (span.start, span.end, span.category))
    merged: list[MaskedSensitiveSpan] = []
    for span in ordered:
        if span.start < 0 or span.end <= span.start:
            continue
        if not merged or span.start > merged[-1].end:
            merged.append(span)
            continue
        previous = merged[-1]
        categories = sorted(set(previous.category.split("+") + span.category.split("+")))
        status = "validated" if previous.validation_status == span.validation_status == "validated" else "review_required"
        merged[-1] = MaskedSensitiveSpan(
            previous.start,
            max(previous.end, span.end),
            "+".join(categories),
            status,
        )
    return merged


def mask_sensitive_content(
    text: str,
    identity_matcher: SensitiveIdentityMatcher | None = None,
    known_spans: Iterable[MaskedSensitiveSpan] = (),
) -> tuple[str, list[MaskedSensitiveSpan]]:
    """Mask patterns and classified identity mentions without changing offsets.

    Block masks preserve Python character indices for later span validation. This
    is deterministic risk reduction, not a guarantee that all sensitive content
    has been found.
    """
    spans = [
        MaskedSensitiveSpan(item.start, item.end, item.category, item.validation_status)
        for item in detect_sensitive_spans(text)
    ]
    spans.extend(
        span for span in known_spans
        if 0 <= span.start < span.end <= len(text)
    )
    if identity_matcher is not None:
        spans.extend(identity_matcher.find(text))
    merged = merge_sensitive_spans(spans)
    masked = list(text)
    for span in merged:
        masked[span.start:span.end] = ["█"] * (span.end - span.start)
    return "".join(masked), merged
