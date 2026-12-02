"""Complétion de mots par lexique et modèle bigramme hors ligne."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable


PACKAGE_DIR = Path(__file__).parent
LEXICON_PATH = PACKAGE_DIR / "words_en.txt"
PHRASES_PATH = PACKAGE_DIR / "phrases_en.txt"
TOKEN_PATTERN = re.compile(r"[a-z]+")


class BigramLanguageModel:
    """Classer des candidats selon leur fréquence et leur mot précédent.

    Les probabilités sont estimées à partir d'un petit corpus local de phrases.
    Un lissage add-alpha permet de garder un score pour les enchaînements absents.
    """

    def __init__(self, phrases: Iterable[str], alpha: float = 2.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha
        self.unigrams: Counter[str] = Counter()
        self.bigrams: Counter[tuple[str, str]] = Counter()
        self.context_totals: Counter[str] = Counter()

        for phrase in phrases:
            tokens = TOKEN_PATTERN.findall(phrase.lower())
            self.unigrams.update(tokens)
            for previous, current in zip(tokens, tokens[1:]):
                self.bigrams[(previous, current)] += 1
                self.context_totals[previous] += 1

        self.total_tokens = sum(self.unigrams.values())
        self.vocabulary_size = max(1, len(self.unigrams))
        if not self.total_tokens:
            raise ValueError("the phrase corpus contains no words")

    def score(self, word: str, previous_word: str | None = None) -> float:
        """Retourner log P(word) ou log P(word | previous_word), avec backoff."""
        word = word.lower()
        unigram_probability = (
            self.unigrams[word] + self.alpha
        ) / (self.total_tokens + self.alpha * self.vocabulary_size)

        if not previous_word:
            return math.log(unigram_probability)

        previous_word = previous_word.lower()
        previous_total = self.context_totals[previous_word]
        bigram_count = self.bigrams[(previous_word, word)]
        probability = (
            bigram_count + self.alpha * unigram_probability
        ) / (previous_total + self.alpha)
        return math.log(probability)

    def rank(self, words: Iterable[str], previous_word: str | None = None) -> list[str]:
        """Trier les mots candidats, en gardant l'ordre initial en cas d'égalité."""
        candidates = list(words)
        original_order = {word: index for index, word in enumerate(candidates)}
        return sorted(
            candidates,
            key=lambda word: (-self.score(word, previous_word), original_order[word]),
        )


class WordSuggester:
    """Proposer les meilleurs candidats du lexique pour le préfixe courant."""

    def __init__(self, words: Iterable[str] | None = None, limit: int = 3,
                 min_prefix: int = 2,
                 phrases: Iterable[str] | None = None) -> None:
        if limit < 1 or min_prefix < 1:
            raise ValueError("limit and min_prefix must be positive")
        if words is None:
            words = LEXICON_PATH.read_text(encoding="utf-8").splitlines()
        if phrases is None:
            phrases = PHRASES_PATH.read_text(encoding="utf-8").splitlines()

        # Le lexique définit les mots permis. Le modèle de langue ne peut ni inventer
        # un mot ni proposer un mot qui ne commence pas par les lettres épelées.
        cleaned: list[str] = []
        seen: set[str] = set()
        for word in words:
            normalized = word.strip().lower()
            if normalized.isalpha() and normalized not in seen:
                cleaned.append(normalized)
                seen.add(normalized)
        if not cleaned:
            raise ValueError("the prediction lexicon contains no valid words")

        self.words = tuple(cleaned)
        self.limit = limit
        self.min_prefix = min_prefix
        self.language_model = BigramLanguageModel(phrases)

    def suggestions(self, text: str) -> list[str]:
        """Filtrer par préfixe, puis classer selon le dernier mot complet."""
        if not text or text[-1].isspace():
            return []
        parts = text.lower().split()
        if not parts:
            return []

        prefix = parts[-1]
        if len(prefix) < self.min_prefix or not prefix.isalpha():
            return []

        previous_word = parts[-2] if len(parts) > 1 else None
        candidates = [
            word for word in self.words
            if word.startswith(prefix) and word != prefix
        ]
        ranked = self.language_model.rank(candidates, previous_word)
        return ranked[:self.limit]

    def accept(self, text: str, index: int) -> tuple[str, str]:
        """Remplacer le mot partiellement épelé par la suggestion sélectionnée."""
        choices = self.suggestions(text)
        if not 1 <= index <= len(choices):
            raise ValueError(f"suggestion index must be between 1 and {len(choices)}")
        before, separator, _partial = text.rpartition(" ")
        completed = choices[index - 1]
        return f"{before}{separator}{completed} ", completed
