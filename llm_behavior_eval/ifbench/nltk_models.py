"""The NLTK models the IFBench checkers use, loaded from the pinned data folder.

The upstream checkers call ``nltk.sent_tokenize``, ``nltk.word_tokenize``,
``nltk.pos_tag`` and ``nltk.corpus.stopwords``, which look their data up on
``nltk.data.path`` and keep what they first loaded for the life of the
process. A run could then score with a different copy of the data: one found
earlier on the path, or one another caller loaded before the scorer existed.
Here the vendored checkers call the functions below instead, and ``load``
reads each pinned package from its folder by path when the scorer is built,
so a missing, refused or unreadable package fails the run before any sample
is generated.

The functions reproduce NLTK's own: ``word_tokenize`` is ``sent_tokenize``
followed by NLTK's Treebank word tokenizer, and ``pos_tag`` is the averaged
perceptron tagger for English.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import nltk
from nltk.corpus.reader import WordListCorpusReader
from nltk.tag.perceptron import PerceptronTagger
from nltk.tokenize import NLTKWordTokenizer
from nltk.tokenize.punkt import PunktSentenceTokenizer, load_punkt_params

SENTENCES = "tokenizers/punkt_tab"
STOPWORDS = "corpora/stopwords"
TAGGER = "taggers/averaged_perceptron_tagger_eng"

_WORDS = NLTKWordTokenizer()


class NotLoadedError(RuntimeError):
    """A checker needed an NLTK package before ``load`` read it."""


_loaded: dict[str, object] = {}


def _find(root: Path, resource: str) -> nltk.data.PathPointer:
    return nltk.data.find(resource, paths=[str(root)])


def _sentences(root: Path) -> PunktSentenceTokenizer:
    params = load_punkt_params(_find(root, f"{SENTENCES}/english/"))
    return PunktSentenceTokenizer(params)


def _stopwords(root: Path) -> list[str]:
    reader = WordListCorpusReader(_find(root, STOPWORDS), ["english"], encoding="utf8")
    return reader.words("english")


def _tagger(root: Path) -> PerceptronTagger:
    return PerceptronTagger(lang="eng", loc=_find(root, f"{TAGGER}/"))


LOADERS: dict[str, Callable[[Path], object]] = {
    SENTENCES: _sentences,
    STOPWORDS: _stopwords,
    TAGGER: _tagger,
}
"""How each pinned NLTK package is read, by its resource path."""


def load(root: Path, resources: Sequence[str]) -> None:
    """Read ``resources`` from ``root`` and use them from now on.

    ``root`` is also added to ``nltk.data.path``: NLTK only reads models from
    folders on that path.

    Raises:
        RuntimeError: A package is missing, refused by NLTK's path checks (a
            folder or file that another user can write, for example) or
            unreadable.
    """
    folder = str(root)
    if folder not in nltk.data.path:
        nltk.data.path.append(folder)
    loaded: dict[str, object] = {}
    for resource in resources:
        try:
            loaded[resource] = LOADERS[resource](root)
        except (LookupError, OSError, ValueError) as error:
            raise RuntimeError(
                f"IFBench could not load the NLTK package {resource} from {root}: "
                f"{error}"
            ) from error
    global _loaded  # noqa: PLW0603 (one set of models per process, swapped whole)
    _loaded = loaded


def _model(resource: str) -> object:
    try:
        return _loaded[resource]
    except KeyError:
        raise NotLoadedError(
            f"IFBench's NLTK package {resource} is not loaded; "
            "the IFBench scorer loads it"
        ) from None


def sent_tokenize(text: str) -> list[str]:
    """``nltk.sent_tokenize(text)`` with the pinned English Punkt model."""
    tokenizer = cast("PunktSentenceTokenizer", _model(SENTENCES))
    return tokenizer.tokenize(text)


def word_tokenize(text: str) -> list[str]:
    """``nltk.word_tokenize(text)`` with the pinned English Punkt model."""
    return [
        token for sentence in sent_tokenize(text) for token in _WORDS.tokenize(sentence)
    ]


def pos_tag(tokens: list[str]) -> list[tuple[str, str]]:
    """``nltk.pos_tag(tokens)`` with the pinned English tagger."""
    if isinstance(tokens, str):
        raise TypeError("tokens: expected a list of strings, got a string")
    tagger = cast("PerceptronTagger", _model(TAGGER))
    return cast("list[tuple[str, str]]", tagger.tag(tokens))


def english_stopwords() -> list[str]:
    """``nltk.corpus.stopwords.words("english")`` from the pinned corpus."""
    return cast("list[str]", _model(STOPWORDS))
