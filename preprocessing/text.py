"""Text normalisation, syllabification and tone extraction for Fongbe (JML-fon-speech-v1).

Conventions (documented in the audit):
- Unicode NFD; lower-case; Greek epsilon -> open e; ETH -> African D.
- Punctuation and quotes removed; elision apostrophes removed (words joined).
- Tone marks kept: acute (H), grave (L), caron (R, rising), circumflex (F, falling).
  A vowel without a mark gets the class U ("unmarked"); we do not impose a phonological
  value on it (see audit: grave marks are rare, so U mostly covers the non-high default).
- Other combining marks (cedilla, diaeresis, macron, dot below) are dropped (loanwords).
- Utterances with digits are flagged (`has_digit`) and excluded from train/eval.

Syllable / tone-bearing unit (TBU): optional consonant onset + ONE vowel (+ its tone)
+ a coda 'n' (nasalisation) when the 'n' is not followed by a vowel.
Vowel sequences (e.g. "lɛ́ɛ") give one TBU per vowel, as each vowel carries its own tone.
"""
import re
import unicodedata as ud

TONE_MARKS = {"́": "H", "̀": "L", "̌": "R", "̂": "F"}
TONES = ["H", "L", "R", "F", "U"]
VOWELS = set("aeiouɛɔ")
DROP_MARKS = {"̧", "̈", "̄", "̣"}
CHAR_MAP = {"ε": "ɛ", "ð": "ɖ", "œ": "oe"}
_PUNCT = re.compile(r"[^\w\s̀-ͯ]", re.UNICODE)


def normalize(s: str) -> str:
    s = ud.normalize("NFD", s).lower()
    s = "".join(CHAR_MAP.get(c, c) for c in s)
    s = ud.normalize("NFD", s)
    s = "".join(c for c in s if c not in DROP_MARKS)
    s = re.sub(r"['‘’‚]", "", s)  # elision apostrophes: join
    s = _PUNCT.sub(" ", s)
    s = s.replace("_", " ")
    # a tone mark must follow a vowel; drop stray marks
    out = []
    for c in s:
        if c in TONE_MARKS and (not out or out[-1] not in VOWELS):
            continue
        out.append(c)
    s = "".join(out)
    return re.sub(r"\s+", " ", s).strip()


def has_digit(s: str) -> bool:
    return any(ch.isdigit() for ch in s)


def strip_tones(s: str) -> str:
    return "".join(c for c in s if c not in TONE_MARKS)


def syllabify_word(w: str):
    """Return list of (segmental_syllable, tone) for one normalised word."""
    sylls, onset, i = [], "", 0
    n = len(w)
    while i < n:
        c = w[i]
        if c in VOWELS:
            tone = "U"
            j = i + 1
            while j < n and ud.combining(w[j]):
                if w[j] in TONE_MARKS:
                    tone = TONE_MARKS[w[j]]
                j += 1
            seg = onset + c
            # coda n: 'n' not followed by a vowel
            if j < n and w[j] == "n" and (j + 1 >= n or w[j + 1] not in VOWELS):
                seg += "n"
                j += 1
            sylls.append((seg, tone))
            onset = ""
            i = j
        else:
            onset += c
            i += 1
    if onset:  # trailing consonants (rare: loanwords, syllabic nasal)
        if sylls:
            s, t = sylls[-1]
            sylls[-1] = (s + onset, t)
        else:
            sylls.append((onset, "U"))
    return sylls


def syllabify(text: str):
    """Normalised text -> list of words, each a list of (syllable, tone)."""
    return [syllabify_word(w) for w in text.split()]


def toned_syllables(text: str):
    """Flat list of tone-marked syllable tokens, e.g. 'ná' -> 'na|H'. Word boundaries as '#'."""
    out = []
    for k, w in enumerate(syllabify(text)):
        if k:
            out.append("#")
        out += [f"{s}|{t}" for s, t in w]
    return out


def tone_sequence(text: str):
    return [t for w in syllabify(text) for _, t in w]


def base_syllables(text: str):
    return [s for w in syllabify(text) for s, _ in w]
