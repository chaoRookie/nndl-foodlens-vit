import math
import re
import unicodedata
from collections import Counter


def words(text):
    ascii_text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return tuple(re.findall("[a-z0-9]+", ascii_text))


class Names:
    def __init__(self, categories, aliases=None):
        self.names = {}
        for cat in categories:
            for name in [cat, *(aliases or {}).get(cat, [])]:
                key = words(name)
                if not key or self.names.setdefault(key, cat) != cat:
                    raise ValueError(name)
        self.width = max(map(len, self.names))

        self.ambiguous = set()

    def screen(self, pairs):
        for text, cat in pairs:
            if self.classify(text, cat) == "wrong":
                self.ambiguous.add((cat, self.matches(text)[0][0]))

    def matches(self, text):
        tokens = words(text)
        main = re.split(r"\b(?:with|topped|beside|alongside|accompanied|garnished|served|next to)\b", " ".join(tokens))[0].split()
        found = []
        i = 0
        while i < len(main):
            for size in range(min(self.width, len(main) - i), 0, -1):
                key = tuple(main[i:i + size])
                if key in self.names:
                    found.append(self.names[key])
                    i += size
                    break
            else:
                i += 1
        return found, main

    def classify(self, text, cat):
        if set(words(text)) & {"not", "without", "no", "or", "instead", "unlike"}:
            return "unknown"
        found, main = self.matches(text)
        if len(set(found)) > 1:
            return "unknown"
        if found and found[0] == cat:
            return "correct"
        target = words(cat)
        if found:
            other = words(found[0])
            if set(other) & set(target) or (cat, found[0]) in self.ambiguous or "and" in main:
                return "unknown"
            return "wrong"
        if set(main) & (set(target) | {"food", "meal", "dish", "snack"}):
            return "generic"
        return "missing" if not main or set(main) <= {"a", "on", "the", "table", "plate", "bowl", "some"} else "unknown"

    def score(self, text, cat):
        return {"correct": 1, "wrong": -1}.get(self.classify(text, cat), 0)


def grams(text):
    tokens = text.split()
    return Counter(tuple(tokens[i:i + n]) for n in range(1, 5) for i in range(len(tokens) - n + 1))


class Cider:
    def __init__(self, references):
        df = Counter()
        for ref in references.values():
            df.update(grams(ref).keys())
        self.default = math.log(len(references))
        self.idf = {k: self.default - math.log(v) for k, v in df.items()}
        self.refs = {k: self.vector(v) for k, v in references.items()}

    def vector(self, text):
        weights = {k: count * self.idf.get(k, self.default) for k, count in grams(text).items()}
        norm = [0.] * 5
        for key, val in weights.items():
            norm[len(key)] += val * val
        return weights, [math.sqrt(x) for x in norm], max(0, len(text.split()) - 1)

    def __call__(self, idx, sentence):
        ref, rn, length = self.refs[idx]
        hyp, hn, size = self.vector(sentence)
        sim = 0.
        for key, val in hyp.items():
            n = len(key)
            if key in ref and rn[n] and hn[n]:
                sim += min(val, ref[key]) * ref[key] / (rn[n] * hn[n])
        return 2.5 * sim * math.exp(-((size - length) ** 2) / 72)
