"""Reference Multinomial Naive Bayes written from scratch (for study and verification).
The app itself uses scikit-learn's MultinomialNB; this class mirrors its logic."""
import math
from collections import Counter


class SimpleMultinomialNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, docs, labels):
        """docs: list of token lists; labels: list of class names."""
        self.classes_ = sorted(set(labels))
        n_docs = len(labels)
        docs_per_class = Counter(labels)                                  # O(N)
        self.log_prior_ = {c: math.log(docs_per_class[c] / n_docs) for c in self.classes_}

        word_counts = {c: Counter() for c in self.classes_}
        for tokens, label in zip(docs, labels):                           # O(total tokens)
            word_counts[label].update(tokens)
        self.vocab_ = {w for counts in word_counts.values() for w in counts}
        v = len(self.vocab_)

        self.log_likelihood_ = {}                                         # O(C * V)
        for c in self.classes_:
            denominator = sum(word_counts[c].values()) + self.alpha * v
            self.log_likelihood_[c] = {
                w: math.log((word_counts[c][w] + self.alpha) / denominator)
                for w in self.vocab_
            }
        return self

    def predict_one(self, tokens):
        known = [w for w in tokens if w in self.vocab_]                   # k known words
        scores = {
            c: self.log_prior_[c] + sum(self.log_likelihood_[c][w] for w in known)
            for c in self.classes_                                        # O(C * k)
        }
        return max(scores, key=scores.get)                                # O(C)
