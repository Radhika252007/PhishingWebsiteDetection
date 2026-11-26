from __future__ import annotations

from collections.abc import Sequence


PHISHING_LABEL = 0


def interpret_prediction(
    prediction: int,
    classes: Sequence[int],
    probabilities: Sequence[float],
) -> tuple[bool, float]:
    phishing_index = list(classes).index(PHISHING_LABEL)
    return prediction == PHISHING_LABEL, float(probabilities[phishing_index])
