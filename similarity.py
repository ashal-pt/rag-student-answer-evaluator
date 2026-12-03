"""Small, dependency-free helpers for turning cosine similarity into a display."""
from math import sqrt


def cosine_similarity(first: list[float], second: list[float]) -> float:
    """Return cosine similarity for two vectors."""
    if len(first) != len(second):
        raise ValueError("Vectors must have the same length.")
    first_length = sqrt(sum(value * value for value in first))
    second_length = sqrt(sum(value * value for value in second))
    if first_length == 0 or second_length == 0:
        raise ValueError("Cannot compare an empty vector.")
    return sum(a * b for a, b in zip(first, second)) / (first_length * second_length)


def similarity_percentage(score: float) -> int:
    """Clamp cosine similarity to 0–100 for display, not as a grade."""
    return round(max(0.0, min(score, 1.0)) * 100)
