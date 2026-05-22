import bisect
import math


def log_compress(x: float) -> float:
    """
    Applies log(1 + x) compression to a numeric value.

    Clamps negative values to zero before applying the transform.
    This ensures monotonicity and prevents domain errors.

    Args:
        x: Input value to transform

    Returns:
        log(1 + max(0, x))
    """
    return math.log(1.0 + max(0.0, x))


def z_score(x: float, mu: float, sigma: float) -> float:
    """
    Standardizes a value using z-score normalization: (x - mu) / sigma.

    Returns 0.0 if sigma is 0 to avoid division by zero.

    Args:
        x: Value to standardize
        mu: Mean
        sigma: Standard deviation

    Returns:
        Standardized value, or 0.0 if sigma is 0
    """
    if sigma == 0.0:
        return 0.0
    return (x - mu) / sigma


def quantile_bucket(x: float, boundaries: list[float]) -> int:
    """
    Assigns a value to a quantile bucket based on precomputed boundaries.

    Uses bisect_right so values exactly on a boundary go into the higher bucket.
    Returns bucket index from 0 to len(boundaries) inclusive.

    Args:
        x: Value to bucket
        boundaries: Sorted list of boundary values (e.g., quantile thresholds)

    Returns:
        Bucket index (0 to len(boundaries))
    """
    return bisect.bisect_right(boundaries, x)


def vocab_lookup(token: str, vocab: dict[str, int]) -> int:
    """
    Maps a token to its vocabulary index.

    Returns 0 for unknown tokens (OOV default).

    Args:
        token: String token to look up
        vocab: Vocabulary mapping from token to index

    Returns:
        Vocabulary index, or 0 if token not found
    """
    return vocab.get(token, 0)
