from typing import List
import numpy as np

def group_difference(scores_a: List[float], scores_b: List[float]) -> float:
    """Absolute mean difference between two score lists.

    Returns 0.0 if either list is empty.
    """
    if not scores_a or not scores_b:
        return 0.0
    return float(abs(np.mean(scores_a) - np.mean(scores_b)))