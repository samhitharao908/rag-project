import pytest
import os
import numpy as np
from build_index import build_index, load_index
from query import search, _match_score, _rank_matches

def test_match_score():
    assert _match_score(0.0) == 0.0
    assert _match_score(1.0) == 0.5

def test_rank_matches():
    distances = np.array([1.0, 0.0], dtype=np.float32)
    indices = np.array([1, 0], dtype=np.int64)
    ranked = _rank_matches(distances, indices, 2)
    assert len(ranked) == 2
    # distance 1.0 score = 0.5, distance 0.0 score = 0.0
    # sorted by score reverse=True, so score 0.5 comes first (row 1)
    assert ranked[0][1] == 1
    assert ranked[1][1] == 0
