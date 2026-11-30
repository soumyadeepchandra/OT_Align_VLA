"""Step 0 mock test: utils/shapes.py spec matching, binding and error messages."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sot_vla.utils.shapes import ShapeError, check_dtype, check_shape


def test_binds_named_dims():
    t = torch.zeros(2, 5, 768)
    assert check_shape(t, "B T D") == {"B": 2, "T": 5, "D": 768}


def test_expected_sizes_enforced():
    t = torch.zeros(2, 5, 768)
    check_shape(t, "B T D", D=768)
    with pytest.raises(ShapeError, match="D=768"):
        check_shape(t, "B T D", D=512)


def test_rank_mismatch():
    with pytest.raises(ShapeError, match="rank"):
        check_shape(torch.zeros(2, 3), "B T D")


def test_repeated_name_must_agree():
    check_shape(torch.zeros(4, 4), "N N")
    with pytest.raises(ShapeError):
        check_shape(torch.zeros(4, 5), "N N")


def test_literals_and_wildcards():
    check_shape(np.zeros((3, 10, 7)), "N H 7")
    check_shape(np.zeros((3, 10, 7)), "N _ 7")
    with pytest.raises(ShapeError):
        check_shape(np.zeros((3, 10, 6)), "N H 7")


def test_ellipsis():
    assert check_shape(torch.zeros(2, 3, 4, 8), "... D") == {"D": 8}
    assert check_shape(torch.zeros(8), "... D") == {"D": 8}
    assert check_shape(torch.zeros(2, 3, 4, 8), "B ... D") == {"B": 2, "D": 8}
    with pytest.raises(ShapeError):
        check_shape(torch.zeros(8), "B ... D")


def test_shared_dims_across_calls():
    dims = {}
    check_shape(torch.zeros(4, 10), "B N", dims=dims)
    check_shape(torch.zeros(4, 12), "B M", dims=dims)
    assert dims == {"B": 4, "N": 10, "M": 12}
    with pytest.raises(ShapeError):
        check_shape(torch.zeros(5, 12), "B M", dims=dims)


def test_no_shape_attribute():
    with pytest.raises(ShapeError):
        check_shape([1, 2, 3], "N")


def test_check_dtype():
    check_dtype(torch.zeros(2), (torch.float32,))
    with pytest.raises(ShapeError):
        check_dtype(torch.zeros(2, dtype=torch.float64), (torch.float32, torch.bfloat16))
