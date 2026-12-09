# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression tests for invalid TabFM model dimensions."""

import importlib

import pytest


@pytest.fixture(params=["pytorch", "jax"])
def construct(request):
  if request.param == "jax":
    pytest.importorskip("jax")
    pytest.importorskip("flax")
    from flax import nnx
  else:
    pytest.importorskip("torch")
  model = importlib.import_module(f"tabfm.src.{request.param}.model")

  def build(**kwargs):
    defaults = dict(
        embed_dim=16,
        max_classes=4,
        col_num_blocks=1,
        col_nhead=2,
        col_num_inds=4,
        row_num_blocks=1,
        row_nhead=2,
        row_num_cls=2,
        icl_num_blocks=1,
        icl_nhead=2,
        ff_factor=2,
        feature_group_size=3,
    )
    if request.param == "jax":
      defaults.update(rngs=nnx.Rngs(0), feature_group=True)
      if "num_freq" in kwargs:
        kwargs["fourier_features_num_frequencies"] = kwargs.pop("num_freq")
    defaults.update(kwargs)
    return model.TabFM(**defaults)

  return build


@pytest.mark.parametrize("value", [0, -1])
@pytest.mark.parametrize(
    "name",
    [
        "embed_dim",
        "max_classes",
        "col_num_blocks",
        "col_nhead",
        "col_num_inds",
        "row_num_blocks",
        "row_nhead",
        "row_num_cls",
        "icl_num_blocks",
        "icl_nhead",
        "ff_factor",
        "feature_group_size",
        "num_freq",
    ],
)
def test_reject_nonpositive_dimensions(construct, name, value):
  expected = (
      "num_freq|fourier_features_num_frequencies"
      if name == "num_freq"
      else name
  )
  with pytest.raises(ValueError, match=expected):
    construct(**{name: value})


def test_valid_dimensions_construct_model(construct):
  assert construct() is not None


@pytest.mark.parametrize("value", [False, 1.5, "2"])
def test_positive_integer_validation(value):
  from tabfm.src import model_dimensions

  with pytest.raises(ValueError, match="embed_dim"):
    model_dimensions.validate_positive_dimensions(embed_dim=value)
