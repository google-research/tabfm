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

"""Offline tests for revision-aware pretrained model loading."""

import importlib
from unittest import mock

import pytest


@pytest.fixture(params=["jax", "pytorch"])
def loader(request):
  pytest.importorskip("jax" if request.param == "jax" else "torch")
  if request.param == "jax":
    pytest.importorskip("flax")
    pytest.importorskip("orbax.checkpoint")
  module = importlib.import_module(
      f"tabfm.src.{request.param}.tabfm_v1_0_0"
  )
  with mock.patch.object(module, "_LOAD_CACHE", {}):
    yield module


def test_revision_forwarded_and_cached_separately(loader):
  first = mock.Mock()
  second = mock.Mock()
  with mock.patch.object(
      loader.TabFM_HF, "from_pretrained", side_effect=[first, second]
  ) as download:
    assert loader.load(revision="first-sha", dtype=None) is first
    assert loader.load(revision="second-sha", dtype=None) is second
    assert loader.load(revision="first-sha", dtype=None) is first

  assert download.call_count == 2
  assert download.call_args_list[0].kwargs["revision"] == "first-sha"
  assert download.call_args_list[1].kwargs["revision"] == "second-sha"
  assert all(call.args[0] == loader.HF_REPO_ID for call in download.call_args_list)


def test_default_revision_remains_unpinned(loader):
  with mock.patch.object(loader.TabFM_HF, "from_pretrained") as download:
    loader.load(dtype=None)
  assert download.call_args.kwargs.get("revision") is None


def test_revision_rejected_for_local_checkpoint(loader, tmp_path):
  with mock.patch.object(loader.TabFM_HF, "from_pretrained") as download:
    with pytest.raises(ValueError, match="remote checkpoints"):
      loader.load(checkpoint_path=str(tmp_path), revision="sha", dtype=None)
  download.assert_not_called()
