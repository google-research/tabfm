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
import importlib.util
import tempfile
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized


class CheckpointRevisionTest(parameterized.TestCase):

  def _loader(self, backend):
    dependencies = ("jax", "flax", "orbax") if backend == "jax" else ("torch",)
    for dependency in dependencies:
      if importlib.util.find_spec(dependency) is None:
        self.skipTest(f"{dependency} is not installed")
    module = importlib.import_module(f"tabfm.src.{backend}.tabfm_v1_0_0")
    self.enterContext(mock.patch.object(module, "_LOAD_CACHE", {}))
    return module

  @parameterized.parameters("jax", "pytorch")
  def test_revision_forwarded_and_cached_separately(self, backend):
    loader = self._loader(backend)
    first = mock.Mock()
    second = mock.Mock()
    with mock.patch.object(
        loader.TabFM_HF, "from_pretrained", side_effect=[first, second]
    ) as download:
      self.assertIs(loader.load(revision="first-sha", dtype=None), first)
      self.assertIs(loader.load(revision="second-sha", dtype=None), second)
      self.assertIs(loader.load(revision="first-sha", dtype=None), first)

    self.assertEqual(download.call_count, 2)
    self.assertEqual(download.call_args_list[0].kwargs["revision"], "first-sha")
    self.assertEqual(
        download.call_args_list[1].kwargs["revision"], "second-sha"
    )
    self.assertTrue(
        all(
            call.args[0] == loader.HF_REPO_ID
            for call in download.call_args_list
        )
    )

  @parameterized.parameters("jax", "pytorch")
  def test_default_revision_remains_unpinned(self, backend):
    loader = self._loader(backend)
    with mock.patch.object(loader.TabFM_HF, "from_pretrained") as download:
      loader.load(dtype=None)
    self.assertIsNone(download.call_args.kwargs.get("revision"))

  @parameterized.parameters("jax", "pytorch")
  def test_revision_rejected_for_local_checkpoint(self, backend):
    loader = self._loader(backend)
    with tempfile.TemporaryDirectory() as checkpoint_path:
      with mock.patch.object(loader.TabFM_HF, "from_pretrained") as download:
        with self.assertRaisesRegex(ValueError, "remote checkpoints"):
          loader.load(
              checkpoint_path=checkpoint_path, revision="sha", dtype=None
          )
      download.assert_not_called()


if __name__ == "__main__":
  absltest.main()
