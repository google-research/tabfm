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

import os
import sys

from absl import flags
from absl.testing import absltest
import orbax.checkpoint as ocp
from tabfm.src.jax import checkpointing

if not flags.FLAGS.is_parsed():
  flags.FLAGS(sys.argv[:1])


class CheckpointingTest(absltest.TestCase):

  def test_create_checkpoint_manager_writable_and_read_only(self):
    checkpoint_dir = self.create_tempdir().full_path
    manager = checkpointing.create_checkpoint_manager(
        checkpoint_dir, max_checkpoints=2, read_only=False
    )
    self.assertIsInstance(manager, ocp.CheckpointManager)
    self.assertEqual(
        str(manager.directory), os.path.join(checkpoint_dir, "orbax")
    )
    self.assertTrue(os.path.isdir(manager.directory))

    ro_manager = checkpointing.create_checkpoint_manager(
        checkpoint_dir, read_only=True
    )
    self.assertIsInstance(ro_manager, ocp.CheckpointManager)
    self.assertEqual(
        str(ro_manager.directory), os.path.join(checkpoint_dir, "orbax")
    )


if __name__ == "__main__":
  absltest.main()
