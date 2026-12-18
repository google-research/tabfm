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

"""Orbax checkpoint manager helpers for JAX TabFM."""

import os
import orbax.checkpoint as ocp


def create_checkpoint_manager(
    checkpoint_dir: str, max_checkpoints: int | None = None, read_only: bool = False
) -> ocp.CheckpointManager:
  """Creates an Orbax CheckpointManager rooted at `checkpoint_dir/orbax`."""
  if read_only:
    options = ocp.CheckpointManagerOptions(read_only=True)
    return ocp.CheckpointManager(
        os.path.join(checkpoint_dir, "orbax"), options=options
    )
  options = ocp.CheckpointManagerOptions(
      max_to_keep=max_checkpoints,
      create=True,
      async_options=ocp.options.AsyncOptions(timeout_secs=1800),
  )
  return ocp.CheckpointManager(
      os.path.join(checkpoint_dir, "orbax"),
      options=options,
  )
