# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from __future__ import annotations

import argparse
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

def get_player_args(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--num_envs", type=int, default=2, help="Number of environments to simulate.")
    parser.add_argument("--env_spacing", type=int, default=5, help="Distance between environments in simulator.")
    parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
    parser.add_argument("--reference_motion_path", type=str, default=None, help="Path to the reference motion dataset.")
    parser.add_argument("--robot", type=str, choices=["h1", "h1_hand"], default="h1_hand", help="Robot used in environment")
    parser.add_argument("--distill_type", type=str, choices=["pulse", "dagger"], default="", help="distillation algorithm")
    parser.add_argument("--student_path", type=str, default=None, help="The path for the student policy.")
    parser.add_argument("--student_checkpoint", type=str, default=None, help="The exact checkpoint.")
    return parser