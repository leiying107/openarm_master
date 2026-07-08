# Copyright 2026 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Gravity-compensation helper for OpenArm v1.0 using MuJoCo (C++ style).

This implementation mirrors the C++ logic in:
  openarm_teleop/control/gravity_compasation.cpp
  openarm_teleop/src/controller/dynamics.cpp

Key differences from gravity.py:
  - Uses MuJoCo (lighter than PyKDL + urdf_parser_py)
  - Does NOT apply joint offsets (direct motor positions, like C++)
  - Designed for OpenArm v1.0 hardware with /tmp/v1_simple.urdf

The v1.0 URDF structure:
  - Root link: openarm_body_link0
  - Left arm chain: openarm_body_link0 → openarm_left_joint1..7 → openarm_left_hand
  - Right arm chain: openarm_body_link0 → openarm_right_joint1..7 → openarm_right_hand

Usage in main.py:
    from dora_openarm_leader.gravity_v1_simple import GravityCompensator
    comp = GravityCompensator()
    tau = comp.gravity("right", motor_positions)
"""

import os

import numpy as np

# V1.0 URDF path (simplified, no meshes)
DEFAULT_URDF = "/tmp/v1_simple.urdf"

# Motor index -> OpenArm joint
#   0:J1(yaw) 1:J2(shoulder) 2:J3 3:J4(elbow) 4:J5 5:J6 6:J7 7:gripper
ARM_MOTOR_INDEXES = list(range(7))  # J1..J7 (gripper at index 7 has no gravity)


class GravityCompensator:
    """Per-joint gravity torque G(q) using MuJoCo (C++-style, v1.0).

    This exactly mirrors the C++ Dynamics::GetGravity() behavior:
    1. Uses MuJoCo (lighter dependency, no urdf_parser_py needed)
    2. Directly uses motor positions as joint positions (NO offset subtraction)
    3. Gravity vector: (0, 0, -9.81) m/s^2 (matches C++ dynamics.cpp:63)
    4. Returns 8-vector [J1..J7, gripper] with gripper = 0

    The v1.0 URDF chain structure:
      - Left:  openarm_body_link0 → openarm_left_joint1..7 → hand
      - Right: openarm_body_link0 → openarm_right_joint1..7 → hand
    """

    def __init__(self, urdf_path: str = DEFAULT_URDF):
        import mujoco

        self._mj = mujoco
        self._urdf_path = urdf_path

        if not os.path.isfile(urdf_path):
            raise FileNotFoundError(f"URDF not found: {urdf_path}")

        # Load URDF directly with MuJoCo
        with open(urdf_path, "r", encoding="utf-8") as f:
            xml = f.read()

        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        # Cache qpos/dof addresses of openarm_{side}_joint1..7 per arm
        self._qposadr: dict[str, list[int]] = {}
        self._dofadr: dict[str, list[int]] = {}

        for side in ("left", "right"):
            qa, da = [], []
            for k in range(1, 8):
                jid = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, f"openarm_{side}_joint{k}"
                )
                if jid < 0:
                    raise RuntimeError(
                        f"joint openarm_{side}_joint{k} not found in {urdf_path}"
                    )
                qa.append(int(self.model.jnt_qposadr[jid]))
                da.append(int(self.model.jnt_dofadr[jid]))
            self._qposadr[side] = qa
            self._dofadr[side] = da

    def gravity(self, side: str, positions: np.ndarray) -> np.ndarray:
        """Return the 8-vector gravity torque (motor order, Nm).

        C++-STYLE LOGIC (no offset applied):
        - positions is used directly as URDF joint positions
        - NO motor->URDF offset subtraction (like C++ Dynamics::GetGravity)

        This mirrors dynamics.cpp:68-81:
            for (i = 0; i < njoints; i++) {
                q_(i) = motor_position[i];  // Direct use, no offset
            }
            solver->JntToGravity(q_, gravity_forces);

        Args:
            side: "left" or "right"
            positions: 8-vector of motor positions (J1..J7 + gripper) in radians

        Returns:
            8-vector of gravity torques (J1..J7 + gripper), gripper is always 0
        """
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")

        m, d = self.model, self.data
        qa = self._qposadr[side]
        da = self._dofadr[side]

        # Set all joints to zero, then set this arm's joints
        # C++ style: DIRECTLY use motor positions (no offset subtraction)
        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        for i in ARM_MOTOR_INDEXES:
            d.qpos[qa[i]] = float(positions[i])  # NO offset subtraction!

        # Forward kinematics to compute qfrc_bias
        # At zero velocity, qfrc_bias = G(q) (gravity torque)
        self._mj.mj_forward(m, d)

        # Extract gravity torques
        tau = np.zeros(8, dtype=np.float64)
        for i in ARM_MOTOR_INDEXES:
            tau[i] = float(d.qfrc_bias[da[i]])
        # tau[7] (gripper) stays 0

        return tau
