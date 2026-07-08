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

"""Gravity-compensation helper for OpenArm v1.0 using PyKDL (C++-style logic).

This implementation mirrors the C++ logic in openarm_teleop:
  - Uses v1.0 URDF (matches physical hardware)
  - Does NOT apply joint offsets (motor_q - offset)
  - Directly uses motor positions as URDF joint positions
  - Uses PyKDL ChainDynParam with gravity vector (0, 0, -9.81)

Key difference from gravity_v1.py:
  - NO offset subtraction before gravity calculation
  - This matches the C++ Dynamics::GetGravity() behavior

Use this for v1.0 hardware to get identical behavior to teleop C++.
"""

import os

import numpy as np

# Default v1.0 URDF path (simplified, no meshes, compatible with KDL)
_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_URDF = os.environ.get(
    "OPENARM_V1_URDF",
    os.path.join(_MODULE_DIR, "assets", "openarm_v1.0.urdf"),
)

# Motor index -> OpenArm joint (same as gravity.py)
#   0:J1(base yaw) 1:J2(shoulder) 2:J3 3:J4(elbow) 4:J5 5:J6 6:J7 7:gripper
ARM_MOTOR_INDEXES = list(range(7))  # J1..J7 (gripper at index 7 has no gravity)


class GravityCompensatorV1KDL:
    """Per-joint gravity torque G(q) using v1.0 URDF via PyKDL (C++-style logic).

    This matches the C++ Dynamics::GetGravity() behavior for v1.0 hardware:
    1. Directly uses motor positions as joint positions (NO offset subtraction)
    2. Uses PyKDL ChainDynParam with gravity vector (0, 0, -9.81)
    3. Returns 8-vector [J1..J7, gripper] with gripper = 0

    The v1.0 URDF already accounts for all coordinate transformations
    (joint origins, axis orientations), so no offset subtraction is needed.
    """

    def __init__(self, urdf_path: str = DEFAULT_URDF):
        from urdf_parser_py.urdf import URDF
        import PyKDL

        self._urdf_path = urdf_path
        self._kdl = PyKDL

        if not os.path.isfile(urdf_path):
            raise FileNotFoundError(f"URDF not found: {urdf_path}")

        self._urdf = URDF.from_xml_file(urdf_path)

        # Build KDL chains for left and right arms
        self._chains: dict[str, PyKDL.Chain] = {}
        self._dyn_params: dict[str, PyKDL.ChainDynParam] = {}

        for side in ("left", "right"):
            chain = PyKDL.Chain()
            side_joints = [j for j in self._urdf.joints if f"openarm_{side}_joint" in j.name]
            side_joints.sort(key=lambda j: int(j.name.split("joint")[1].split("_")[0]) if "joint" in j.name else 999)

            for j in side_joints:
                origin_xyz = j.origin.xyz if j.origin else [0, 0, 0]
                origin_rpy = j.origin.rpy if j.origin else [0, 0, 0]

                if j.type == "revolute":
                    # Determine joint type from axis
                    if abs(j.axis[2]) > 0.9:
                        joint_type = PyKDL.Joint.RotZ
                    elif abs(j.axis[1]) > 0.9:
                        joint_type = PyKDL.Joint.RotY
                    elif abs(j.axis[0]) > 0.9:
                        joint_type = PyKDL.Joint.RotX
                    else:
                        joint_type = PyKDL.Joint.RotAxis(PyKDL.Vector(*j.axis))

                    joint = PyKDL.Joint(j.name, joint_type)
                    origin = PyKDL.Frame(
                        PyKDL.Rotation.RPY(*origin_rpy),
                        PyKDL.Vector(*origin_xyz)
                    )

                elif j.type == "fixed":
                    joint = PyKDL.Joint(j.name, PyKDL.Joint.Fixed)
                    origin = PyKDL.Frame(
                        PyKDL.Rotation.RPY(*origin_rpy),
                        PyKDL.Vector(*origin_xyz)
                    )
                else:
                    continue  # Skip prismatic joints (fingers)

                # Get child link inertia
                child_link = next((l for l in self._urdf.links if l.name == j.child), None)
                inertia = PyKDL.RigidBodyInertia(0.0)
                if child_link and child_link.inertial:
                    inertial_origin = child_link.inertial.origin.xyz if child_link.inertial.origin else [0, 0, 0]
                    inertia = PyKDL.RigidBodyInertia(
                        child_link.inertial.mass,
                        PyKDL.Vector(*inertial_origin),
                        PyKDL.RotationalInertia(
                            child_link.inertial.inertia.ixx,
                            child_link.inertial.inertia.iyy,
                            child_link.inertial.inertia.izz,
                            child_link.inertial.inertia.ixz,
                            child_link.inertial.inertia.iyz,
                            child_link.inertial.inertia.ixy,
                        )
                    )

                chain.addSegment(PyKDL.Segment(j.child, joint, origin, inertia))

            self._chains[side] = chain

            # Create dynamics solver (gravity vector: 0, 0, -9.81)
            # Matches C++: KDL::Vector(0, 0.0, -9.81) in dynamics.cpp:63
            gravity_vector = PyKDL.Vector(0, 0, -9.81)
            self._dyn_params[side] = PyKDL.ChainDynParam(chain, gravity_vector)

    def gravity(self, side: str, positions: np.ndarray) -> np.ndarray:
        """Return the 8-vector gravity torque (motor order, Nm).

        C++-STYLE LOGIC (no offset applied):
        - positions is used directly as URDF joint positions
        - NO motor->URDF offset subtraction
        - This matches openarm_teleop/src/controller/dynamics.cpp:68-81

        Args:
            side: "left" or "right"
            positions: 8-vector of motor positions (J1..J7 + gripper)

        Returns:
            8-vector of gravity torques (J1..J7 + gripper), gripper is always 0
        """
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")

        chain = self._chains[side]
        dyn_param = self._dyn_params[side]

        # Build joint array - DIRECTLY use motor positions (C++ style)
        # C++: q_(i) = motor_position[i] (dynamics.cpp:74)
        # NO offset subtraction - the v1.0 URDF accounts for coordinate transforms
        q = self._kdl.JntArray(chain.getNrOfJoints())
        for i in ARM_MOTOR_INDEXES:
            q[i] = float(positions[i])  # Direct assignment, no offset!

        # Compute gravity using KDL
        # C++: solver->JntToGravity(q_, gravity_forces) (dynamics.cpp:77)
        gravity_torques = self._kdl.JntArray(chain.getNrOfJoints())
        dyn_param.JntToGravity(q, gravity_torques)

        # Convert to 8-vector (add gripper = 0)
        tau = np.zeros(8, dtype=np.float64)
        for i in ARM_MOTOR_INDEXES:
            tau[i] = float(gravity_torques[i])
        # tau[7] (gripper) stays 0

        return tau


# Alias for compatibility with existing import patterns
GravityCompensator = GravityCompensatorV1KDL
