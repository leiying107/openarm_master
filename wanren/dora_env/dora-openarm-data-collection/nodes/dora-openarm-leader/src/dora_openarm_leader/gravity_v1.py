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

"""Gravity-compensation helper for the OpenArm v1.0 leader.

Loads the OpenArm v1.0 URDF and uses PyKDL to compute per-joint gravity
torque G(q). This is an alternative to gravity.py that uses KDL instead of
MuJoCo, specifically for v1.0 hardware.

Interface is compatible with gravity.py:
    - GravityCompensator class with same API
    - gravity(side, positions) returns 8-vector (J1..J7 + gripper)
    - Applies motor->URDF joint offsets internally
"""

import os

import numpy as np

# Default v1.0 URDF path (simplified, no meshes, compatible with KDL)
# Get the directory of this file
_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_URDF = os.environ.get(
    "OPENARM_V1_URDF",
    os.path.join(_MODULE_DIR, "assets", "openarm_v1.0.urdf"),
)

# The motor encoder zero does NOT coincide with the URDF joint zero.
# openarm_driver maps motor->URDF as: urdf_q = motor_q - joint_offset
# Gravity is a function of the absolute URDF joint angle, so we subtract
# these offsets before evaluating G(q).
#
# For v1.0, the offsets are different from v2.0 and may need calibration.
# Use environment variable OPENARM_V1_USE_OFFSETS=false to disable offsets.
_DRIVER_CONFIG_CANDIDATES = [
    os.environ.get("OPENARM_DRIVER_CONFIG", ""),
    "/usr/local/lib/python3.10/dist-packages/openarm_driver/config.yaml",
]
_FALLBACK_JOINT_OFFSETS = {
    "right_arm": [0.0, -0.506145, 1.570796, 0.0, 0.0, 0.331612, -1.570796, 0.0],
    "left_arm": [0.0, 0.506145, -1.570796, -1.345329, 0.0, -0.331612, 1.570796, 0.0],
}
# v1.0 zero offsets (motor zero = URDF zero)
_V1_ZERO_OFFSETS = {
    "right_arm": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "left_arm": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
}


def _load_joint_offsets() -> dict:
    """Load motor->URDF joint offsets per arm from openarm_driver config.yaml.

    Keys returned are ``left_arm`` / ``right_arm`` (8-vectors). Falls back to the
    hardcoded copy if the config file or PyYAML is unavailable.

    For v1.0, set OPENARM_V1_USE_OFFSETS=false to use zero offsets (motor zero = URDF zero).
    """
    # Check if offsets should be disabled for v1.0
    use_offsets = os.environ.get("OPENARM_V1_USE_OFFSETS", "true").lower() == "true"
    if not use_offsets:
        return {k: np.array(v, dtype=np.float64) for k, v in _V1_ZERO_OFFSETS.items()}

    for path in _DRIVER_CONFIG_CANDIDATES:
        if not path or not os.path.isfile(path):
            continue
        try:
            import yaml

            with open(path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            jo = cfg.get("joint_offsets")
            if jo and "left_arm" in jo and "right_arm" in jo:
                return {k: np.array(v, dtype=np.float64) for k, v in jo.items()}
        except Exception:
            continue
    return {k: np.array(v, dtype=np.float64) for k, v in _FALLBACK_JOINT_OFFSETS.items()}


# Motor index -> OpenArm joint. Mirrors MOTOR_TYPES in main.py:
#   0:J1(base yaw) 1:J2(shoulder pitch) 2:J3 3:J4(elbow) 4:J5 5:J6 6:J7 7:gripper
ARM_MOTOR_INDEXES = list(range(7))  # J1..J7 (gripper at index 7 has no gravity)


class GravityCompensatorV1:
    """Per-joint gravity torque G(q) from the v1.0 URDF via PyKDL."""

    def __init__(self, urdf_path: str = DEFAULT_URDF):
        from urdf_parser_py.urdf import URDF
        import PyKDL

        self._urdf_path = urdf_path
        self._kdl = PyKDL

        # Parse URDF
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
            gravity_vector = PyKDL.Vector(0, 0, -9.81)
            self._dyn_params[side] = PyKDL.ChainDynParam(chain, gravity_vector)

        # motor->URDF joint offsets (left_arm/right_arm keys -> left/right)
        offsets = _load_joint_offsets()
        self._offset = {
            "left": offsets["left_arm"],
            "right": offsets["right_arm"],
        }

    def gravity(self, side: str, positions: np.ndarray) -> np.ndarray:
        """Return the 8-vector gravity torque (motor order, Nm).

        ``positions`` is the 8-vector [J1..J7, gripper] in radians (**motor**
        order, as returned by ``motor.get_position()``). The motor->URDF joint
        offset is applied internally before evaluating G(q). The returned vector
        is laid out the same motor way; index 7 (gripper) is always 0.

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
        offset = self._offset[side]

        # Build joint array with motor->URDF offset applied
        q = self._kdl.JntArray(chain.getNrOfJoints())
        for i in ARM_MOTOR_INDEXES:
            q[i] = float(positions[i]) - float(offset[i])

        # Compute gravity
        gravity_torques = self._kdl.JntArray(chain.getNrOfJoints())
        dyn_param.JntToGravity(q, gravity_torques)

        # Convert to 8-vector (add gripper = 0)
        tau = np.zeros(8, dtype=np.float64)
        for i in ARM_MOTOR_INDEXES:
            tau[i] = float(gravity_torques[i])
        # tau[7] (gripper) stays 0

        return tau


# Alias for compatibility with gravity.py import pattern
GravityCompensator = GravityCompensatorV1
