

#!/usr/bin/env python3
"""
enable_openarm.py — OpenArm 使能脚本 (只使能, 不运动)

作用:
    只发使能帧，不回零，不发 MIT 控制。
    电机进入使能状态后抱住当前位置。

用法:
    python3 enable_openarm.py enable can_slot1_ch0
    python3 enable_openarm.py enable can_slot1_ch0 can_slot1_ch1

    python3 enable_openarm.py disable can_slot1_ch0
    python3 enable_openarm.py disable can_slot1_ch0 can_slot1_ch1

也可以直接输入编号:
    python3 enable_openarm.py enable 0
    python3 enable_openarm.py enable 0 1

上面等价于:
    0 -> can_slot1_ch0
    1 -> can_slot1_ch1

跳过 CAN 拉起:
    python3 enable_openarm.py --no-can enable can_slot1_ch0
    python3 enable_openarm.py --no-can enable 0 1
"""

import sys
import time
import subprocess

from openarm_can import OpenArm, CallbackMode, MotorType


# ── 与 openarm_hardware DEFAULT_* 一致 ─────────────────────────
ARM_TYPES = [
    MotorType.DM8009,
    MotorType.DM8009,
    MotorType.DM4340,
    MotorType.DM4340,
    MotorType.DM4310,
    MotorType.DM4310,
    MotorType.DM4310,
]

ARM_SEND_IDS = [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07]
ARM_RECV_IDS = [0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17]

GRIPPER_TYPE = MotorType.DM4310
GRIPPER_SEND_ID = 0x08
GRIPPER_RECV_ID = 0x18

CAN_FD = True


def normalize_can_name(value):
    """
    支持两种输入:
        can_slot1_ch0 -> can_slot1_ch0
        0             -> can_slot1_ch0
        1             -> can_slot1_ch1
    """
    value = value.strip()

    if value.startswith("can"):
        return value

    if value.isdigit():
        return f"can_slot1_ch{value}"

    if value.startswith("ch") and value[2:].isdigit():
        return f"can_slot1_{value}"

    return value


def bringup_can(iface):
    """CAN-FD 1M/5M 拉起。"""
    subprocess.run(
        ["sudo", "ip", "link", "set", iface, "down"],
        stderr=subprocess.DEVNULL,
    )

    r = subprocess.run(
        [
            "sudo",
            "ip",
            "link",
            "set",
            iface,
            "up",
            "type",
            "can",
            "bitrate",
            "1000000",
            "dbitrate",
            "5000000",
            "fd",
            "on",
            "restart-ms",
            "1",
        ]
    )

    return r.returncode == 0


def make(iface):
    """构造 OpenArm 并初始化 7 关节 + 夹爪。"""
    oa = OpenArm(iface, CAN_FD)
    oa.init_arm_motors(ARM_TYPES, ARM_SEND_IDS, ARM_RECV_IDS)
    oa.init_gripper_motor(GRIPPER_TYPE, GRIPPER_SEND_ID, GRIPPER_RECV_ID)
    return oa


def enable_arm(name, iface):
    """只使能，不回零，不运动。"""
    oa = make(iface)
    oa.set_callback_mode_all(CallbackMode.STATE)
    oa.enable_all()
    time.sleep(0.1)
    oa.recv_all()
    print(f"  [{name}] {iface}: 已使能 7关节+夹爪，未发 MIT 控制，不运动")


def disable_arm(name, iface):
    """连发 3 次失能。"""
    oa = make(iface)

    for _ in range(3):
        oa.disable_all()
        time.sleep(0.1)
        oa.recv_all()

    print(f"  [{name}] {iface}: 已失能")


def print_help():
    print(__doc__)


def main():
    argv = sys.argv[1:]

    do_can = True
    if "--no-can" in argv:
        do_can = False
        argv.remove("--no-can")

    if not argv or argv[0] in ("-h", "--help", "help"):
        print_help()
        return

    cmd = argv[0]

    if cmd not in ("enable", "disable"):
        print(f"未知命令: {cmd}")
        print("请使用 enable 或 disable")
        return

    can_args = argv[1:]

    if not can_args:
        print("没有输入 CAN 口。")
        print("例如:")
        print("  python3 enable_openarm.py enable can_slot1_ch0")
        print("  python3 enable_openarm.py enable can_slot1_ch0 can_slot1_ch1")
        print("  python3 enable_openarm.py enable 0 1")
        return

    if len(can_args) > 2:
        print("最多只能输入两个 CAN 口。")
        print("例如:")
        print("  python3 enable_openarm.py enable 0")
        print("  python3 enable_openarm.py enable 0 1")
        return

    targets = {}
    for item in can_args:
        iface = normalize_can_name(item)
        targets[iface] = iface

    if do_can:
        print("拉起 CAN 口...")
        for iface in targets.values():
            ok = bringup_can(iface)
            print(f"  {iface}: {'OK' if ok else '失败'}")

    print(f"=== {cmd}，只使能/失能，不回零 ===")

    fn = enable_arm if cmd == "enable" else disable_arm

    for name, iface in targets.items():
        try:
            fn(name, iface)
        except Exception as e:
            print(f"  [{name}] {iface}: 出错 {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()