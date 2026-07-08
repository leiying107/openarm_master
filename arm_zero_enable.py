#!/usr/bin/env python3
"""
arm_zero_enable.py — OpenArm 双臂控制脚本，不依赖 ROS

当前命令语义：

  enable   —— 使能 → 归零 → 不失能
  zero     —— 仅归零，要求电机之前已经使能
  disable  —— 仅失能
  setzero  —— 标定零位，把当前位姿写入电机为零点

双臂默认 CAN：

  right = can_slot1_ch1
  left  = can_slot1_ch0

重要说明：

  --arm both 时，左右臂顺序执行，不再并行执行。
  默认顺序：right → left

常用用法：

  # 双臂：使能 → 归零 → 不失能
  python3 arm_zero_enable.py enable --arm both

  # 双臂：仅失能
  python3 arm_zero_enable.py disable --arm both

  # 右臂：使能 → 归零 → 不失能
  python3 arm_zero_enable.py enable --arm right

  # 左臂：使能 → 归零 → 不失能
  python3 arm_zero_enable.py enable --arm left

  # 双臂：仅归零，要求之前已经使能
  python3 arm_zero_enable.py zero --arm both

  # 双臂：标定当前位姿为零位，标定前先手掰到目标零位
  python3 arm_zero_enable.py setzero --arm both

  # CAN 口已配好时跳过 ip link
  python3 arm_zero_enable.py enable --arm both --no-can

  # 不带夹爪
  python3 arm_zero_enable.py enable --arm both --no-gripper

  # 调整归零速度
  python3 arm_zero_enable.py enable --arm both --steps 200 --step-ms 10
"""

import sys
import time
import argparse
import subprocess
import traceback

from openarm_can import OpenArm, CallbackMode, MotorType, MITParam


# ─────────────────────────────────────────────────────────────
# 与 openarm_hardware 默认配置一致
# ─────────────────────────────────────────────────────────────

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

ARM_KP = [70.0, 70.0, 70.0, 60.0, 10.0, 10.0, 10.0]
ARM_KD = [2.75, 2.5, 2.0, 2.0, 0.7, 0.6, 0.5]

ZERO_POSITION = [0.0] * 7

GRIPPER_KP = 5.0
GRIPPER_KD = 0.1
GRIPPER_JOINT_0_POSITION = 0.044

ARM_DOF = 7
CAN_FD = True


# ─────────────────────────────────────────────────────────────
# 现场默认 CAN
# ─────────────────────────────────────────────────────────────

DEFAULT_RIGHT_IFACE = "can_slot2_ch1"
DEFAULT_LEFT_IFACE = "can_slot2_ch0"


# ─────────────────────────────────────────────────────────────
# 当前脚本创建过的 OpenArm 对象
# 异常 / Ctrl-C 时用于尽量失能
# ─────────────────────────────────────────────────────────────

_OPEN_ARMS = {}


def log(msg=""):
    print(msg, flush=True)


def register_openarm(label, oa):
    _OPEN_ARMS[label] = oa


def emergency_disable_all():
    if not _OPEN_ARMS:
        return

    log("")
    log(">> 异常或中断，尝试紧急失能本次脚本已经连接的机械臂...")

    for label, oa in list(_OPEN_ARMS.items()):
        try:
            log(f"  [{label}] emergency disable...")
            motor_disable(oa)
            log(f"  [{label}] emergency disable 完成")
        except Exception as e:
            log(f"  [{label}] 紧急失能失败: {e}")


# ─────────────────────────────────────────────────────────────
# CAN / OpenArm 初始化
# ─────────────────────────────────────────────────────────────

def bringup_can(iface):
    """
    CAN-FD 1M/5M 拉起。
    CAN 配置不跨重启，通常每次上电后都要执行。
    """
    subprocess.run(
        ["sudo", "ip", "link", "set", iface, "down"],
        stderr=subprocess.DEVNULL,
    )

    r = subprocess.run([
        "sudo", "ip", "link", "set", iface, "up", "type", "can",
        "bitrate", "1000000",
        "dbitrate", "5000000",
        "fd", "on",
        "restart-ms", "1",
    ])

    return r.returncode == 0


def make_openarm(iface, with_gripper=True):
    """
    构造 OpenArm，并初始化 7 关节，可选夹爪。
    这里只做初始化，不会自动使能。
    """
    oa = OpenArm(iface, CAN_FD)
    oa.init_arm_motors(ARM_TYPES, ARM_SEND_IDS, ARM_RECV_IDS)

    if with_gripper:
        oa.init_gripper_motor(GRIPPER_TYPE, GRIPPER_SEND_ID, GRIPPER_RECV_ID)

    return oa


# ─────────────────────────────────────────────────────────────
# 基础动作：仅使能
# ─────────────────────────────────────────────────────────────

def motor_enable(oa):
    oa.set_callback_mode_all(CallbackMode.STATE)
    oa.enable_all()
    time.sleep(0.1)
    oa.recv_all()


# ─────────────────────────────────────────────────────────────
# 基础动作：回零
# ─────────────────────────────────────────────────────────────

def return_to_zero(oa, label, with_gripper=True, steps=200, step_ms=10):
    """
    读当前位置，然后 steps 步线性插值到零位，使用 MIT PD 控制。
    """
    if steps <= 0:
        raise ValueError("--steps 必须大于 0")

    if step_ms < 0:
        raise ValueError("--step-ms 不能小于 0")

    arm = oa.get_arm()
    gripper = oa.get_gripper() if with_gripper else None

    oa.refresh_all()

    arm.mit_control_all([
        MITParam(ARM_KP[i], ARM_KD[i], 0.0, 0.0, 0.0)
        for i in range(ARM_DOF)
    ])

    if gripper is not None:
        gripper.mit_control_all([
            MITParam(
                GRIPPER_KP,
                GRIPPER_KD,
                GRIPPER_JOINT_0_POSITION,
                0.0,
                0.0,
            )
        ])

    time.sleep(0.001)
    oa.recv_all()

    motors = arm.get_motors()

    start_pos = [0.0] * ARM_DOF
    for i in range(min(ARM_DOF, len(motors))):
        start_pos[i] = motors[i].get_position()

    log(f"  [{label}] 起点 rad: " + ", ".join(f"{p:+.3f}" for p in start_pos))

    for step in range(steps + 1):
        t = step / steps

        arm.mit_control_all([
            MITParam(
                ARM_KP[i],
                ARM_KD[i],
                start_pos[i] + t * (ZERO_POSITION[i] - start_pos[i]),
                0.0,
                0.0,
            )
            for i in range(ARM_DOF)
        ])

        if gripper is not None:
            gripper.mit_control_all([
                MITParam(
                    GRIPPER_KP,
                    GRIPPER_KD,
                    GRIPPER_JOINT_0_POSITION,
                    0.0,
                    0.0,
                )
            ])

        oa.recv_all()
        time.sleep(step_ms / 1000.0)

    motors = arm.get_motors()
    cur = [
        motors[i].get_position()
        for i in range(min(ARM_DOF, len(motors)))
    ]

    log(f"  [{label}] 到达零位 rad: " + ", ".join(f"{p:+.3f}" for p in cur))


# ─────────────────────────────────────────────────────────────
# 基础动作：失能
# ─────────────────────────────────────────────────────────────

def motor_disable(oa):
    """
    连发 3 次 disable_all，和原 on_deactivate 行为一致。
    """
    for _ in range(3):
        oa.disable_all()
        time.sleep(0.1)
        oa.recv_all()


# ─────────────────────────────────────────────────────────────
# 基础动作：标定零位
# ─────────────────────────────────────────────────────────────

def setzero(oa):
    """
    将各电机当前位置标定为零点，写入电机，跨重启持久。

    标定前需要先手动把机械臂摆到目标零位姿态。
    make_openarm() 不会使能电机，所以调用 setzero 时机械臂仍是自由状态。
    """
    oa.set_zero_all()


# ─────────────────────────────────────────────────────────────
# 单臂执行
# ─────────────────────────────────────────────────────────────

def run_one_arm(
    arm_name,
    iface,
    cmd,
    with_gripper=True,
    do_can=True,
    steps=200,
    step_ms=10,
):
    label = f"{arm_name}:{iface}"

    log("")
    log("----------------------------------------------------------")
    log(f">> 开始执行: [{label}] cmd={cmd}")
    log("----------------------------------------------------------")

    if do_can:
        log(f">> [{label}] 拉起 CAN 口...")
        ok = bringup_can(iface)
        log(f"  [{label}] CAN: {'OK' if ok else '失败'}")

        if not ok:
            raise RuntimeError(f"[{label}] CAN 口拉起失败: {iface}")

    oa = make_openarm(iface, with_gripper)
    register_openarm(label, oa)

    if cmd == "enable":
        log(f">> [{label}] enable: 使能 → 归零 → 不失能")

        motor_enable(oa)
        log(f"  [{label}] 已使能")

        return_to_zero(
            oa=oa,
            label=label,
            with_gripper=with_gripper,
            steps=steps,
            step_ms=step_ms,
        )

        log(f"  [{label}] enable 完成：已归零，未调用 disable_all")

    elif cmd == "zero":
        log(f">> [{label}] zero: 仅归零，不失能")

        return_to_zero(
            oa=oa,
            label=label,
            with_gripper=with_gripper,
            steps=steps,
            step_ms=step_ms,
        )

        log(f"  [{label}] zero 完成：未调用 disable_all")

    elif cmd == "disable":
        log(f">> [{label}] disable: 仅失能")

        motor_disable(oa)

        log(f"  [{label}] 已失能")

    elif cmd == "setzero":
        log(f">> [{label}] setzero: 标定当前位姿为零位")

        setzero(oa)

        log(f"  [{label}] 已将当前位姿标定为零位，持久写入电机")

    else:
        raise ValueError(f"未知命令: {cmd}")

    log(f">> [{label}] 执行完成")


# ─────────────────────────────────────────────────────────────
# 多臂顺序执行
# ─────────────────────────────────────────────────────────────

def run_many_arms(
    selected_arm,
    right_iface,
    left_iface,
    cmd,
    with_gripper=True,
    do_can=True,
    steps=200,
    step_ms=10,
):
    configs = []

    if selected_arm == "right":
        configs.append(("right", right_iface))

    elif selected_arm == "left":
        configs.append(("left", left_iface))

    elif selected_arm == "both":
        # 顺序执行：先右臂，再左臂
        configs.append(("right", right_iface))
        configs.append(("left", left_iface))

    else:
        raise ValueError(f"未知 arm 选择: {selected_arm}")

    log("")
    log("==========================================================")
    log(f" 命令: {cmd}")
    log(f" 目标: {selected_arm}")
    log(f" 执行方式: 顺序执行")
    log(f" 顺序: " + " -> ".join(name for name, _ in configs))
    log(f" right: {right_iface}")
    log(f" left : {left_iface}")
    log(f" gripper: {'yes' if with_gripper else 'no'}")
    log(f" do_can: {'yes' if do_can else 'no'}")
    log(f" steps={steps}, step_ms={step_ms}")
    log("==========================================================")

    for arm_name, iface in configs:
        run_one_arm(
            arm_name=arm_name,
            iface=iface,
            cmd=cmd,
            with_gripper=with_gripper,
            do_can=do_can,
            steps=steps,
            step_ms=step_ms,
        )


# ─────────────────────────────────────────────────────────────
# 参数解析
# ─────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="OpenArm 双臂控制脚本：enable = 使能 + 归零 + 不失能",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument(
        "cmd",
        nargs="?",
        default="enable",
        choices=["enable", "zero", "disable", "setzero"],
        help=(
            "命令:\n"
            "  enable   使能 → 归零 → 不失能\n"
            "  zero     仅归零，要求之前已经使能\n"
            "  disable  仅失能\n"
            "  setzero  标定当前位姿为零位\n"
            "默认: enable"
        ),
    )

    parser.add_argument(
        "--arm",
        choices=["right", "left", "both"],
        default="right",
        help="选择机械臂: right / left / both，默认 right",
    )

    parser.add_argument(
        "--right-iface",
        default=DEFAULT_RIGHT_IFACE,
        help=f"右臂 CAN 口，默认 {DEFAULT_RIGHT_IFACE}",
    )

    parser.add_argument(
        "--left-iface",
        default=DEFAULT_LEFT_IFACE,
        help=f"左臂 CAN 口，默认 {DEFAULT_LEFT_IFACE}",
    )

    parser.add_argument(
        "--iface",
        default=None,
        help=(
            "兼容旧参数，只能在 --arm right 或 --arm left 时使用。\n"
            "例如: python3 arm_zero_enable.py enable --arm right --iface can0\n"
            "--arm both 时请使用 --right-iface 和 --left-iface。"
        ),
    )

    parser.add_argument(
        "--no-can",
        action="store_true",
        help="跳过 CAN 口 ip link 配置",
    )

    parser.add_argument(
        "--no-gripper",
        action="store_true",
        help="不初始化夹爪，只控制 7 个关节",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=200,
        help="归零插值步数，默认 200",
    )

    parser.add_argument(
        "--step-ms",
        type=int,
        default=10,
        help="每步间隔毫秒数，默认 10",
    )

    args = parser.parse_args()

    if args.iface is not None:
        if args.arm == "right":
            args.right_iface = args.iface
        elif args.arm == "left":
            args.left_iface = args.iface
        else:
            parser.error("--arm both 时不能使用 --iface，请用 --right-iface 和 --left-iface")

    if args.steps <= 0:
        parser.error("--steps 必须大于 0")

    if args.step_ms < 0:
        parser.error("--step-ms 不能小于 0")

    return args


# ─────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    try:
        run_many_arms(
            selected_arm=args.arm,
            right_iface=args.right_iface,
            left_iface=args.left_iface,
            cmd=args.cmd,
            with_gripper=not args.no_gripper,
            do_can=not args.no_can,
            steps=args.steps,
            step_ms=args.step_ms,
        )

        log("")
        log("==========================================================")
        log(" 完成")
        log("==========================================================")

    except KeyboardInterrupt:
        emergency_disable_all()
        log("")
        log("已中断。")
        sys.exit(130)

    except Exception as e:
        emergency_disable_all()
        log("")
        log("==========================================================")
        log(" 执行失败")
        log("==========================================================")
        log(f"错误: {e}")
        log("")
        log("详细错误:")
        log(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
