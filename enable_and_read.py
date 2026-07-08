#!/usr/bin/env python3
"""
enable_and_read.py — 使能 → 发零力矩帧 → 持续读反馈 + 实时断连诊断

流程:
  1. 拉起 CAN-FD 接口 (1M/5M)
  2. 使能电机 (复刻 openarm_hardware on_activate, 含 30 帧预热避免读到 -PMAX)
  3. 主循环 @500Hz: 发零力矩 MIT 帧 (kp=kd=tau=0, 无力矩) + recv_all 读反馈
  4. 实时断连诊断, 区分三类故障:
       (a) CAN 接口 / 驱动层    —— operstate、tx 计数、CAN state(BUS-OFF)
       (b) CAN 总线物理层       —— 只发不收 (tx 涨 rx 不涨)
       (c) 电机离线             —— 个别 master_id 反馈帧停顿
  5. Ctrl-C 安全失能

频率依据 (均为代码库实测值):
  • 控制帧 500 Hz —— dataflow-record-local.yaml control_tick=micros/2
                      follower/main.py "500Hz 本地 PD"
                      motor_controller.hpp control_freq=500
  • 打印   5 Hz   (每 100 周期)
  • 诊断   2 Hz   (每 250 周期查接口统计/CAN state; 单电机掉线每周期即报)

注: 本项目单机部署, 本地 SocketCAN 走内核, 不存在以太网断连.
    只有跨机部署 (follower 在另一台机器走 TCP/DDS) 才有网络断连.

用法:
  python3 enable_and_read.py                         # 默认左臂 can_slot1_ch0 + 夹爪, 500Hz
  python3 enable_and_read.py --iface can_slot1_ch1   # 右臂
  python3 enable_and_read.py --no-gripper            # 只 7 关节
  python3 enable_and_read.py --hz 200                # 自定义控制频率
  python3 enable_and_read.py --no-can                # 跳过 CAN 口拉起(已配好)
  python3 enable_and_read.py --duration 30           # 跑 30 秒后自动停(默认无限)
  python3 enable_and_read.py --help
"""

import argparse
import os
import socket
import struct
import subprocess
import sys
import time

from openarm_can import OpenArm, CallbackMode, MotorType, MITParam

# ── 电机配置 (与 left_arm.py / openarm_simple_hardware.hpp 一致) ─────────────
ARM_TYPES = [MotorType.DM8009, MotorType.DM8009, MotorType.DM4340,
             MotorType.DM4340, MotorType.DM4310, MotorType.DM4310, MotorType.DM4310]
ARM_SEND_IDS = [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07]
ARM_RECV_IDS = [0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17]  # 反馈帧 CAN-ID (master_id)
GRIPPER_TYPE = MotorType.DM4310
GRIPPER_SEND_ID = 0x08
GRIPPER_RECV_ID = 0x18
ARM_DOF = 7
CAN_FD = True

DEFAULT_IFACE = "can_slot2_ch1"

# 控制频率: 500Hz (代码库标准, 见文件头注释)
DEFAULT_HZ = 500
# 打印 / 诊断降频
PRINT_EVERY = 100   # 500/100 = 5Hz
DIAG_EVERY = 250    # 500/250 = 2Hz
# 预热帧数 (follower/main.py make_arm 同款, 避免读到默认 -PMAX=-12.5)
WARMUP_FRAMES = 30

# 断连判定阈值
MOTOR_OFFLINE_SEC = 0.5     # 单电机 0.5s 无反馈帧 → 疑似离线
MOTOR_OFFLINE_DANGER_SEC = 1.0   # 1s 无反馈 → 离线
BUS_RX_STALL_SEC = 0.5      # 接口 rx_packets 0.5s 不增长 → 总线只发不收

# DM4310 等的默认未初始化位置 = -PMAX = -12.5 (从未收到反馈的标志)
NEG_PMAX = -12.5


# ── CAN 接口层 ────────────────────────────────────────────────────────────
def bringup_can(iface):
    """CAN-FD 1M/5M 拉起 (配置不跨重启, 每次都要)."""
    subprocess.run(["sudo", "ip", "link", "set", iface, "down"], stderr=subprocess.DEVNULL)
    r = subprocess.run(["sudo", "ip", "link", "set", iface, "up", "type", "can",
                        "bitrate", "1000000", "dbitrate", "5000000",
                        "fd", "on", "restart-ms", "1"])
    return r.returncode == 0


def read_sys_stat(iface, key):
    """读 /sys/class/net/<iface>/statistics/<key>, 失败返回 None."""
    try:
        with open(f"/sys/class/net/{iface}/statistics/{key}") as f:
            return int(f.read().strip())
    except Exception:
        return None


def read_operstate(iface):
    """读接口 operstate (up/down)."""
    try:
        with open(f"/sys/class/net/{iface}/operstate") as f:
            return f.read().strip()
    except Exception:
        return None


def read_can_state(iface):
    """用 ip 命令读 CAN 控制器状态 (ERROR-ACTIVE/WARNING/PASSIVE/BUS-OFF)."""
    try:
        out = subprocess.check_output(
            ["ip", "-details", "link", "show", iface],
            stderr=subprocess.DEVNULL, timeout=2).decode(errors="ignore")
        for tok in ("BUS-OFF", "ERROR-PASSIVE", "ERROR-WARNING", "ERROR-ACTIVE"):
            if tok in out:
                return tok
        return "unknown"
    except Exception:
        return "unknown"


# ── 反馈帧监听 (与 openarm_can 共存: SocketCAN 广播, 多 socket 各收一份) ───
class FeedbackListener:
    """独立 raw CAN socket, 按电机统计反馈帧到达时间, 用于精确离线判定."""

    def __init__(self, iface):
        self.iface = iface
        # master_id(反馈CAN-ID) → 电机名; 同时 data[0]&0x0F → send_id 也映射
        self._by_arbid = {}    # 0x11..0x18
        self._by_dat0 = {}     # 1..8
        self.last_seen = {}    # 电机名 → monotonic 秒
        self._sock = None

    def register(self, names, send_ids, recv_ids):
        """names[i] 对应 send_id=send_ids[i], 反馈 CAN-ID=recv_ids[i]."""
        for name, sid, rid in zip(names, send_ids, recv_ids):
            self._by_arbid[rid] = name
            self._by_dat0[sid & 0x0F] = name
            self.last_seen[name] = None

    def start(self):
        self._sock = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        # 启用 CAN-FD 帧接收 (与 openarm_can enable_fd=True 一致)
        self._sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FD_FRAMES, 1)
        self._sock.bind((self.iface,))
        self._sock.setblocking(False)

    def pump(self, now):
        """非阻塞读空缓冲区, 更新 last_seen. 每 主循环周期调一次."""
        if self._sock is None:
            return
        while True:
            try:
                raw = self._sock.recv(72)
            except BlockingIOError:
                break
            except OSError:
                break
            if len(raw) < 6:
                continue
            can_id = struct.unpack("<I", raw[0:4])[0]
            flen = raw[4] if len(raw) > 4 else 0
            d0 = raw[6] if len(raw) > 6 else 0xFF
            # 先按反馈 CAN-ID(master_id), 再按 data[0]&0x0F 匹配电机
            name = self._by_arbid.get(can_id & 0xFF)
            if name is None and d0 != 0xFF:
                name = self._by_dat0.get(d0 & 0x0F)
            if name is not None:
                self.last_seen[name] = now


# ── OpenArm 封装 (复刻 left_arm.py / on_activate) ──────────────────────────
def make(iface, with_gripper=True):
    oa = OpenArm(iface, CAN_FD)
    oa.init_arm_motors(ARM_TYPES, ARM_SEND_IDS, ARM_RECV_IDS)
    if with_gripper:
        oa.init_gripper_motor(GRIPPER_TYPE, GRIPPER_SEND_ID, GRIPPER_RECV_ID)
    return oa


def warmup(oa, with_gripper=True):
    """连发 30 帧零力矩 + recv, 确保收齐所有电机反馈 (follower make_arm 同款).

    单次 recv_all 超时短会漏掉后到的电机, 使位置读到默认 -PMAX(=-12.5),
    导致诊断误判为离线.
    """
    zero_arm = [MITParam(0.0, 0.0, 0.0, 0.0, 0.0) for _ in range(ARM_DOF)]
    zero_grip = [MITParam(0.0, 0.0, 0.0, 0.0, 0.0)]
    arm = oa.get_arm()
    gripper = oa.get_gripper() if with_gripper else None
    for _ in range(WARMUP_FRAMES):
        arm.mit_control_all(zero_arm)
        if gripper is not None:
            gripper.mit_control_all(zero_grip)
        oa.recv_all()
        time.sleep(0.005)


def enable(oa, with_gripper=True):
    oa.set_callback_mode_all(CallbackMode.STATE)
    oa.enable_all()
    time.sleep(0.1)
    oa.recv_all()
    warmup(oa, with_gripper)


def disable(oa):
    for _ in range(3):
        oa.disable_all()
        time.sleep(0.1)
        oa.recv_all()


def collect_state(oa, with_gripper=True):
    """返回 [(name, q, dq, tau), ...] 顺序: J1..J7[+gripper]."""
    out = []
    for i, m in enumerate(oa.get_arm().get_motors()):
        out.append((f"J{i+1}", m.get_position(), m.get_velocity(), m.get_torque()))
    if with_gripper:
        for m in oa.get_gripper().get_motors():
            out.append(("G", m.get_position(), m.get_velocity(), m.get_torque()))
    return out


def build_listener(iface, with_gripper=True):
    names = [f"J{i+1}" for i in range(ARM_DOF)]
    send_ids = ARM_SEND_IDS[:]
    recv_ids = ARM_RECV_IDS[:]
    if with_gripper:
        names.append("G")
        send_ids.append(GRIPPER_SEND_ID)
        recv_ids.append(GRIPPER_RECV_ID)
    fl = FeedbackListener(iface)
    fl.register(names, send_ids, recv_ids)
    fl.start()
    return fl, names


# ── 主循环 ────────────────────────────────────────────────────────────────
def run(iface, with_gripper, do_can, hz, duration):
    if do_can:
        print(f"拉起 CAN 口 {iface}...")
        ok = bringup_can(iface)
        print(f"  {iface}: {'OK' if ok else '失败'}")
        if not ok:
            print("  [!] CAN 口拉起失败, 退出. 检查: 接口名拼写 / CAN 适配器 / sudo 权限")
            return 1

    ost = read_operstate(iface)
    print(f"接口状态: operstate={ost}  CAN state={read_can_state(iface)}")
    if ost != "up":
        print(f"  [!] {iface} 未 up, 退出.")
        return 1

    oa = make(iface, with_gripper)
    fl, names = build_listener(iface, with_gripper)

    print(f"使能电机 (7 关节{'+夹爪' if with_gripper else ''}) + 预热 {WARMUP_FRAMES} 帧...")
    enable(oa, with_gripper)
    print("使能完成. 进入零力矩读反馈循环 (Ctrl-C 停止)\n")

    zero_arm = [MITParam(0.0, 0.0, 0.0, 0.0, 0.0) for _ in range(ARM_DOF)]
    zero_grip = [MITParam(0.0, 0.0, 0.0, 0.0, 0.0)]
    arm = oa.get_arm()
    gripper = oa.get_gripper() if with_gripper else None

    period = 1.0 / hz
    next_t = time.monotonic()
    start = next_t
    loop = 0
    prev_tx = read_sys_stat(iface, "tx_packets")
    prev_rx = read_sys_stat(iface, "rx_packets")
    prev_tx_err = read_sys_stat(iface, "tx_errors")
    prev_rx_err = read_sys_stat(iface, "rx_errors")
    prev_stat_t = next_t
    warned_motors = set()   # 已警告过的离线电机 (避免刷屏)

    try:
        while True:
            if duration and (next_t - start) >= duration:
                break

            # 1) 发零力矩 MIT 帧 (保持使能行为 + 换回反馈)
            try:
                arm.mit_control_all(zero_arm)
                if gripper is not None:
                    gripper.mit_control_all(zero_grip)
            except Exception as e:
                print(f"  [!!] 发送失败: {type(e).__name__}: {e}  → 疑似 CAN 接口/总线断")

            # 2) 读反馈
            oa.recv_all()
            now = time.monotonic()
            fl.pump(now)

            # 3) 单电机掉线实时检测 (每周期, 轻量)
            for n in names:
                seen = fl.last_seen.get(n)
                if seen is None:
                    # 从未收到反馈: 可能仍预热中, 也可能真离线
                    continue
                age = now - seen
                if age > MOTOR_OFFLINE_DANGER_SEC and n not in warned_motors:
                    warned_motors.add(n)
                    print(f"  [!!] 电机 {n} 反馈停顿 {age:.2f}s → 离线? "
                          f"(该电机断电 / CAN 线接触不良 / ID 冲突)")
                elif age < MOTOR_OFFLINE_SEC and n in warned_motors:
                    warned_motors.discard(n)
                    print(f"  [ok] 电机 {n} 恢复反馈")

            # 4) 状态打印 (5Hz)
            if loop % PRINT_EVERY == 0:
                st = collect_state(oa, with_gripper)
                online = {n: (fl.last_seen.get(n) is not None) for n in names}
                pos_s = " ".join(
                    f"{n}:{q:+.2f}{'!' if not online.get(n) else ''}"
                    for (n, q, _, _) in st)
                # 标记从未收到反馈的位置(-PMAX)电机
                pos_s += "".join(
                    f" [{{'{n}':未反馈}}]" for (n, q, _, _) in st if abs(q - NEG_PMAX) < 1e-3)
                print(f"[{next_t - start:6.2f}s] {pos_s}")

            # 5) 接口统计 + CAN state 诊断 (2Hz)
            if loop % DIAG_EVERY == 0:
                diag_block(iface, fl, names, now, prev_stat_t,
                           prev_tx, prev_rx, prev_tx_err, prev_rx_err,
                           hz, with_gripper)
                prev_tx = read_sys_stat(iface, "tx_packets")
                prev_rx = read_sys_stat(iface, "rx_packets")
                prev_tx_err = read_sys_stat(iface, "tx_errors")
                prev_rx_err = read_sys_stat(iface, "rx_errors")
                prev_stat_t = now

            # 6) 节拍: 补偿 sleep 保持稳定 hz
            loop += 1
            next_t = start + loop * period
            slack = next_t - time.monotonic()
            if slack > 0:
                time.sleep(slack)
    except KeyboardInterrupt:
        print("\n中断, 紧急失能...")
    finally:
        try:
            disable(oa)
        except Exception:
            pass
        print("已失能, 退出.")
    return 0


def diag_block(iface, fl, names, now, prev_t, prev_tx, prev_rx,
               prev_tx_err, prev_rx_err, control_hz, with_gripper):
    """汇总接口层 + 总线层 + 电机层诊断并打印异常.

    注意: sysfs 的 tx_errors/rx_errors 是累计计数, 单调增长且不清零
    (除非接口 down/up). 它不等于 CAN 控制器内部的 TEC/REC. 判断当前健康度
    应看: ① CAN state(ERROR-ACTIVE 最健康) ② 每秒错误增量(下面算的 rate).
    """
    cur_ost = read_operstate(iface)
    cur_tx = read_sys_stat(iface, "tx_packets")
    cur_rx = read_sys_stat(iface, "rx_packets")
    cur_tx_err = read_sys_stat(iface, "tx_errors")
    cur_rx_err = read_sys_stat(iface, "rx_errors")
    can_state = read_can_state(iface)
    dt = max(now - prev_t, 1e-6)

    def rate(cur, prev):
        if cur is None or prev is None:
            return 0.0
        return max(cur - prev, 0) / dt

    tx_rate = rate(cur_tx, prev_tx)
    rx_rate = rate(cur_rx, prev_rx)
    tx_err_rate = rate(cur_tx_err, prev_tx_err)   # 每秒发送错误增量
    rx_err_rate = rate(cur_rx_err, prev_rx_err)
    # 错误占发送帧的比例 (真正的健康度指标)
    err_ratio = (tx_err_rate / tx_rate) if tx_rate > 1 else 0.0

    flags = []

    # (a) 接口 / 驱动层
    if cur_ost != "up":
        flags.append(f"接口 down({cur_ost}) → CAN 适配器/驱动问题")
    elif "BUS-OFF" in can_state:
        flags.append(f"CAN state={can_state} → 总线严重错误(短路/波特率不匹配)")
    elif "ERROR-PASSIVE" in can_state or "ERROR-WARNING" in can_state:
        flags.append(f"CAN state={can_state} → 总线干扰严重(TEC已累积, 检查线缆/终端电阻)")
    elif err_ratio > 0.05 and tx_rate > 1.0:
        # state 仍 ACTIVE 但错误率 >5%: 噪声偏大, 提示但不视为断连
        flags.append(f"发送错误率 {err_ratio*100:.1f}% 偏高 (仲裁竞争/干扰); "
                     f"state 仍 ACTIVE 则不影响功能, 必要时降频")

    # (b) 总线物理层: 只发不收?
    tx_rate = ((cur_tx - prev_tx) / dt) if (cur_tx is not None and prev_tx is not None) else 0
    rx_rate = ((cur_rx - prev_rx) / dt) if (cur_rx is not None and prev_rx is not None) else 0
    expect = ARM_DOF + (1 if with_gripper else 0)
    if tx_rate < 1.0 and cur_ost == "up":
        flags.append(f"tx 帧率≈{tx_rate:.0f}/s (应≈{int(control_hz)}x{expect}) → 发送层断(接口/控制器)")
    if cur_ost == "up" and tx_rate > 1.0 and rx_rate < 1.0:
        flags.append("只发不收 (tx 涨 rx 不涨) → 总线物理断/终端电阻/全部电机断电")

    # (c) 电机层: 个别离线
    offline = []
    for n in names:
        seen = fl.last_seen.get(n)
        if seen is None or (now - seen) > MOTOR_OFFLINE_SEC:
            offline.append(n)
    if offline and not (cur_ost == "up" and tx_rate > 1.0 and rx_rate < 1.0):
        # 非全总线断时, 个别离线才有意义
        if len(offline) < len(names):
            flags.append(f"个别电机离线: {offline} → 对应电机断电/CAN 线接触不良/ID 冲突")

    summary = (f"diag: {cur_ost}/{can_state} "
               f"tx≈{tx_rate:.0f}/s rx≈{rx_rate:.0f}/s "
               f"err +{tx_err_rate:.0f}/+{rx_err_rate:.0f}/s "
               f"({err_ratio*100:.2f}%累计txerr={cur_tx_err})")
    if flags:
        print(f"  [DIAG] {summary}")
        for f in flags:
            print(f"         ⚠ {f}")
    else:
        print(f"  [diag] {summary}  → 全部正常")


def main():
    ap = argparse.ArgumentParser(description="使能 + 零力矩 + 持续读反馈 + 断连诊断")
    ap.add_argument("--iface", default=DEFAULT_IFACE, help=f"CAN 接口 (默认 {DEFAULT_IFACE})")
    ap.add_argument("--no-gripper", action="store_true", help="不带夹爪(只 7 关节)")
    ap.add_argument("--hz", type=float, default=DEFAULT_HZ, help=f"控制频率 Hz (默认 {DEFAULT_HZ})")
    ap.add_argument("--no-can", action="store_true", help="跳过 CAN 口拉起(已配好)")
    ap.add_argument("--duration", type=float, default=0.0, help="运行秒数, 0=无限 (默认 0)")
    args = ap.parse_args()

    sys.exit(run(args.iface, not args.no_gripper, not args.no_can,
                 args.hz, args.duration))


if __name__ == "__main__":
    main()
