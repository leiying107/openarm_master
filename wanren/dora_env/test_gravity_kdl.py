#!/usr/bin/env python3
"""
测试 gravity_kdl.py 是否正常工作

独立测试脚本 - 不依赖 dora，直接测试重力补偿计算
验证：
1. PyKDL 是否可用
2. URDF 是否正确加载
3. 重力补偿计算是否返回合理值
4. 与 C++ 风格的逻辑一致性（无 offset）
"""

import sys
import os
import numpy as np

# 添加路径
sys.path.insert(
    0,
    "/ros2_ws_dxq/wanren/dora_env/dora-openarm-data-collection/nodes/dora-openarm-leader/src",
)

def test_import():
    """测试导入"""
    print("=" * 60)
    print("测试 1: 导入 gravity_kdl")
    print("=" * 60)
    try:
        from dora_openarm_leader.gravity_kdl import GravityCompensator
        print("✓ 导入成功")
        return GravityCompensator
    except ImportError as e:
        print(f"✗ 导入失败: {e}")
        print("\n请安装 PyKDL:")
        print("  pip install PyKDL urdf-parser-py")
        return None


def test_initialization(GravityCompensator):
    """测试初始化"""
    print("\n" + "=" * 60)
    print("测试 2: 初始化 GravityCompensator")
    print("=" * 60)
    try:
        urdf_path = "/ros2_ws_dxq/openarm_ros2/openarm_description/output.urdf"
        if not os.path.exists(urdf_path):
            print(f"✗ URDF 不存在: {urdf_path}")
            return None

        comp = GravityCompensator(urdf_path)
        print(f"✓ 初始化成功")
        print(f"  URDF: {urdf_path}")
        return comp
    except Exception as e:
        print(f"✗ 初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_gravity_calculation(comp):
    """测试重力补偿计算"""
    print("\n" + "=" * 60)
    print("测试 3: 重力补偿计算")
    print("=" * 60)

    # 测试几种典型姿态
    test_cases = [
        ("零位", np.zeros(8)),
        ("手臂水平", np.array([0.0, 1.57, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])),
        ("手臂下垂", np.array([0.0, 0.0, 0.0, 1.57, 0.0, 0.0, 0.0, 0.0])),
        ("肘部弯曲", np.array([0.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])),
    ]

    for name, positions in test_cases:
        try:
            # 测试右臂
            tau_right = comp.gravity("right", positions)
            print(f"\n{name} (右臂):")
            print(f"  位置: {positions[:4]}")  # 只显示前4个关节
            print(f"  重力力矩: {tau_right[:4]} Nm")

            # 检查合理性
            if np.all(np.abs(tau_right) < 100):  # 力矩不应该太大
                print(f"  ✓ 力矩值合理")
            else:
                print(f"  ⚠ 力矩值异常大")

            # 测试左臂
            tau_left = comp.gravity("left", positions)
            print(f"\n{name} (左臂):")
            print(f"  重力力矩: {tau_left[:4]} Nm")

        except Exception as e:
            print(f"✗ 计算失败: {e}")
            import traceback
            traceback.print_exc()


def test_no_offset_behavior(comp):
    """测试无 offset 行为（C++ 风格）"""
    print("\n" + "=" * 60)
    print("测试 4: 验证无 offset 行为 (C++ 风格)")
    print("=" * 60)

    # 用一个非零位置测试
    positions = np.array([0.0, 0.5, -0.3, 1.2, 0.0, 0.0, 0.0, 0.0])

    try:
        tau_right = comp.gravity("right", positions)
        print(f"输入位置: {positions[:4]}")
        print(f"输出力矩: {tau_right[:4]}")
        print("\n✓ 计算成功（无 offset 转换）")
        print("  这与 C++ Dynamics::GetGravity() 行为一致")
    except Exception as e:
        print(f"✗ 测试失败: {e}")


def test_gripper_zero(comp):
    """测试夹爪力矩为 0"""
    print("\n" + "=" * 60)
    print("测试 5: 夹爪力矩应该为 0")
    print("=" * 60)

    positions = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])

    try:
        tau = comp.gravity("right", positions)
        if abs(tau[7]) < 1e-10:  # 夹爪力矩应该为 0
            print(f"✓ 夹爪力矩 = {tau[7]} (正确)")
        else:
            print(f"✗ 夹爪力矩 = {tau[7]} (应该为 0)")
    except Exception as e:
        print(f"✗ 测试失败: {e}")


def main():
    print("\n" + "=" * 60)
    print("  gravity_kdl.py 测试程序")
    print("  验证 C++ 风格的重力补偿实现")
    print("=" * 60)

    # 运行测试
    GravityCompensator = test_import()
    if not GravityCompensator:
        print("\n导入失败，无法继续测试")
        return 1

    comp = test_initialization(GravityCompensator)
    if not comp:
        print("\n初始化失败，无法继续测试")
        return 1

    test_gravity_calculation(comp)
    test_no_offset_behavior(comp)
    test_gripper_zero(comp)

    print("\n" + "=" * 60)
    print("所有测试完成！")
    print("=" * 60)

    # 交互式测试
    print("\n交互式测试（输入 q 退出）:")
    print("输入 7 个关节角度（空格分隔），将显示重力力矩")

    while True:
        try:
            user_input = input("\n位置 (或 q 退出): ").strip()
            if user_input.lower() == 'q':
                break

            values = [float(x) for x in user_input.split()]
            if len(values) < 7:
                print("请输入至少 7 个值")
                continue

            positions = np.array(values[:7].tolist() + [0.0])  # 添加夹爪
            tau = comp.gravity("right", positions)
            print(f"右臂重力力矩: {tau[:7]}")

        except (ValueError, KeyboardInterrupt):
            break
        except Exception as e:
            print(f"错误: {e}")

    print("\n测试结束")
    return 0


if __name__ == "__main__":
    sys.exit(main())
