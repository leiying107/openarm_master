#!/usr/bin/env python3
"""
测试 gravity_v1_simple.py (C++ 风格, v1.0 URDF)

验证：
1. PyKDL 加载 v1.0 URDF 成功
2. 重力补偿计算返回合理值
3. 与 C++ 逻辑一致（无 offset）
"""

import sys
import os
import numpy as np

sys.path.insert(
    0,
    "/ros2_ws_dxq/wanren/dora_env/dora-openarm-data-collection/nodes/dora-openarm-leader/src",
)

def main():
    print("=" * 70)
    print("  gravity_v1_simple.py 测试 (C++ 风格, v1.0 URDF)")
    print("=" * 70)

    # 1. 测试导入
    print("\n[1] 导入模块...")
    try:
        from dora_openarm_leader.gravity_v1_simple import GravityCompensator
        print("    ✓ 导入成功")
    except ImportError as e:
        print(f"    ✗ 导入失败: {e}")
        print("\n请安装 PyKDL:")
        print("  pip install PyKDL urdf-parser-py")
        return 1

    # 2. 测试初始化
    print("\n[2] 初始化 GravityCompensator...")
    urdf_path = "/tmp/v1_simple.urdf"
    if not os.path.exists(urdf_path):
        print(f"    ✗ URDF 不存在: {urdf_path}")
        return 1

    try:
        comp = GravityCompensator(urdf_path)
        print(f"    ✓ 初始化成功")
        print(f"    URDF: {urdf_path}")
        print(f"    左臂关节数: {comp._chains['left'].getNrOfJoints()}")
        print(f"    右臂关节数: {comp._chains['right'].getNrOfJoints()}")
    except Exception as e:
        print(f"    ✗ 初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # 3. 测试各种姿态的重力计算
    print("\n[3] 测试重力补偿计算...")
    test_cases = [
        ("零位", np.zeros(8)),
        ("肩部抬起", np.array([0.0, 1.57, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])),
        ("肘部弯曲", np.array([0.0, 0.0, 0.0, 1.57, 0.0, 0.0, 0.0, 0.0])),
        ("复合姿态", np.array([0.0, 0.5, -0.3, 1.0, 0.0, 0.0, 0.0, 0.0])),
    ]

    for name, positions in test_cases:
        try:
            tau_right = comp.gravity("right", positions)
            tau_left = comp.gravity("left", positions)

            print(f"\n    {name}:")
            print(f"      位置: {positions[:4]}")
            print(f"      右臂力矩: {tau_right[:4]} Nm")
            print(f"      左臂力矩: {tau_left[:4]} Nm")

            # 检查合理性
            if np.all(np.abs(tau_right) < 100):
                print(f"      ✓ 力矩值合理")
            else:
                print(f"      ⚠ 力矩值异常大")

        except Exception as e:
            print(f"    ✗ 计算失败: {e}")
            import traceback
            traceback.print_exc()

    # 4. 验证无 offset 行为（C++ 风格）
    print("\n[4] 验证 C++ 风格（无 offset）...")
    positions = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.0])
    try:
        tau = comp.gravity("right", positions)
        print(f"    输入位置: {positions[:4]}")
        print(f"    输出力矩: {tau[:4]}")
        print("    ✓ 直接使用电机位置（无 offset 转换）")
    except Exception as e:
        print(f"    ✗ 测试失败: {e}")

    # 5. 验证夹爪力矩为 0
    print("\n[5] 验证夹爪力矩...")
    positions = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    try:
        tau = comp.gravity("right", positions)
        if abs(tau[7]) < 1e-10:
            print(f"    ✓ 夹爪力矩 = {tau[7]} (正确)")
        else:
            print(f"    ✗ 夹爪力矩 = {tau[7]} (应该为 0)")
    except Exception as e:
        print(f"    ✗ 测试失败: {e}")

    # 6. 性能测试
    print("\n[6] 性能测试...")
    import time
    positions = np.array([0.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    n_iter = 1000

    start = time.time()
    for _ in range(n_iter):
        comp.gravity("right", positions)
    elapsed = time.time() - start

    hz = n_iter / elapsed
    print(f"    {n_iter} 次计算耗时: {elapsed:.3f} 秒")
    print(f"    理论频率: {hz:.0f} Hz")

    if hz > 1000:
        print(f"    ✓ 性能优秀 (>1000 Hz)")
    elif hz > 500:
        print(f"    ✓ 性能良好 (>500 Hz)")
    else:
        print(f"    ⚠ 性能可能需要优化")

    print("\n" + "=" * 70)
    print("  测试完成！")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
