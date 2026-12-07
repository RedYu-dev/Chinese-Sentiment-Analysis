"""Streamlit 页面冒烟测试：逐个页面运行，检查无异常

运行:
    python scripts/check_app.py
"""

import os

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    at = AppTest.from_file(os.path.join(PROJECT_ROOT, "app", "main.py"), default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    print("[1/5] 首页 OK")

    at.sidebar.radio[0].set_value("📊 数据集统计").run()
    assert not at.exception, at.exception
    print("[2/5] 数据集统计 OK")

    at.sidebar.radio[0].set_value("🔮 单文本预测").run()
    assert not at.exception, at.exception
    btn = [b for b in at.button if "开始预测" in (b.label or "")]
    if btn:
        btn[0].click().run()
        assert not at.exception, at.exception
        print(f"[3/5] 单文本预测 OK（输出指标 {len(at.metric)} 个）")
    else:
        print("[3/5] 单文本预测：未找到预测按钮")

    at.sidebar.radio[0].set_value("📈 实验结果").run()
    assert not at.exception, at.exception
    print("[4/5] 实验结果 OK")

    at.sidebar.radio[0].set_value("🔍 错误分析").run()
    assert not at.exception, at.exception
    print("[5/5] 错误分析 OK")

    print("\nALL PASS")


if __name__ == "__main__":
    main()
