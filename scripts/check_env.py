"""
环境检查脚本 —— 验证阶段1（环境搭建）是否完成

运行方式:
    python scripts/check_env.py
"""

import os
import sys

# 把项目根目录加入 sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)


def check_package(name: str, import_name: str, min_desc: str = ""):
    """检查一个包是否能正常导入"""
    try:
        __import__(import_name)
        print(f"  [OK]   {name}")
        return True
    except ImportError as e:
        print(f"  [FAIL] {name} — {e}")
        return False


def main():
    print("=" * 55)
    print("中文情感分类系统 — 环境检查")
    print("=" * 55)

    all_ok = True

    # 1. 核心依赖
    print("\n📦 核心依赖检查:")
    all_ok &= check_package("torch", "torch")
    all_ok &= check_package("transformers", "transformers")
    all_ok &= check_package("datasets", "datasets")
    all_ok &= check_package("scikit-learn", "sklearn")
    all_ok &= check_package("jieba", "jieba")
    all_ok &= check_package("numpy", "numpy")
    all_ok &= check_package("pandas", "pandas")
    all_ok &= check_package("matplotlib", "matplotlib")
    all_ok &= check_package("seaborn", "seaborn")
    all_ok &= check_package("streamlit", "streamlit")
    all_ok &= check_package("pyyaml", "yaml")
    all_ok &= check_package("tqdm", "tqdm")

    # 2. 项目结构
    print("\n📁 项目目录检查:")
    expected_dirs = [
        "src", "src/utils", "src/data", "src/models",
        "src/training", "src/evaluation",
        "data", "data/raw", "data/processed",
        "models/svm", "models/textcnn", "models/bert",
        "experiments/results", "experiments/figures",
        "experiments/logs", "experiments/predictions",
        "configs", "app", "scripts", "reports",
    ]
    for d in expected_dirs:
        full = os.path.join(project_root, d)
        if os.path.isdir(full):
            print(f"  [OK]   {d}/")
        else:
            print(f"  [FAIL] {d}/ 不存在")
            all_ok = False

    # 3. 配置文件
    print("\n📄 配置文件检查:")
    expected_files = [
        "config.yaml", ".gitignore", "requirements.txt",
        "src/utils/seed.py", "src/utils/logger.py", "src/utils/config.py",
    ]
    for f in expected_files:
        full = os.path.join(project_root, f)
        if os.path.isfile(full):
            print(f"  [OK]   {f}")
        else:
            print(f"  [FAIL] {f} 不存在")
            all_ok = False

    # 4. 工具函数导入测试
    print("\n🔧 工具函数导入测试:")
    try:
        from src.utils.seed import set_seed
        set_seed(42)
        print("  [OK]   set_seed() 可用")

        from src.utils.logger import get_logger
        logger = get_logger("test")
        print("  [OK]   get_logger() 可用")

        from src.utils.config import load_config, get_project_root
        cfg = load_config("config.yaml")
        assert cfg["seed"] == 42
        assert get_project_root() == project_root
        print("  [OK]   load_config() 可用")

    except Exception as e:
        print(f"  [FAIL] 导入测试失败 — {e}")
        all_ok = False

    # 5. PyTorch + CUDA 信息
    print("\n⚡ 硬件信息:")
    try:
        import torch
        print(f"  PyTorch 版本: {torch.__version__}")
        print(f"  CUDA 可用:   {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU:         {torch.cuda.get_device_name(0)}")
            print(f"  显存:        {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")
    except ImportError:
        print("  PyTorch 未安装")

    # 6. 总结
    print("\n" + "=" * 55)
    if all_ok:
        print("✅ 环境检查通过！可以进入阶段2（数据处理）")
    else:
        print("❌ 存在问题，请先解决标记为 FAIL 的项")
        print("   安装命令: pip install -r requirements.txt")
    print("=" * 55)


if __name__ == "__main__":
    main()
