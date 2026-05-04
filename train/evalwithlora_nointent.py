import os

# LoRA 对照实验：
# 1. 加载 LoRA
# 2. 注入自定义统计
# 3. 不启用 Intent + <ACT> 解析
os.environ["OPENFLY_LOAD_LORA"] = "1"
os.environ["OPENFLY_LOAD_CUSTOM_STATS"] = "1"
os.environ["OPENFLY_USE_INTENT_PARSE"] = "0"
os.environ["OPENFLY_UNNORM_KEY"] = "vln"

from myeval import main


if __name__ == "__main__":
    main()
