import os

# 纯 base 对照实验：
# 1. 不加载 LoRA
# 2. 不注入自定义统计
# 3. 不启用 Intent + <ACT> 解析
os.environ["OPENFLY_LOAD_LORA"] = "0"
os.environ["OPENFLY_LOAD_CUSTOM_STATS"] = "0"
os.environ["OPENFLY_USE_INTENT_PARSE"] = "0"
os.environ["OPENFLY_UNNORM_KEY"] = "vln_norm"

from myeval import main


if __name__ == "__main__":
    main()
