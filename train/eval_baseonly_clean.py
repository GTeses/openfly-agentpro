import os

# 纯 base 对照实验（干净版）：
# 1. 不加载 LoRA
# 2. 不注入自定义统计
# 3. 不启用旧的生成式 Intent/<ACT> 解析
# 4. 不显示 intent_head 输出，避免干扰动作对照
os.environ["OPENFLY_LOAD_LORA"] = "0"
os.environ["OPENFLY_LOAD_CUSTOM_STATS"] = "0"
os.environ["OPENFLY_USE_INTENT_PARSE"] = "0"
os.environ["OPENFLY_FORCE_GENERATIVE_INTENT_PARSE"] = "0"
os.environ["OPENFLY_SHOW_INTENT_HEAD"] = "0"
# 与你旧版成功评估链保持一致，base 对照使用 vlnv1。
os.environ["OPENFLY_UNNORM_KEY"] = "vlnv1"

from myeval import main


if __name__ == "__main__":
    main()
