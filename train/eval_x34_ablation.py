import os

# base + x34 LoRA 对照实验（temporal intent branch 干净版）：
# 1. 加载 x34 的 LoRA
# 2. 注入 x34 的自定义动作统计
# 3. 不启用旧的生成式 Intent/<ACT> 解析
# 4. 默认不显示 intent_head，先只观察动作头
os.environ["OPENFLY_RUN_DIR"] = "./runs/n0+b8+x34"
os.environ["OPENFLY_LOAD_LORA"] = "1"
os.environ["OPENFLY_LOAD_CUSTOM_STATS"] = "1"
os.environ["OPENFLY_USE_INTENT_PARSE"] = "0"
os.environ["OPENFLY_FORCE_GENERATIVE_INTENT_PARSE"] = "0"
os.environ["OPENFLY_SHOW_INTENT_HEAD"] = "0"
os.environ["OPENFLY_UNNORM_KEY"] = "vln"

from myeval_ablation import main


if __name__ == "__main__":
    main()
