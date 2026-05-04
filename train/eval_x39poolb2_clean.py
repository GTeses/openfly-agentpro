import os

# base + x39poolb2 LoRA 对照实验（turn-bucket curriculum / clean eval）：
# 1. 加载 x39poolb2 的 LoRA
# 2. 注入 x39poolb2 的自定义动作统计
# 3. 不启用旧的生成式 Intent/<ACT> 解析
# 4. 不显示旧版 prompt-pooling intent_head，避免与当前训练侧双头语义混淆
os.environ["OPENFLY_RUN_DIR"] = "./runs/n0+b8+x39poolb2"
os.environ["OPENFLY_LOAD_LORA"] = "1"
os.environ["OPENFLY_LOAD_CUSTOM_STATS"] = "1"
os.environ["OPENFLY_USE_INTENT_PARSE"] = "0"
os.environ["OPENFLY_FORCE_GENERATIVE_INTENT_PARSE"] = "0"
os.environ["OPENFLY_SHOW_INTENT_HEAD"] = "0"
os.environ["OPENFLY_UNNORM_KEY"] = "vln"

from myeval import main


if __name__ == "__main__":
    main()
