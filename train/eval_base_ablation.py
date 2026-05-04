import os

# base model ablation:
# 1. 不加载 runs 下的 LoRA
# 2. 不注入 runs 下的自定义动作统计
# 3. 不显示 / 不加载 intent head
# 4. 保留碰撞检测 + SafeSR
os.environ["OPENFLY_LOAD_LORA"] = "0"
os.environ["OPENFLY_LOAD_CUSTOM_STATS"] = "0"
os.environ["OPENFLY_USE_INTENT_PARSE"] = "0"
os.environ["OPENFLY_FORCE_GENERATIVE_INTENT_PARSE"] = "0"
os.environ["OPENFLY_SHOW_INTENT_HEAD"] = "0"
os.environ["OPENFLY_UNNORM_KEY"] = "vlnv1"

from myeval_ablation_base import main


if __name__ == "__main__":
    main()
