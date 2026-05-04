import os

# x39poolb2 避障消融实验（纯反应式 / 无 SafetyShield / 无 Planner / 无语义重置）：
# 1. 加载 x39poolb2 的 LoRA
# 2. 注入 x39poolb2 的自定义动作统计
# 3. 不启用旧的生成式 Intent/<ACT> 解析
# 4. 评估时保留 B2 的动作主路径，但彻底移除推理链上的避障仲裁模块
os.environ["OPENFLY_RUN_DIR"] = "./runs/n0+b8+x39poolb2"
os.environ["OPENFLY_LOAD_LORA"] = "1"
os.environ["OPENFLY_LOAD_CUSTOM_STATS"] = "1"
os.environ["OPENFLY_USE_INTENT_PARSE"] = "0"
os.environ["OPENFLY_FORCE_GENERATIVE_INTENT_PARSE"] = "0"
os.environ["OPENFLY_SHOW_INTENT_HEAD"] = "0"
os.environ["OPENFLY_UNNORM_KEY"] = "vln"

from myeval_no_obstacle import main


if __name__ == "__main__":
    main()
