# 人脸深度伪造检测（CLIP ViT-L/14 + LN-tuning）

基于 CLIP ViT-L/14 的人脸深度伪造检测：冻结主干，仅微调 50 层 LayerNorm 的缩放 / 偏移参数（约 10.4 万参数，占主干 0.03%），并附 FastAPI 检测服务与可解释可视化。

## 方法要点

- 主干：`openai/clip-vit-large-patch14`，全部冻结
- 微调：仅训练各 LayerNorm 的缩放 / 偏移参数（LN-tuning）
- 训练数据：FF++ / CDFv2 设定（生成器 + 真实人脸，配置见 `config/datasets/`）
- 评测：AUC / F1 / 混淆矩阵；阈值校准；跨数据集零微调验证
- 可解释：Grad-CAM 热力图与 ELA 误差图

## 目录结构

```
config/          数据集列表（FF++、CDFv2 训练 / 测试划分）
src/
  model/         检测模型（CLIP 主干 + LN-tuning）
  dataset/       数据集读取与预处理
  encoders/      CLIP 文本 / 图像编码器
  losses/        损失函数
  attacks/       对抗攻击与对抗训练模块（独立于检测主干）
  utils/         配置、日志、检查点工具
webapp.py        FastAPI 服务：单张 / 批量检测、热力图、报告、健康检查
frontend.html    检测前端页面
```

## 运行

```bash
pip install -r requirements.txt
python webapp.py            # http://localhost:8765
```

模型权重为自训产物，不随仓库分发：将训练得到的 `facebook_lntuning_v2.ckpt` 放入 `weights/` 目录（或用环境变量 `MODEL_PATH` 指定路径）后启动；缺失时服务会直接报错提示，不联网下载。
