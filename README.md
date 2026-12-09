# Fashion-MNIST 时尚单品识别（人工智能数学基础课程作业）

基于 **NumPy** 与 **scikit-learn** 构建的端到端 Fashion-MNIST 十类服饰识别项目，涵盖课程要求的数据表示、几何距离度量、SVD/PCA 降维重建、手写 Softmax 与两层 ReLU 神经网络反向传播优化、概率模型对比以及局部梯度特征（HOG）扩展。

## 实验结果汇总（官方 10,000 张测试集）

| 模型 | 验证准确率 | 测试准确率 | 测试 Macro-F1 |
| :--- | :---: | :---: | :---: |
| 分层随机基线 | 10.08% | 10.18% | 0.1018 |
| PCA 64 + 高斯朴素贝叶斯 | 78.80% | 76.56% | 0.7665 |
| PCA 64 + 5-NN（欧氏） | 87.35% | 85.63% | 0.8557 |
| PCA 64 + 5-NN（余弦） | 87.42% | 85.87% | 0.8574 |
| 像素 + 自编 Softmax | 86.32% | 84.28% | 0.8415 |
| PCA 64 + 局部梯度 + 5-NN（余弦） | 89.05% | 88.08% | 0.8799 |
| **像素 + 局部梯度 + 自编两层 MLP** | **90.73%** | **89.21%** | **0.8907** |

加入纯 NumPy 提取的 441 维局部方向梯度直方图（HOG）与手写两层 MLP 后，易混类别的测试召回率明显提升：外套 `+9.40%`（`77.60% → 87.00%`）、T 恤 `+6.90%`（`84.90% → 91.80%`）、衬衫 `+4.10%`（`56.40% → 60.50%`）、套头衫 `+3.60%`（`79.30% → 82.90%`）。

## 目录结构

- `fashion_mnist.py`：完整数据校验、数学模块实现、模型训练、指标输出与推理脚本
- `fashion_plots.py`：生成 `figures/` 下全部 8 张实测可视化图表
- `Fashion-MNIST-实验运行版.ipynb`：包含公式推导、代码与实时输出的完整 Jupyter Notebook
- `Fashion-MNIST课堂汇报.html`：7 页交互式课堂汇报演示文稿（浏览器打开，方向键翻页）
- `Fashion-MNIST六分钟讲稿.txt`：配套单人课堂汇报演讲稿（约 5 分 40 秒）
- `best_model.npz` & `metrics.json`：已训练最优 MLP 模型权重与完整实验指标
- `data/`：Zalando Research 官方 Fashion-MNIST 数据集（含 MIT 许可证）
- `figures/`：实测生成图表

## 快速运行

```bash
pip install -r requirements.txt
# 复跑全流程训练、数学校验与图表生成
python -X utf8 fashion_mnist.py
# 使用已保存的 best_model.npz 对测试集前 10 张样本做推理演示
python -X utf8 fashion_mnist.py --demo-predict 10
```
