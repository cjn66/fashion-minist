Fashion-MNIST 时尚单品分类
人工智能数学基础课程大作业

解压后，在本目录打开终端。项目已附官方数据、实测图表和模型权重。
详见 README.md 的七种模型对比、六个数学模块和数据引用。

查看成果
  Fashion-MNIST-实验运行版.ipynb    逐模块说明及已执行的表格与图表
  Fashion-MNIST课堂汇报.html        浏览器离线打开，按 ← / → 翻页，按 F 切换全屏
  Fashion-MNIST六分钟讲稿.txt       与七页 HTML 配套，计划汇报用时 5 分 40 秒
  metrics.json                     完整评估指标、混淆矩阵与训练历史
  best_model.npz                   验证集选出检查点的两层 MLP 权重

运行命令
  python -m pip install -r requirements.txt
  python -X utf8 fashion_mnist.py                    重新训练、评估、绘图
  python -X utf8 fashion_mnist.py --demo-predict 10  用随包权重预测 10 张测试图
  python -m notebook                                启动 Jupyter 查看或复跑 Notebook

本地复跑环境
  Python 3.12.10、NumPy 2.5.1、scikit-learn 1.9.0、Matplotlib 3.11.1

数据来源
  Zalando Research，Fashion-MNIST
  https://github.com/zalandoresearch/fashion-mnist#get-the-data
  原始四个 gzip 文件及许可证位于 data/，运行时会校验 MD5 和 IDX 文件头。
  Xiao、Rasul 和 Vollgraf（2017），https://arxiv.org/abs/1708.07747
