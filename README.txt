Fashion-MNIST 时尚单品识别（完整独立版）
人工智能数学基础 · 课程大作业与实测系统

项目概述与课堂汇报
  本项目独立完成从数学建模、纯 NumPy 梯度/神经网络实现、局部梯度特征工程到测试评估与推理预测的
  完整 Fashion-MNIST 10 类服饰识别流程（测试集准确率 89.21%，宏 F1 0.8907）。
  用浏览器打开 Fashion-MNIST课堂汇报.html，方向键（← →）翻页，按 F 全屏。
  配套演讲稿见 Fashion-MNIST六分钟讲稿.txt（单人汇报，约 5 分 40 秒，≤ 6 分钟）。

核心文件说明
  - fashion_mnist.py：完整训练、数学核验、评估与推理入口，涵盖：
      1) 数据校验（MD5 + IDX 文件头）与分层划分（54,000 训练 / 6,000 验证 / 10,000 测试）
      2) 欧氏距离与余弦相似度检索
      3) PCA / SVD 降维、正交性校验与图像重建
      4) 手写 Softmax 回归 + L2 正则 + 中心差分梯度检验
      5) 局部方向梯度直方图（HOG，441 维）特征提取 + 手写两层 ReLU/MLP 反向传播训练与梯度检验
      6) 7 种模型对比、学习曲线、混淆矩阵及易混类别召回率改善分析
      7) 保存最优权重至 best_model.npz，并提供 predict_images() 与命令行推理演示
  - fashion_plots.py：生成全部 8 张实测图表到 figures/。
  - Fashion-MNIST-实验运行版.ipynb：带数学推导、代码与实测输出的完整运行版 Notebook。
  - Fashion-MNIST课堂汇报.html：7 页自包含交互式汇报幻灯片。

复现与推理使用
  先完整解压，再在本目录打开终端。Python 3.12.10、NumPy 2.5.1、
  scikit-learn 1.9.0 和 Matplotlib 3.11.1 已验证。兼容版本见 requirements.txt。

  1. 安装依赖：
     python -m pip install -r requirements.txt

  2. 运行全量训练、数学校验、评估与绘图（生成 metrics.json、best_model.npz 与 figures/）：
     python -X utf8 fashion_mnist.py

  3. 使用已训练好的最优模型对样本做识别推理演示：
     python -X utf8 fashion_mnist.py --demo-predict 10

  4. 如需逐模块查看公式与实测输出，运行 python -m notebook 打开 Fashion-MNIST-实验运行版.ipynb。

提交命名提示
  上传头歌前请按课程要求将压缩包命名为：数学基础_待填队名_待填姓名_Fashion-MNIST.zip（把“待填...”替换为本人信息）。

数据来源和许可
  Zalando Research 官方仓库 https://github.com/zalandoresearch/fashion-mnist#get-the-data
  data/ 内含官方训练和测试的四个 gzip 文件，保留原始 MIT 许可证。
  如文件丢失，从下列基址获取它们，保持文件名不变，放到 data/。
    https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/
  备用基址：
    https://storage.googleapis.com/tensorflow/tf-keras-datasets/
  文件名及 MD5：
    train-images-idx3-ubyte.gz   8d4fb7e6c68d591d4c3dfef9ec88bf0d
    train-labels-idx1-ubyte.gz   25c81989df183df01b3e8a0aad5dffbe
    t10k-images-idx3-ubyte.gz    bef4ecab320f06d8554ea6380940ec79
    t10k-labels-idx1-ubyte.gz    bb300cfdad3c16e7a12a480ee83cd310
  Xiao, H., Rasul, K. & Vollgraf, R. (2017). Fashion-MNIST: a Novel Image Dataset
  for Benchmarking Machine Learning Algorithms. https://arxiv.org/abs/1708.07747
