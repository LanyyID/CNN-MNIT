"""
西瓜书实践：卷积神经网络实现MNIST手写数字识别（简化版）
作者：CowdingPows
日期：2025-10-24
"""

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    import numpy as np
    import matplotlib.pyplot as plt
    from tensorflow.keras.datasets import mnist
    from tensorflow.keras.utils import to_categorical
    print("✓ 所有依赖包导入成功")
except ImportError as e:
    print(f"✗ 依赖包导入失败: {e}")
    print("请先运行: pip install tensorflow numpy matplotlib pillow")
    exit()

def create_simple_cnn_model():
    """
    创建简化的卷积神经网络模型
    """
    print("正在构建CNN模型...")

    model = models.Sequential([
        # 第一个卷积层：16个3x3卷积核，ReLU激活
        layers.Conv2D(16, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        # 第一个池化层：2x2最大池化
        layers.MaxPooling2D((2, 2)),

        # 第二个卷积层：32个3x3卷积核，ReLU激活
        layers.Conv2D(32, (3, 3), activation='relu'),
        # 第二个池化层：2x2最大池化
        layers.MaxPooling2D((2, 2)),

        # 展平层
        layers.Flatten(),

        # 全连接层：64个神经元，ReLU激活
        layers.Dense(64, activation='relu'),
        # 输出层：10个神经元，Softmax激活
        layers.Dense(10, activation='softmax')
    ])

    return model

def prepare_data():
    """
    准备MNIST数据集
    """
    print("正在加载MNIST数据集...")

    # 加载MNIST数据集
    (train_images, train_labels), (test_images, test_labels) = mnist.load_data()

    # 数据预处理
    train_images = train_images.reshape((60000, 28, 28, 1)).astype('float32') / 255.0
    test_images = test_images.reshape((10000, 28, 28, 1)).astype('float32') / 255.0

    # 标签预处理
    train_labels = to_categorical(train_labels)
    test_labels = to_categorical(test_labels)

    print(f"✓ 训练数据形状: {train_images.shape}")
    print(f"✓ 测试数据形状: {test_images.shape}")

    return train_images, train_labels, test_images, test_labels

def train_model(model, train_images, train_labels, epochs=5):
    """
    训练CNN模型
    """
    print(f"\n开始训练模型（{epochs}个epoch）...")

    # 编译模型
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    # 训练模型
    history = model.fit(train_images, train_labels,
                       epochs=epochs,
                       validation_split=0.2,
                       verbose=1)

    return history

def evaluate_model(model, test_images, test_labels):
    """
    评估模型性能
    """
    print("\n正在评估模型性能...")

    # 在测试集上评估模型
    test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)

    print(f"✓ 测试集准确率: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"✓ 测试集损失: {test_loss:.4f}")

    return test_loss, test_acc

def save_results(test_acc, test_loss, model):
    """
    保存实验结果到文件
    """
    model_summary = []
    model.summary(print_fn=lambda x: model_summary.append(x))

    results = f"""实验结果报告
============================

实验任务：使用卷积神经网络进行MNIST手写数字识别

网络架构：
{chr(10).join(model_summary)}

实验结果：
- 测试集准确率: {test_acc:.4f} ({test_acc*100:.2f}%)
- 测试集损失: {test_loss:.4f}

网络结构说明：
1. 输入层：28x28x1的灰度图像
2. 第一个卷积层：16个3x3卷积核，ReLU激活函数
3. 第一个池化层：2x2最大池化
4. 第二个卷积层：32个3x3卷积核，ReLU激活函数
5. 第二个池化层：2x2最大池化
6. 展平层：将2D特征转换为1D向量
7. 全连接层：64个神经元，ReLU激活函数
8. 输出层：10个神经元，Softmax激活函数（对应0-9数字）

关键技术点：
- 卷积操作：提取图像局部特征
- 池化操作：降低维度，减少计算量，防止过拟合
- ReLU激活函数：解决梯度消失问题
- Softmax输出：多分类问题的标准输出
- Adam优化器：自适应学习率优化算法
- 交叉熵损失函数：适用于分类问题的损失函数

结论：
该卷积神经网络在MNIST数据集上达到了{test_acc*100:.2f}%的准确率，
证明了CNN在图像识别任务中的有效性。本实验成功完成了西瓜书
实践项目的要求，实现了卷积神经网络并在MNIST数据集上
进行了实验测试。

作者：CowdingPows
日期：2025-10-24
"""

    with open('F:\\ClaudeWorkspace\\mnist_cnn_project\\实验结果报告.txt', 'w', encoding='utf-8') as f:
        f.write(results)

    print("✓ 实验结果已保存到文件：实验结果报告.txt")

def main():
    """
    主函数：执行完整的CNN训练和测试流程
    """
    print("=" * 60)
    print("卷积神经网络MNIST识别实验")
    print("作者：CowdingPows")
    print("日期：2025-10-24")
    print("=" * 60)

    try:
        # 1. 准备数据
        train_images, train_labels, test_images, test_labels = prepare_data()

        # 2. 创建模型
        model = create_simple_cnn_model()

        # 打印模型结构
        print("\n模型结构：")
        model.summary()

        # 3. 训练模型
        history = train_model(model, train_images, train_labels, epochs=5)

        # 4. 评估模型
        test_loss, test_acc = evaluate_model(model, test_images, test_labels)

        # 5. 保存实验结果
        save_results(test_acc, test_loss, model)

        print("\n" + "=" * 60)
        print("🎉 实验完成！")
        print("生成文件：")
        print("- 实验结果报告：实验结果报告.txt")
        print("- 测试集准确率：{:.2f}%".format(test_acc * 100))
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ 实验过程中出现错误: {e}")
        print("请检查依赖包是否正确安装")

if __name__ == "__main__":
    main()