"""
西瓜书实践：基于CNN的MNIST手写数字识别
作者：CowdingPows
日期：2025-10-24
"""

import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

def create_cnn_model():
    """
    创建卷积神经网络模型
    网络结构：
    - Conv2D(32, 3x3, ReLU) + MaxPooling2D(2x2)
    - Conv2D(64, 3x3, ReLU) + MaxPooling2D(2x2)
    - Flatten + Dense(128, ReLU) + Dense(10, Softmax)
    """
    model = models.Sequential([
        # 第一个卷积层：32个3x3卷积核，ReLU激活
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        # 第一个池化层：2x2最大池化
        layers.MaxPooling2D((2, 2)),

        # 第二个卷积层：64个3x3卷积核，ReLU激活
        layers.Conv2D(64, (3, 3), activation='relu'),
        # 第二个池化层：2x2最大池化
        layers.MaxPooling2D((2, 2)),

        # 展平层：将2D特征图转换为1D向量
        layers.Flatten(),

        # 全连接层：128个神经元，ReLU激活
        layers.Dense(128, activation='relu'),
        # 输出层：10个神经元（对应0-9数字），Softmax激活
        layers.Dense(10, activation='softmax')
    ])

    return model

def prepare_data():
    """
    准备MNIST数据集
    - 加载MNIST数据
    - 归一化像素值到[0,1]
    - 将标签转换为one-hot编码
    """
    print("正在加载MNIST数据集...")

    # 加载MNIST数据集
    (train_images, train_labels), (test_images, test_labels) = mnist.load_data()

    # 数据预处理
    # 归一化：将像素值从[0,255]缩放到[0,1]
    train_images = train_images.reshape((60000, 28, 28, 1)).astype('float32') / 255.0
    test_images = test_images.reshape((10000, 28, 28, 1)).astype('float32') / 255.0

    # 标签预处理：将整数标签转换为one-hot编码
    train_labels = to_categorical(train_labels)
    test_labels = to_categorical(test_labels)

    print(f"训练数据形状: {train_images.shape}")
    print(f"测试数据形状: {test_images.shape}")

    return train_images, train_labels, test_images, test_labels

def train_model(model, train_images, train_labels, epochs=10, batch_size=64):
    """
    训练CNN模型
    """
    print("\n开始训练模型...")

    # 编译模型
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    # 训练模型
    history = model.fit(train_images, train_labels,
                       epochs=epochs,
                       batch_size=batch_size,
                       validation_split=0.2,
                       verbose=1)

    return history

def evaluate_model(model, test_images, test_labels):
    """
    评估模型性能
    """
    print("\n开始评估模型...")

    # 在测试集上评估模型
    test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)

    print(f"测试集准确率: {test_acc:.4f}")
    print(f"测试集损失: {test_loss:.4f}")

    return test_loss, test_acc

def plot_training_history(history):
    """
    绘制训练过程的历史图表
    """
    plt.figure(figsize=(12, 4))

    # 绘制准确率曲线
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='训练准确率')
    plt.plot(history.history['val_accuracy'], label='验证准确率')
    plt.title('模型准确率')
    plt.xlabel('Epoch')
    plt.ylabel('准确率')
    plt.legend()

    # 绘制损失曲线
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='训练损失')
    plt.plot(history.history['val_loss'], label='验证损失')
    plt.title('模型损失')
    plt.xlabel('Epoch')
    plt.ylabel('损失')
    plt.legend()

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

def visualize_predictions(model, test_images, test_labels, num_samples=10):
    """
    可视化预测结果
    """
    # 获取预测结果
    predictions = model.predict(test_images[:num_samples])
    predicted_labels = np.argmax(predictions, axis=1)
    true_labels = np.argmax(test_labels[:num_samples], axis=1)

    # 创建可视化
    plt.figure(figsize=(15, 3))
    for i in range(num_samples):
        plt.subplot(1, num_samples, i + 1)
        plt.imshow(test_images[i].reshape(28, 28), cmap='gray')
        plt.title(f'预测: {predicted_labels[i]}\n实际: {true_labels[i]}')
        plt.axis('off')

        # 如果预测错误，用红色标题
        if predicted_labels[i] != true_labels[i]:
            plt.gca().title.set_color('red')

    plt.tight_layout()
    plt.savefig('predictions.png', dpi=300, bbox_inches='tight')
    plt.show()

def save_results(test_acc, test_loss, model_summary):
    """
    保存实验结果到文件
    """
    results = f"""
西瓜书实践：CNN MNIST手写数字识别实验报告
====================================

实验任务：使用卷积神经网络进行MNIST手写数字识别

网络架构：
{model_summary}

实验结果：
- 测试集准确率: {test_acc:.4f} ({test_acc*100:.2f}%)
- 测试集损失: {test_loss:.4f}

网络结构说明：
1. 输入层：28x28x1的灰度图像
2. 第一个卷积层：32个3x3卷积核，ReLU激活函数
3. 第一个池化层：2x2最大池化
4. 第二个卷积层：64个3x3卷积核，ReLU激活函数
5. 第二个池化层：2x2最大池化
6. 展平层：将2D特征转换为1D向量
7. 全连接层：128个神经元，ReLU激活函数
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
证明了CNN在图像识别任务中的有效性。
"""

    with open('实验结果报告.txt', 'w', encoding='utf-8') as f:
        f.write(results)

    print("实验结果已保存到文件：实验结果报告.txt")

def main():
    """
    主函数：执行完整的CNN训练和测试流程
    """
    print("=" * 50)
    print("西瓜书实践：卷积神经网络MNIST识别实验")
    print("=" * 50)

    # 1. 准备数据
    train_images, train_labels, test_images, test_labels = prepare_data()

    # 2. 创建模型
    print("\n正在构建CNN模型...")
    model = create_cnn_model()

    # 打印模型结构
    print("\n模型结构：")
    model.summary()

    # 3. 训练模型
    history = train_model(model, train_images, train_labels, epochs=10)

    # 4. 评估模型
    test_loss, test_acc = evaluate_model(model, test_images, test_labels)

    # 5. 可视化训练过程
    print("\n生成训练过程图表...")
    plot_training_history(history)

    # 6. 可视化预测结果
    print("生成预测结果可视化...")
    visualize_predictions(model, test_images, test_labels)

    # 7. 保存实验结果
    model_summary = []
    model.summary(print_fn=lambda x: model_summary.append(x))
    save_results(test_acc, test_loss, '\n'.join(model_summary))

    print("\n实验完成！")
    print("生成文件：")
    print("- 训练历史图表：training_history.png")
    print("- 预测结果可视化：predictions.png")
    print("- 实验结果报告：实验结果报告.txt")

if __name__ == "__main__":
    main()