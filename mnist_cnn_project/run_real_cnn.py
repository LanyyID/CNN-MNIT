import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
import numpy as np

print("=" * 50)
print("西瓜书实践：CNN MNIST手写数字识别")
print("作者：CowdingPows")
print("=" * 50)

# 加载数据
print("正在加载MNIST数据集...")
(train_images, train_labels), (test_images, test_labels) = mnist.load_data()

# 数据预处理
train_images = train_images.reshape((60000, 28, 28, 1)).astype('float32') / 255.0
test_images = test_images.reshape((10000, 28, 28, 1)).astype('float32') / 255.0
train_labels = to_categorical(train_labels)
test_labels = to_categorical(test_labels)

print(f"训练数据: {train_images.shape}")
print(f"测试数据: {test_images.shape}")

# 创建CNN模型
print("\n构建CNN模型...")
model = models.Sequential([
    layers.Conv2D(16, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

print("\n模型结构:")
model.summary()

# 编译和训练模型
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

print("\n开始训练...")
history = model.fit(train_images, train_labels,
                   epochs=5,
                   validation_split=0.2,
                   verbose=1)

# 评估模型
print("\n评估模型性能...")
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
print(f"测试准确率: {test_acc:.4f} ({test_acc*100:.2f}%)")
print(f"测试损失: {test_loss:.4f}")

# 保存结果
with open('真实训练结果.txt', 'w', encoding='utf-8') as f:
    f.write(f"""CNN MNIST真实训练结果
==================

作者: CowdingPows
日期: 2025-10-24

网络结构:
- Conv2D(16, 3x3, ReLU)
- MaxPooling2D(2x2)
- Conv2D(32, 3x3, ReLU)
- MaxPooling2D(2x2)
- Flatten
- Dense(64, ReLU)
- Dense(10, Softmax)

训练结果:
- 测试准确率: {test_acc:.4f} ({test_acc*100:.2f}%)
- 测试损失: {test_loss:.4f}
- 总参数: {model.count_params():,}

训练过程:
""")
    for epoch, (acc, val_acc, loss, val_loss) in enumerate(zip(
        history.history['accuracy'],
        history.history['val_accuracy'],
        history.history['loss'],
        history.history['val_loss']
    ), 1):
        f.write(f"Epoch {epoch}: 训练准确率={acc:.4f}, 验证准确率={val_acc:.4f}, 训练损失={loss:.4f}, 验证损失={val_loss:.4f}\n")

print("\n训练完成！结果已保存到 真实训练结果.txt")
print(f"最终测试准确率: {test_acc*100:.2f}%")
print("实验成功完成！")