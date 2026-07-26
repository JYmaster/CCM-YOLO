import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体（根据系统环境选择可用字体）
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

x = np.linspace(-10, 10, 400)
y = sigmoid(x)

# 绘制曲线
plt.plot(x, y, label=r'$\sigma(x) = \frac{1}{1 + e^{-x}}$', color='blue', lw=2)
plt.axhline(0.5, color='red', linestyle='--', alpha=0.5) # 在 0.5 处画横线

# 添加中文标签和标题
plt.title("Sigmoid 激活函数曲线")
plt.xlabel("输入值")
plt.ylabel("输出值")
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend()

# 保存或显示
plt.savefig('sigmoid_chinese.png')
plt.show()