import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        #第一层卷积：1通道（灰度）->16通道
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16,3, 1,2),
        #激活函数
            nn.ReLU(),
        #池化、下采样
            nn.MaxPool2d(kernel_size=2),
        )
        # 第二层卷积：16->32通道
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, 1, 2),
            # 激活函数
            nn.ReLU(),
            # 池化、下采样
            nn.MaxPool2d(kernel_size=2),
        )

        #建立全卷积连接层
        self.out = nn.Linear(2048, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)
        output = self.out(x)
        return output