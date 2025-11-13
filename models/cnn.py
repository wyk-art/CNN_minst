import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        #第一层卷积：1通道（灰度）->32通道
        self.conv1 = nn.Conv2d(1, 32,3, 1,1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2)  # (-> 14x14)
        # 第二层卷积：32->64通道
        self.conv2 = nn.Conv2d(32, 64, 3, 1,1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2)

        #全连接层
        self.fc1 = nn.Linear(3136, 128)
        self.bn_fc1 = nn.BatchNorm1d(128)  # 1D BatchNorm 用于 FC 层
        self.dropout = nn.Dropout(0.5)  # 强大的 Dropout
        self.out = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = x.view(x.size(0), -1)  # 形状变为 [Batch, 3136]
        x = self.fc1(x)
        x = self.bn_fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.out(x)
        return x