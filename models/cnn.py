import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        #第一层卷积：1通道（灰度）->32通道
        self.conv1 = nn.Conv2d(1, 32,3, 1)
        # 第二层卷积：32->64通道
        self.conv2 = nn.Conv2d(32, 64, 3, 1)

        #全连接层
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x,2)
        x = torch.flatten(x,1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x