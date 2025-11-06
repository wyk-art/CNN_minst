import torch
from torch import nn
import torchvision
from torchvision import datasets,transforms
from torch.utils.data import DataLoader, random_split
from models.cnn import CNN

def get_accuracy(model, device, test_loader):
    model.eval()  # 切换到评估模式 (关闭 Dropout 等)
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)

            output = model(data)  # [batch_size, 10]
            # 找出概率最大的那个数字
            pred = output.argmax(dim=1)  # [batch_size]
            # 累加正确的数量
            correct += pred.eq(target).sum().item()
            total += target.size(0)
    # 切换回训练模式
    model.train()
    # 计算最终准确率 (百分比)
    accuracy = 100. * correct / total
    print(f'\nTest Accuracy: {correct}/{total} ({accuracy:.2f}%)\n')
    return accuracy

def main():
    #超参数
    batch_size = 64
    epochs = 10
    learning_rate = 0.001
    best_accuracy = 0.0

    #数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307, ), (0.3081, ))
    ])

    #数据下载
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    #1、先加载完整的“训练”数据集
    full_train_dataset = datasets.MNIST(
        './data',
        train=True,
        download=True,
        transform=transform
    )
    # 2. 计算 90% 和 10% 的大小
    total_size = len(full_train_dataset)
    train_size = int(0.9 * total_size)  # 90% 用于训练
    val_size = total_size - train_size  # 10% 用于验证

    # 3. 使用 random_split 来分割数据集
    train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])

    # 4. 现在你有了两个 DataLoader！
    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1000,  # 验证时 batch size 可以大一点
        shuffle=False
    )
    #模型、损失函数、优化
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    #训练循环
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()#反向传播，计算梯度
            optimizer.step()#应用梯度
            train_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {train_loss/len(train_loader):.4f}")
    current_acc = get_accuracy(model, device, val_loader)
    save_path = f"mnist_cnn_acc_{current_acc:.2f}.pth"
    torch.save(model.state_dict(), save_path)
    print("Training finished and model saved!")

if __name__ == '__main__':
    main()