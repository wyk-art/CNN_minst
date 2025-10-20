import torch
from torch import nn,optim
import torchvision
from torchvision import datasets,transforms
from models.cnn import CNN

def main():
    #超参数
    batch_size = 64
    epochs = 10
    learning_rate = 0.001

    #数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307, ), (0.3081, ))
    ])

    #数据下载
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    #模型、损失函数、优化
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    #训练循环
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {train_loss/len(train_loader):.4f}")

    torch.save(model.state_dict(), 'mnist_cnn.pth')
    print("Training finished and model saved!")

if __name__ == '__main__':
    main()