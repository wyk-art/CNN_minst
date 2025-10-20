import torch
print(torch.__version__)
print(torch.cuda.is_available())      # 应该返回 True
print(torch.cuda.device_count())      # GPU 数量
print(torch.cuda.get_device_name(0))  # GPU 名称
