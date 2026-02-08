import torch
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Version: {torch.version.cuda}")
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"Device Name: {torch.cuda.get_device_name(0)}")

# 测试生成张量（不报错即成功）
try:
    x = torch.randn(1).cuda()
    print("RTX 5070 Ti is working correctly!")
except Exception as e:
    print(f"Error: {e}")
    print(f"Error: {e}")
    #sss