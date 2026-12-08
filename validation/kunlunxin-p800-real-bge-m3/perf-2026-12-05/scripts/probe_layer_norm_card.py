import torch, time
x=torch.randn(10,512,1024,device='cuda',dtype=torch.bfloat16)
ln=torch.nn.LayerNorm(1024).to('cuda',dtype=torch.bfloat16)
torch.cuda.synchronize(); t0=time.time()
for _ in range(3):
    y=ln(x); y.sum().backward(); torch.cuda.synchronize(); ln.zero_grad(set_to_none=True)
print('OK',torch.cuda.get_device_name(0),'s=%.3f'%((time.time()-t0)/3))
