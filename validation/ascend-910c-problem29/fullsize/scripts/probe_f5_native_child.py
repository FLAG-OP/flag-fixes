
import torch, torch.nn.functional as F, json, sys
torch.manual_seed(11)
import os
g = torch.Generator().manual_seed(11)
base = torch.randn(37, 257, generator=g)
res = {}
for layout in ("contig", "transposed"):
    xt = (base.t().contiguous().t() if layout == "transposed" else base).to("npu").requires_grad_(True)
    yn = F.gelu(xt)
    gn = (torch.randn_like(yn.float()) + 1.0).to(yn.dtype)
    yn.backward(gn, retain_graph=True)
    torch.npu.synchronize()
    res[layout] = {"fwd": yn.detach().cpu().clone(), "grad": xt.grad.detach().cpu().clone(),
                   "upstream": gn.cpu().clone()}
torch.save(res, sys.argv[1])
print("native child done")
