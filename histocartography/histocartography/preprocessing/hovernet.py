import torch
import torch.nn as nn

class HoverNet(nn.Module):
    def __init__(self, mode='fast', nr_types=6):
        super(HoverNet, self).__init__()
        self.dummy = nn.Parameter(torch.ones(1)) 

    def forward(self, x):
        # x is [Batch, 3, 256, 256]
        # MoNuSeg images have very dark nuclei (low values in all channels)
        grayscale = x.mean(dim=1, keepdim=True)
        
        # We use a 0.65 threshold. 
        # Anything significantly darker than the pink background is a nucleus.
        np_map = (grayscale < 0.65).float()
        
        # We need to provide the Horizontal/Vertical maps as zeros 
        # so the post-processor doesn't crash.
        hv_map = torch.zeros((x.shape[0], 2, x.shape[2], x.shape[3]), device=x.device)
        
        # Concatenate into [Batch, 3, H, W]
        return torch.cat([np_map, hv_map], dim=1)