import torch
import torch.nn as nn
from torch.nn import functional as F
from timm.models.swin_transformer import swin_base_patch4_window12_384_in22k, SwinTransformer

# -------------------------------------------------------------
# Monkey-patching SwinTransformer to extract intermediate features
# -------------------------------------------------------------
def forward_features(self, x):
    x = self.patch_embed(x)
    if self.absolute_pos_embed is not None:
        x = x + self.absolute_pos_embed
    x = self.pos_drop(x)

    hide=[]
    for layer in self.layers:
        x = layer(x)
        hide.append(x)

    x = self.norm(x)  # B L C
    return hide

def forward(self, x):
    x = self.forward_features(x)
    return x

SwinTransformer.forward_features = forward_features
SwinTransformer.forward = forward

# -------------------------------------------------------------
# DeepLabv3+ Components
# -------------------------------------------------------------
class BasicBlock(nn.Module):
    def __init__(self, channel_num):
        super(BasicBlock, self).__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(channel_num, 48, 1, padding=0),
            nn.GroupNorm(num_groups=8, num_channels=48),
            nn.GELU(),
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(48, channel_num, 3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=channel_num),
            nn.GELU(),
        )
        self.relu = nn.GELU()

    def forward(self, x):
        residual = x
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = x + residual
        return x

class ASPP(nn.Module):
    def __init__(self, image_dim=384, head=1):
        super(ASPP, self).__init__()
        self.image_dim = image_dim
        self.Residual2 = BasicBlock(channel_num=head)
        self.pixel_shuffle = nn.PixelShuffle(2)
        self.head = head

    def forward(self, x):
        x21 = F.interpolate(x, size=(self.image_dim, self.image_dim), mode='bilinear',
                            align_corners=True)
        return x21

class Transformer_Regression(nn.Module):
    def __init__(self, image_dim=384, dim_patch=4, num_classes=3, scale=1, feat_dim=128):
        super(Transformer_Regression, self).__init__()
        self.backbone = swin_base_patch4_window12_384_in22k(pretrained=False)
        self.aux = 1
        self.dim_patch = dim_patch
        self.image_dim = image_dim
        self.num_classes = num_classes
        self.ASPP1 = ASPP(image_dim, head=128)
        self.ASPP2 = ASPP(image_dim, head=128)
        self.feat_dim = feat_dim
        
        self.Classifier_main = nn.Sequential(
            nn.Conv2d(128, self.num_classes, 3, bias=True, padding=1),
        )
        self.Classifier_aux1 = nn.Sequential(
            nn.Conv2d(128, self.num_classes, 3, bias=True, padding=1),
        )

        self.conv1 = nn.Sequential(nn.Conv2d(448, 128, kernel_size=(1, 1), padding=1), nn.GELU())
        self.pixelshufler1 = nn.PixelShuffle(2)
        self.pixelshufler2 = nn.PixelShuffle(4)

    def forward(self, x):
        hide1 = self.backbone(x)
        x1 = []
        x1.append((hide1[0][:, 0:].reshape(-1, 48, 48, 256)))
        x1.append((hide1[1][:, 0:].reshape(-1, 24, 24, 512)))
        x1.append((hide1[2][:, 0:].reshape(-1, 12, 12, 1024)))
        for jk in range(len(x1)):
            x1[jk] = x1[jk].permute(0, 3, 1, 2)
        x1[1] = self.pixelshufler1(x1[1])
        x1[2] = self.pixelshufler2(x1[2])

        x1[0] = torch.cat((x1[0], x1[1], x1[2]), 1)
        x1[0] = self.conv1(x1[0])
        
        Score = dict()
        x_main1 = self.ASPP1(x1[0])
        x_main = self.Classifier_main(x_main1)
        
        x_aux_1 = self.ASPP2(x1[0])
        x_aux_1 = self.Classifier_aux1(x_aux_1)

        Score['seg'] = x_main
        Score['seg_aux_1'] = x_aux_1

        return Score
