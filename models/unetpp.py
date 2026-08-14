import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class UNetPP(nn.Module):
    def __init__(self, encoder_name: str = "resnet50", num_classes: int = 2, in_channels: int = 3):
        super().__init__()
        self.model = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=in_channels,
            classes=num_classes,
        )

    def forward(self, x):
        return self.model(x)

    def load_ssl_encoder(self, ssl_encoder_state: dict):
        """Load SSL pretrained weights into the encoder."""
        encoder_state = self.model.encoder.state_dict()
        matched = {k: v for k, v in ssl_encoder_state.items() if k in encoder_state and v.shape == encoder_state[k].shape}
        encoder_state.update(matched)
        self.model.encoder.load_state_dict(encoder_state, strict=False)
        print(f"SSL encoder: loaded {len(matched)}/{len(encoder_state)} layers")


def segmentation_loss(pred, target, smooth: float = 1.0):
    """Dice + BCE combined loss."""
    if target.dim() == 4 and target.shape[-1] == 1:
        target = target.squeeze(-1)
    bce = nn.CrossEntropyLoss()(pred, target)

    pred_soft = torch.softmax(pred, dim=1)
    target_one_hot = nn.functional.one_hot(target, pred.shape[1]).permute(0, 3, 1, 2).float()
    intersection = (pred_soft * target_one_hot).sum(dim=(2, 3))
    dice = 1 - (2 * intersection + smooth) / (pred_soft.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3)) + smooth)
    return bce + dice.mean()
