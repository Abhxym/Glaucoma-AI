import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.ReLU(), nn.Linear(512, out_dim)
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


# ── SimCLR ──────────────────────────────────────────────────────────────────

class SimCLRModel(nn.Module):
    def __init__(self, encoder_name: str = "resnet50", out_dim: int = 256):
        super().__init__()
        self.encoder = timm.create_model(encoder_name, pretrained=True, num_classes=0)
        self.projector = ProjectionHead(self.encoder.num_features, out_dim)

    def forward(self, x):
        return self.projector(self.encoder(x))


def simclr_loss(z1, z2, temperature: float = 0.07):
    z = torch.cat([z1, z2], dim=0)
    sim = F.cosine_similarity(z.unsqueeze(1), z.unsqueeze(0), dim=-1) / temperature
    n = z1.size(0)
    labels = torch.cat([torch.arange(n, 2 * n), torch.arange(n)]).to(z.device)
    mask = torch.eye(2 * n, dtype=torch.bool, device=z.device)
    sim.masked_fill_(mask, float("-inf"))
    return F.cross_entropy(sim, labels)


# ── DINO (simplified self-distillation) ─────────────────────────────────────

class DINOModel(nn.Module):
    def __init__(self, encoder_name: str = "resnet50", out_dim: int = 256):
        super().__init__()
        self.student = timm.create_model(encoder_name, pretrained=True, num_classes=0)
        self.teacher = timm.create_model(encoder_name, pretrained=True, num_classes=0)
        feat_dim = self.student.num_features
        self.student_head = ProjectionHead(feat_dim, out_dim)
        self.teacher_head = ProjectionHead(feat_dim, out_dim)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        for p in self.teacher_head.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update_teacher(self, momentum: float = 0.996):
        for s, t in zip(self.student.parameters(), self.teacher.parameters()):
            t.data.mul_(momentum).add_(s.data, alpha=1 - momentum)
        for s, t in zip(self.student_head.parameters(), self.teacher_head.parameters()):
            t.data.mul_(momentum).add_(s.data, alpha=1 - momentum)

    def forward(self, x1, x2):
        s1 = self.student_head(self.student(x1))
        s2 = self.student_head(self.student(x2))
        with torch.no_grad():
            t1 = self.teacher_head(self.teacher(x1))
            t2 = self.teacher_head(self.teacher(x2))
        return s1, s2, t1, t2


def dino_loss(s1, s2, t1, t2, temp_s: float = 0.1, temp_t: float = 0.04):
    def cross_entropy(p, q):
        q = F.softmax(q / temp_t, dim=-1).detach()
        p = F.log_softmax(p / temp_s, dim=-1)
        return -(q * p).sum(dim=-1).mean()
    return (cross_entropy(s1, t2) + cross_entropy(s2, t1)) / 2
