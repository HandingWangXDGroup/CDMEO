import torch
import torch.nn as nn

class DiffusionClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        # 图像处理通道
        self.image_conv = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),  # 8x20x20
            nn.ReLU(),
            nn.AvgPool2d(2), # 8x10x10
            nn.Conv2d(8, 16, 3, padding=1),  # 16x10x10
            nn.ReLU(),
            nn.AvgPool2d(2)  # 16x5x5
        )

        self.time_embed = nn.Embedding(100, 32)

        self.ln = nn.LayerNorm(16 * 5 * 5 + 32)

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(16 * 5 * 5 + 32, 128),  # 合并特征维度
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 2)
        )

    def forward(self, x, t):
        img_feat = self.image_conv(x)
        img_feat = img_feat.view(x.size(0), -1)

        t_feat = self.time_embed(t)

        if t_feat.ndim == 3:
            t_feat = t_feat.squeeze(1)

        combined = torch.cat([img_feat, t_feat], dim=1)
        combined = self.ln(combined)

        return self.classifier(combined)
