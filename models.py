"""Backbone dung chung cho R-CNN va Fast R-CNN (AlexNet / VGG-16, ImageNet pretrained)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import AlexNet_Weights, VGG16_Weights, alexnet, vgg16
from torchvision.ops import roi_pool

# chuan hoa ImageNet
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

ARCH = {
    "alexnet": dict(crop=227, pool=6, feat_c=256, fc_in=9216),
    "vgg16":   dict(crop=224, pool=7, feat_c=512, fc_in=25088),
}


def _trunk(arch, pretrained=True):
    if arch == "alexnet":
        m = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1 if pretrained else None)
        fcs = [m.classifier[1], m.classifier[4]]      # Linear(9216,4096), Linear(4096,4096)
    elif arch == "vgg16":
        m = vgg16(weights=VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
        fcs = [m.classifier[0], m.classifier[3]]      # Linear(25088,4096), Linear(4096,4096)
    else:
        raise ValueError(arch)
    return m.features, fcs


class RCNNNet(nn.Module):
    """Mang phan loai cua R-CNN: anh crop da warp -> (pool5, fc7, logits).

    Giai doan 1 cua R-CNN: tinh chinh mang nay bang softmax tren crop proposal.
    Giai doan 2: lay fc7 lam dac trung cho SVM, pool5 cho bo hoi quy bbox.
    """

    def __init__(self, arch="alexnet", n_classes=4, pretrained=True, dropout=0.5):
        super().__init__()
        self.arch = arch
        cfg = ARCH[arch]
        self.crop = cfg["crop"]
        feats, fcs = _trunk(arch, pretrained)
        self.features = feats
        self.pool = nn.AdaptiveAvgPool2d((cfg["pool"], cfg["pool"])) if arch == "alexnet" \
            else nn.Identity()
        self.fc6, self.fc7 = fcs
        self.drop = nn.Dropout(dropout)
        self.cls = nn.Linear(4096, n_classes + 1)     # +1 cho lop nen
        nn.init.normal_(self.cls.weight, std=0.01); nn.init.zeros_(self.cls.bias)

    def forward(self, x, return_feats=False):
        p5 = self.pool(self.features(x)).flatten(1)
        f6 = F.relu(self.fc6(p5))
        f7 = F.relu(self.fc7(self.drop(f6)))
        logits = self.cls(self.drop(f7))
        if return_feats:
            return logits, p5, f7
        return logits


class FastRCNN(nn.Module):
    """Fast R-CNN: 1 luot conv cho CA anh, roi RoI pooling cho moi vung de xuat.

    Khac biet co ban voi R-CNN:
      - R-CNN: N proposal -> N luot forward CNN (tinh lai dac trung chong cheo).
      - Fast R-CNN: 1 luot forward -> RoI pool tren feature map dung chung.
    Them vao: 2 dau ra song song (softmax K+1 va hoi quy bbox 4*(K+1)) huan luyen
    chung bang mat mat da nhiem vu, nen khong con SVM + ridge roi rac nhu R-CNN.
    """

    def __init__(self, arch="vgg16", n_classes=4, pretrained=True, dropout=0.5,
                 stride=16):
        """stride=16: bo maxpool cuoi (thu thuat cua bai bao Fast R-CNN).
        stride=8:  bo hai maxpool cuoi -> feature map min gap 4 lan, giup vat the
                   nho (xe may trung vi 31 px) co anchor/RoI sat hon."""
        super().__init__()
        self.arch = arch
        cfg = ARCH[arch]
        feats, fcs = _trunk(arch, pretrained)
        layers = list(feats)
        n_drop = {32: 0, 16: 1, 8: 2, 4: 3}[stride]
        for _ in range(n_drop):
            last_pool = max(i for i, l in enumerate(layers) if isinstance(l, nn.MaxPool2d))
            del layers[last_pool]
        self.features = nn.Sequential(*layers)
        self.stride = stride
        self.spatial_scale = 1.0 / stride
        self.roi_size = cfg["pool"]
        self.feat_c = cfg["feat_c"]
        self.fc6, self.fc7 = fcs
        self.drop = nn.Dropout(dropout)
        self.cls_score = nn.Linear(4096, n_classes + 1)
        self.bbox_pred = nn.Linear(4096, 4 * (n_classes + 1))
        nn.init.normal_(self.cls_score.weight, std=0.01); nn.init.zeros_(self.cls_score.bias)
        nn.init.normal_(self.bbox_pred.weight, std=0.001); nn.init.zeros_(self.bbox_pred.bias)
        # dong bang conv1 (bai bao: cac tang dau khong can tinh chinh)
        for i, l in enumerate(self.features):
            if isinstance(l, nn.Conv2d):
                for p in l.parameters():
                    p.requires_grad = False
                break

    def backbone(self, images):
        return self.features(images)

    def head(self, fmap, rois, chunk=0):
        """rois: (R,5) = [batch_idx, x1, y1, x2, y2] o toa do ANH DA SCALE."""
        if chunk and len(rois) > chunk:
            outs = [self.head(fmap, rois[i:i + chunk]) for i in range(0, len(rois), chunk)]
            return (torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs]))
        p = roi_pool(fmap, rois, (self.roi_size, self.roi_size), self.spatial_scale)
        p = p.flatten(1)
        f6 = F.relu(self.fc6(p))
        f7 = F.relu(self.fc7(self.drop(f6)))
        f7 = self.drop(f7)
        return self.cls_score(f7), self.bbox_pred(f7)

    def forward(self, images, rois, chunk=0):
        return self.head(self.backbone(images), rois, chunk=chunk)


def smooth_l1(pred, target, beta=1.0):
    d = (pred - target).abs()
    return torch.where(d < beta, 0.5 * d * d / beta, d - 0.5 * beta)


def normalize(x, device):
    """x: uint8 tensor (B,3,H,W) hoac float [0,1] -> chuan hoa ImageNet."""
    if x.dtype == torch.uint8:
        x = x.float() / 255.0
    return (x - MEAN.to(device)) / STD.to(device)


def truncated_svd(linear, rank):
    """Nen mot tang fc bang SVD cat ngan (muc 3.1 bai bao Fast R-CNN):
    W (u x v) ~ U_t S_t V_t^T  ->  hai tang fc, giam ~rank*(u+v)/(u*v) chi phi."""
    W = linear.weight.data
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    U, S, Vh = U[:, :rank], S[:rank], Vh[:rank]
    first = nn.Linear(W.shape[1], rank, bias=False)
    first.weight.data = (torch.diag(S) @ Vh)
    second = nn.Linear(rank, W.shape[0], bias=True)
    second.weight.data = U
    second.bias.data = linear.bias.data.clone()
    return nn.Sequential(first, second)
