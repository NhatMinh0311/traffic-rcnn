"""R-CNN (Girshick et al., CVPR 2014) tren SoICT-24.

Bon giai doan ROI RAC - day la dac diem (va diem yeu) cua R-CNN:
  GD1  tinh chinh CNN bang softmax tren crop proposal da warp  (fg: IoU>=0.5)
  GD2  trich dac trung fc7 cho moi proposal
  GD3  huan luyen SVM tuyen tinh RIENG tung lop (fg: chi GT box, bg: IoU<0.3)
       kem hard negative mining
  GD4  hoi quy bbox bang ridge rieng tung lop (tren proposal IoU>=0.6)
Suy dien: moi proposal la MOT luot forward CNN -> rat cham.

Chay:
  python rcnn.py --arch alexnet --stage all
"""
import argparse, json, time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import nms

import common, models

ROOT = Path(__file__).parent
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DATA = ROOT / "data"


# ---------------------------------------------------------------- crop da warp
def warp_crop(img, box, size, pad=16):
    """Warp vung trong box ve size x size, co dung 'pad' pixel ngu canh moi ben
    (muc 2.1 + phu luc A cua bai bao: warp + context padding p=16)."""
    x1, y1, x2, y2 = box
    w = max(x2 - x1, 1.0); h = max(y2 - y1, 1.0)
    inner = max(size - 2 * pad, 1)
    dx = pad * w / inner; dy = pad * h / inner
    X1 = int(np.floor(x1 - dx)); Y1 = int(np.floor(y1 - dy))
    X2 = int(np.ceil(x2 + dx));  Y2 = int(np.ceil(y2 + dy))
    H, W = img.shape[:2]
    cx1, cy1 = max(X1, 0), max(Y1, 0)
    cx2, cy2 = min(X2, W), min(Y2, H)
    if cx2 <= cx1 or cy2 <= cy1:
        return np.zeros((size, size, 3), np.uint8)
    patch = img[cy1:cy2, cx1:cx2]
    # vung tran ra ngoai anh: dem bang mean cua patch (bai bao dung mean anh)
    if (cx1, cy1, cx2, cy2) != (X1, Y1, X2, Y2):
        patch = cv2.copyMakeBorder(patch, cy1 - Y1, Y2 - cy2, cx1 - X1, X2 - cx2,
                                   cv2.BORDER_REPLICATE)
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_LINEAR)


# ------------------------------------------------------------------- gan nhan
def assign_labels(props, gtb, gtl, fg_thr=0.5, bg_thr=0.5):
    """Nhan cho proposal khi tinh chinh CNN: 1..K neu IoU>=fg_thr, 0 (nen) neu < bg_thr."""
    n = len(props)
    lab = np.zeros(n, np.int64)
    best_iou = np.zeros(n); best_gt = np.full(n, -1)
    if len(gtb):
        m = common.iou_matrix(props, gtb)
        best_gt = m.argmax(1); best_iou = m[np.arange(n), best_gt]
        fg = best_iou >= fg_thr
        lab[fg] = np.asarray(gtl)[best_gt[fg]] + 1
    return lab, best_iou, best_gt


class CropDataset(Dataset):
    """Lay mau theo anh (image-centric) de khong phai doc 128 file JPEG moi batch.

    Lech so voi bai bao: R-CNN goc lay mau proposal doc lap tren toan bo tap anh.
    O do phan giai 1280x720, doc 128 anh/batch lam GPU cho I/O ~5 lan, nen o day
    moi batch lay `imgs_per_batch` anh, moi anh `crops_per_img` crop, giu nguyen
    ti le 25% foreground nhu bai bao (32 fg / 96 bg trong batch 128).
    """

    def __init__(self, ids, anns, props, cache, size, imgs_per_batch=8,
                 crops_per_img=16, fg_frac=0.25, batches=1000, pad=16, flip=True, seed=0):
        self.ids = [i for i in ids if cache[i]["n_fg"] > 0]
        self.anns, self.props, self.cache = anns, props, cache
        self.size, self.pad, self.flip = size, pad, flip
        self.ipb, self.cpi, self.fg_frac = imgs_per_batch, crops_per_img, fg_frac
        self.batches = batches
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.batches * self.ipb

    def __getitem__(self, idx):
        rng = np.random.default_rng((idx * 9176 + self.rng.integers(1 << 30)) % (1 << 31))
        img_id = self.ids[rng.integers(len(self.ids))]
        img = cv2.cvtColor(cv2.imread(str(DATA / "images" /
                                          self.anns[img_id]["file"])), cv2.COLOR_BGR2RGB)
        c = self.cache[img_id]
        boxes = self.props[img_id].astype(np.float64)
        n_fg = max(1, int(round(self.cpi * self.fg_frac)))
        n_bg = self.cpi - n_fg
        fg_idx = c["fg"]; bg_idx = c["bg"]
        pick_fg = rng.choice(fg_idx, n_fg, replace=len(fg_idx) < n_fg)
        pick_bg = rng.choice(bg_idx, n_bg, replace=len(bg_idx) < n_bg)
        sel = np.concatenate([pick_fg, pick_bg])
        labs = c["lab"][sel]
        crops = np.empty((len(sel), self.size, self.size, 3), np.uint8)
        do_flip = self.flip and rng.random() < 0.5
        for k, j in enumerate(sel):
            p = warp_crop(img, boxes[j], self.size, self.pad)
            crops[k] = p[:, ::-1] if do_flip else p
        return torch.from_numpy(crops).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(labs)


def collate(batch):
    return torch.cat([b[0] for b in batch]), torch.cat([b[1] for b in batch])


# --------------------------------------------------------------- tien xu ly nhan
def build_cache(ids, anns, props, fg_thr, bg_hi, ignore_ioa=0.5, neg_max_ioa=1.0):
    """Gan nhan proposal. Proposal roi vao vung ignore bi loai khoi tap MAU AM.

    Khong lam vay thi voi CrowdHuman (19-23% hop la ignore) ta day cac vung dam
    dong vao tap nen, tuc day detector tu choi chinh vat can tim -- va con te hon
    the: giai doan 3 cua R-CNN se uu tien dung chung lam "hard negative" vi chung
    giong nguoi nhat. Giu nguyen proposal nao khop GT that (IoU >= fg_thr) du no
    nam trong vung ignore, cung thu tu uu tien nhu luc cham diem.

    Dung IoA (giao / dien tich proposal) chu khong IoU: vung ignore la khoi dam
    dong lon nen mot proposal nho nam tron trong do co IoU rat thap.
    """
    cache = {}
    for i in ids:
        p = props[i].astype(np.float64)
        gtb = np.asarray(anns[i]["boxes"], np.float64).reshape(-1, 4)
        lab, iou, gi = assign_labels(p, gtb, anns[i]["labels"], fg_thr)
        fg = np.nonzero(lab > 0)[0]
        is_bg = iou < bg_hi
        n_ig = 0
        # Luat "IoU < bg_hi => nen" gia dinh NGAM rang vat the khong chong len nhau.
        # Tren CrowdHuman 70.2% proposal bi gan nhan nen thuc ra bi mot GT THAT che
        # >= 50% dien tich (SoICT: 17.5%) -- vi nguoi dung sat nhau. Gan chung la nen
        # la day SVM tu choi chinh vat can tim, va hard negative mining con uu tien
        # chon dung chung vi chung duoc cho diem cao nhat.
        # neg_max_ioa < 1 loai chung khoi tap am. Mac dinh 1.0 = tat (bo xe khong doi).
        if neg_max_ioa < 1.0 and len(gtb) and is_bg.any():
            covered = common.ioa_matrix(p, gtb).max(1) >= neg_max_ioa
            is_bg = is_bg & ~covered
        ig = np.asarray(anns[i].get("ignore") or [], np.float64).reshape(-1, 4)
        if len(ig):
            in_ig = common.ioa_matrix(p, ig).max(1) >= ignore_ioa
            n_ig = int((is_bg & in_ig).sum())
            is_bg = is_bg & ~in_ig
        bg = np.nonzero(is_bg)[0]
        cache[i] = {"lab": lab, "iou": iou, "gt": gi, "fg": fg, "bg": bg,
                    "n_fg": len(fg), "n_bg": len(bg), "n_ig": n_ig}
    return cache


# ---------------------------------------------------------------------- GD1
def finetune(net, ids, anns, props, cache, args):
    ds = CropDataset(ids, anns, props, cache, net.crop,
                     imgs_per_batch=args.imgs_per_batch,
                     crops_per_img=args.batch // args.imgs_per_batch,
                     batches=args.iters_per_epoch, pad=args.pad, seed=args.seed)
    dl = DataLoader(ds, batch_size=args.imgs_per_batch, num_workers=args.workers,
                    collate_fn=collate, pin_memory=True, persistent_workers=args.workers > 0,
                    prefetch_factor=4 if args.workers else None)
    opt = torch.optim.SGD([p for p in net.parameters() if p.requires_grad],
                          lr=args.lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, [int(args.epochs * 0.7), int(args.epochs * 0.9)], 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    net.train()
    hist = []
    for ep in range(args.epochs):
        t0 = time.time(); tot = n = acc = 0
        for x, y in dl:
            # Tich luy gradient: VGG-16 khong the forward 128 crop 224^2 kem gradient
            # trong 4 GB VRAM. Chia thanh micro-batch nhung VAN cap nhat mot lan
            # moi 128 crop, nen thanh phan batch (32 fg + 96 bg) giu dung bai bao.
            y = y.to(DEV, non_blocking=True)
            mb = args.micro_batch if args.micro_batch else len(y)
            opt.zero_grad(set_to_none=True)
            for s0 in range(0, len(y), mb):
                xb = models.normalize(x[s0:s0 + mb].to(DEV, non_blocking=True), DEV)
                yb = y[s0:s0 + mb]
                with torch.autocast("cuda", torch.float16, enabled=args.amp):
                    logits = net(xb)
                    loss_b = F.cross_entropy(logits, yb)
                scaler.scale(loss_b * (len(yb) / len(y))).backward()
                tot += loss_b.item() * len(yb); n += len(yb)
                acc += (logits.argmax(1) == yb).sum().item()
            scaler.step(opt); scaler.update()
        sched.step()
        hist.append({"epoch": ep + 1, "loss": tot / n, "acc": acc / n,
                     "lr": opt.param_groups[0]["lr"], "sec": time.time() - t0})
        print(f"  GD1 epoch {ep+1}/{args.epochs}  loss {tot/n:.4f}  acc {acc/n:.4f}  "
              f"{time.time()-t0:.0f}s", flush=True)
    return hist


# ---------------------------------------------------------------------- GD2/3
@torch.no_grad()
def extract(net, img, boxes, size, pad, bs=256, amp=True):
    """Trich fc7 cho danh sach box tren MOT anh. Day la cho R-CNN cham:
    moi box -> mot luot forward rieng."""
    net.eval()
    out = torch.empty(len(boxes), 4096, dtype=torch.float16)
    for s in range(0, len(boxes), bs):
        chunk = boxes[s:s + bs]
        crops = np.empty((len(chunk), size, size, 3), np.uint8)
        for k, b in enumerate(chunk):
            crops[k] = warp_crop(img, b, size, pad)
        x = torch.from_numpy(crops).permute(0, 3, 1, 2).to(DEV)
        x = models.normalize(x, DEV)
        with torch.autocast("cuda", torch.float16, enabled=amp):
            _, _, f7 = net(x, return_feats=True)
        out[s:s + len(chunk)] = f7.half().cpu()
    return out


def train_svms(feats_pos, labs_pos, feats_neg, n_classes, C=1e-3, epochs=20,
               lr=0.05, bs_pos=256, bs_neg=1024, verbose=True):
    """SVM tuyen tinh 1-vs-rest (hinge + L2) huan luyen tren GPU.

    Tuong duong liblinear cua ban goc, nhung lay mau theo lo nen khong can nap
    toan bo dac trung duoi dang float32 vao RAM. Hai chi tiet quan trong:
      - can bang lo: moi buoc 1 phan positive : 4 phan negative (positive qua it)
      - chia dac trung cho chuan L2 trung binh de SGD on dinh (phep tien dieu kien,
        ap dung y nguyen luc suy dien nen khong doi ban chat bai toan)
    """
    d = feats_pos.shape[1]
    sample = feats_neg[torch.randperm(len(feats_neg))[:4096]].float()
    scale = float(1.0 / max(sample.norm(dim=1).mean().item(), 1e-6))
    W = torch.zeros(n_classes, d, device=DEV, requires_grad=True)
    B = torch.zeros(n_classes, device=DEV, requires_grad=True)
    opt = torch.optim.SGD([W, B], lr=lr, momentum=0.9, nesterov=True)
    n_pos, n_neg = len(feats_pos), len(feats_neg)
    steps = max(1, n_neg // bs_neg)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps)
    y_pos = labs_pos.long()
    for ep in range(epochs):
        perm_n = torch.randperm(n_neg)
        tot = 0.0
        for st in range(steps):
            ip = torch.randint(0, n_pos, (min(bs_pos, n_pos),))
            fp = feats_pos[ip].to(DEV).float() * scale
            yp = y_pos[ip].to(DEV)
            fn = feats_neg[perm_n[st * bs_neg:(st + 1) * bs_neg]].to(DEV).float() * scale
            sp = fp @ W.T + B
            sn = fn @ W.T + B
            tgt = F.one_hot(yp, n_classes).float() * 2 - 1
            l_pos = F.relu(1 - sp * tgt).mean(1).sum()      # positive cua lop u, negative cho lop khac
            l_neg = F.relu(1 + sn).mean(1).sum()
            loss = (l_pos + l_neg) / (len(fp) + len(fn)) + C * 0.5 * (W * W).sum()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        if verbose and ((ep + 1) % 5 == 0 or ep == epochs - 1):
            with torch.no_grad():
                sp = (feats_pos[:4096].to(DEV).float() * scale) @ W.T + B
                sn = (feats_neg[:4096].to(DEV).float() * scale) @ W.T + B
                yp = y_pos[:4096].to(DEV)
                acc = (sp[torch.arange(len(yp)), yp] > sn.max(1).values[:len(yp)]).float().mean()
                print(f"    SVM epoch {ep+1}/{epochs} loss {tot/steps:.4f} "
                      f"| margin pos {sp[torch.arange(len(yp)), yp].mean():+.2f} "
                      f"neg {sn.max(1).values.mean():+.2f} | pos>neg {acc:.3f}", flush=True)
    return (W.detach().cpu().numpy() * scale), B.detach().cpu().numpy()


def train_bbox_reg(feats, src_boxes, gt_boxes, labels, n_classes, lam=1000.0):
    """Ridge rieng tung lop: min ||Xw - t||^2 + lam||w||^2 (phu luc C bai bao).
    Bai bao dung pool5; o day dung fc7 (4096-d) cho nhe - co ghi trong bao cao."""
    d = feats.shape[1]
    Wr = np.zeros((n_classes, 4, d + 1), np.float32)
    for c in range(n_classes):
        m = labels == c + 1
        if m.sum() < 20:
            print(f"    bbox-reg lop {c}: chi {m.sum()} mau -> bo qua")
            continue
        X = feats[m].astype(np.float32)
        X = np.concatenate([X, np.ones((len(X), 1), np.float32)], 1)
        T = common.bbox_transform(src_boxes[m], gt_boxes[m]).astype(np.float32)
        A = X.T @ X + lam * np.eye(d + 1, dtype=np.float32)
        Wr[c] = np.linalg.solve(A, X.T @ T).T
        pred = X @ Wr[c].T
        print(f"    bbox-reg lop {c}: n={m.sum()}  R2={1 - ((pred-T)**2).sum()/max(((T-T.mean(0))**2).sum(),1e-9):.3f}")
    return Wr


# ------------------------------------------------------- thu thap dac trung GD2
def collect_features(net, ids, anns, props, cache, args):
    """Mot luot qua tap train, thu:
      - pos_svm : dac trung fc7 cua CAC GT BOX (positive cho SVM, theo bai bao)
      - neg_svm : fc7 cua proposal co IoU < 0.3 (lay mau ngau nhien de vua RAM)
      - reg_*   : fc7 + box cua proposal IoU >= 0.6 (de huan luyen hoi quy bbox)
    """
    rng = np.random.default_rng(args.seed)
    P, Pl, N, R, Rs, Rg, Rl = [], [], [], [], [], [], []
    t0 = time.time()
    for k, i in enumerate(ids, 1):
        img = cv2.cvtColor(cv2.imread(str(DATA / "images" / anns[i]["file"])),
                           cv2.COLOR_BGR2RGB)
        gtb = np.asarray(anns[i]["boxes"], np.float64).reshape(-1, 4)
        gtl = np.asarray(anns[i]["labels"], np.int64)
        c = cache[i]
        pb = props[i].astype(np.float64)

        # PHAI dung c["bg"] chu khong tinh lai tu c["iou"]: c["bg"] da tru cac
        # proposal nam trong vung ignore. Tinh lai tu iou la dua nguoi trong dam
        # dong vao tap mau am cua SVM -- tuc day SVM tu choi chinh vat can tim.
        neg_pool = c["bg"]
        n_neg = min(len(neg_pool), args.neg_per_img)
        neg_sel = rng.choice(neg_pool, n_neg, replace=False) if n_neg else np.zeros(0, int)
        reg_sel = np.nonzero(c["iou"] >= args.reg_fg_thr)[0]
        if len(reg_sel) > args.reg_per_img:
            reg_sel = rng.choice(reg_sel, args.reg_per_img, replace=False)

        boxes = np.concatenate([gtb, pb[neg_sel], pb[reg_sel]]) if len(gtb) else \
            np.concatenate([pb[neg_sel], pb[reg_sel]])
        if len(boxes) == 0:
            continue
        f = extract(net, img, boxes, net.crop, args.pad, bs=args.extract_bs, amp=args.amp)
        o = 0
        if len(gtb):
            P.append(f[o:o + len(gtb)]); Pl.append(gtl + 1); o += len(gtb)
        N.append(f[o:o + len(neg_sel)]); o += len(neg_sel)
        if len(reg_sel):
            R.append(f[o:o + len(reg_sel)])
            Rs.append(pb[reg_sel]); Rg.append(gtb[c["gt"][reg_sel]])
            Rl.append(gtl[c["gt"][reg_sel]] + 1)
        if k % 100 == 0 or k == len(ids):
            el = time.time() - t0
            print(f"  GD2 {k}/{len(ids)} anh  {el/k:.2f} s/anh  con {(len(ids)-k)*el/k/60:.1f} phut "
                  f"| pos {sum(len(x) for x in P)} neg {sum(len(x) for x in N)}", flush=True)
    cat = lambda L, f=torch.cat: f(L) if L else torch.zeros(0)
    return (cat(P), torch.from_numpy(np.concatenate(Pl)) if Pl else torch.zeros(0, dtype=torch.long),
            cat(N), cat(R),
            np.concatenate(Rs) if Rs else np.zeros((0, 4)),
            np.concatenate(Rg) if Rg else np.zeros((0, 4)),
            np.concatenate(Rl) if Rl else np.zeros(0, np.int64))


def hard_negative_mining(net, ids, anns, props, cache, W, B, args, keep_max=200_000,
                         max_per_img=0, seed=0):
    """Quet lai cac anh, cham diem TOAN BO proposal nen, giu lai nhung cai
    vi pham le (score > -1) - day la hard negative theo bai bao."""
    Wt = torch.from_numpy(W).to(DEV); Bt = torch.from_numpy(B).to(DEV)
    rng = np.random.default_rng(seed)
    hard = []
    t0 = time.time()
    for k, i in enumerate(ids, 1):
        img = cv2.cvtColor(cv2.imread(str(DATA / "images" / anns[i]["file"])),
                           cv2.COLOR_BGR2RGB)
        c = cache[i]
        neg = c["bg"]          # da tru vung ignore; xem ghi chu o GD2
        if len(neg) == 0:
            continue
        if max_per_img and len(neg) > max_per_img:
            # lay mau con de phu duoc NHIEU CANH hon voi cung khoi luong tinh toan:
            # 200 anh x 8207 proposal = 1200 anh x 1368 proposal. Tach duoc bien
            # "da dang canh nen" khoi bien "nhieu mau am hon".
            neg = rng.choice(neg, max_per_img, replace=False)
        pb = props[i].astype(np.float64)[neg]
        f = extract(net, img, pb, net.crop, args.pad, bs=args.extract_bs, amp=args.amp)
        s = (f.to(DEV).float() @ Wt.T + Bt)
        viol = (s > -1).any(1).cpu().numpy()
        if viol.any():
            hard.append(f[viol])
        tot = sum(len(x) for x in hard)
        if k % 50 == 0 or k == len(ids):
            print(f"  GD3-hard {k}/{len(ids)}  {(time.time()-t0)/k:.2f} s/anh  "
                  f"hard neg {tot}", flush=True)
        if tot >= keep_max:
            print(f"  dat tran {keep_max} hard negative, dung som")
            break
    return torch.cat(hard) if hard else torch.zeros(0, W.shape[1], dtype=torch.float16)


# ------------------------------------------------------------------ suy dien
@torch.no_grad()
def detect(net, W, B, Wr, img, props, args):
    """Suy dien R-CNN cho 1 anh: moi proposal 1 luot CNN -> SVM -> hoi quy -> NMS."""
    Wt = torch.from_numpy(W).to(DEV); Bt = torch.from_numpy(B).to(DEV)
    net.eval()
    boxes = props.astype(np.float64)
    all_s, all_f = [], []
    for s0 in range(0, len(boxes), args.extract_bs):
        chunk = boxes[s0:s0 + args.extract_bs]
        crops = np.empty((len(chunk), net.crop, net.crop, 3), np.uint8)
        for k, b in enumerate(chunk):
            crops[k] = warp_crop(img, b, net.crop, args.pad)
        x = models.normalize(torch.from_numpy(crops).permute(0, 3, 1, 2).to(DEV), DEV)
        with torch.autocast("cuda", torch.float16, enabled=args.amp):
            logits, _, f7 = net(x, return_feats=True)
        f7 = f7.float()
        if args.score_by == "softmax":
            # Cham bang dau softmax cua GD1 thay vi SVM cua GD3. Chan doan: neu
            # softmax tot hon han thi loi nam o giai doan SVM + hard negative
            # mining; neu ca hai cung sup thi loi nam o bieu dien crop da warp.
            # Cot 0 la lop nen -> bo di cho khop so cot voi SVM.
            all_s.append(logits.float().softmax(-1)[:, 1:].cpu())
        else:
            all_s.append((f7 @ Wt.T + Bt).cpu())
        if Wr is not None:
            all_f.append(f7.cpu())
    scores = torch.cat(all_s).numpy()
    feats = torch.cat(all_f).numpy() if Wr is not None else None

    out_b, out_s, out_l = [], [], []
    for c in range(scores.shape[1]):
        sc = scores[:, c]
        keep = np.nonzero(sc > args.score_thr)[0]
        if len(keep) == 0:
            continue
        if args.topk and len(keep) > args.topk:        # giu top-K theo diem truoc NMS
            keep = keep[np.argsort(-sc[keep])[:args.topk]]
        bb = boxes[keep]
        if Wr is not None and np.abs(Wr[c]).sum() > 0:
            X = np.concatenate([feats[keep], np.ones((len(keep), 1), np.float32)], 1)
            bb = common.bbox_apply(bb, X @ Wr[c].T)
            bb = common.clip_boxes(bb, args.img_w, args.img_h)
        k2 = nms(torch.from_numpy(bb).float(), torch.from_numpy(sc[keep]).float(),
                 args.nms_thr).numpy()
        out_b.append(bb[k2]); out_s.append(sc[keep][k2])
        out_l.append(np.full(len(k2), c))
    if not out_b:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    return np.concatenate(out_b), np.concatenate(out_s), np.concatenate(out_l)


def run_eval(net, W, B, Wr, split, anns, props, args, max_imgs=0):
    ids = sorted(props.keys())   # cung thu tu voi fast_rcnn de so sanh cong bang
    if max_imgs:
        ids = ids[:max_imgs]
    dets, gts, times = {}, {}, []
    for k, i in enumerate(ids, 1):
        img = cv2.cvtColor(cv2.imread(str(DATA / "images" / anns[i]["file"])),
                           cv2.COLOR_BGR2RGB)
        t0 = time.time()
        b, s, l = detect(net, W, B, Wr, img, props[i], args)
        times.append(time.time() - t0)
        dets[i] = (b, s, l)
        gts[i] = (np.asarray(anns[i]["boxes"], np.float64).reshape(-1, 4), anns[i]["labels"])
        if k % 25 == 0 or k == len(ids):
            print(f"  eval {k}/{len(ids)}  {np.mean(times):.2f} s/anh  "
                  f"con {(len(ids)-k)*np.mean(times)/60:.1f} phut", flush=True)
    mAP, aps = common.eval_detections(dets, gts, args.iou_thr,
                                      ignores=common.ignores_of(anns, gts))
    return mAP, aps, float(np.mean(times)), dets, gts


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="alexnet", choices=["alexnet", "vgg16"])
    ap.add_argument("--stage", default="all",
                    choices=["all", "finetune", "svm", "eval"])
    ap.add_argument("--train-imgs", type=int, default=0, help="0 = tat ca anh co proposal")
    ap.add_argument("--eval-imgs", type=int, default=0)
    ap.add_argument("--eval-split", default="val", choices=["val", "test"])
    # GD1
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--iters-per-epoch", type=int, default=400)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--imgs-per-batch", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=0,
                    help="0 = ca batch mot luot; vgg16 can ~32 de vua 4 GB VRAM")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fg-thr", type=float, default=0.5)
    ap.add_argument("--pad", type=int, default=16)
    # GD2/3
    ap.add_argument("--neg-per-img", type=int, default=200)
    ap.add_argument("--reg-per-img", type=int, default=64)
    ap.add_argument("--svm-bg-thr", type=float, default=0.3)
    ap.add_argument("--reg-fg-thr", type=float, default=0.6)
    ap.add_argument("--svm-C", type=float, default=1e-3)
    ap.add_argument("--svm-epochs", type=int, default=30)
    ap.add_argument("--hard-imgs", type=int, default=200, help="0 = khong hard mining")
    ap.add_argument("--ridge-lambda", type=float, default=1000.0)
    ap.add_argument("--no-bbox-reg", action="store_true")
    # suy dien
    ap.add_argument("--score-thr", type=float, default=-1e9)
    ap.add_argument("--topk", type=int, default=200, help="so detection giu lai moi lop moi anh truoc NMS")
    ap.add_argument("--nms-thr", type=float, default=0.3)
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--extract-bs", type=int, default=256)
    # khac
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--data", default="")
    ap.add_argument("--score-by", default="svm", choices=["svm", "softmax"],
                    help="cham diem luc suy dien bang SVM (GD3, mac dinh nhu bai "
                         "bao) hay bang dau softmax cua GD1. Dung de khoanh vung "
                         "loi: SVM/mining hay bieu dien crop.")
    ap.add_argument("--neg-max-ioa", type=float, default=1.0,
                    help="loai khoi tap MAU AM moi proposal bi GT that che >= nguong "
                         "nay (IoA). 1.0 = tat. Can cho du lieu dong (CrowdHuman): "
                         "70%% proposal 'nen' o do thuc ra chua nguoi that.")
    ap.add_argument("--hard-per-img", type=int, default=0,
                    help="so proposal nen toi da cham diem moi anh khi mining "
                         "(0 = tat ca). Dung cung --hard-imgs lon de phu nhieu "
                         "canh nen hon voi CUNG khoi luong tinh toan.")
    args = ap.parse_args()
    args.img_w, args.img_h = 1280, 720
    args.amp = bool(args.amp)
    global DATA
    if args.data:
        DATA = Path(args.data)
    out = Path(args.out) if args.out else ROOT / "runs" / f"rcnn_{args.arch}"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    anns, _ = common.load_data(DATA)
    def load_props(split):
        with np.load(DATA / f"proposals_{split}.npz") as z:
            return {k: z[k] for k in z.files}
    props_tr = load_props("train")
    ids_tr = sorted(props_tr.keys())
    if args.train_imgs:
        ids_tr = ids_tr[:args.train_imgs]
    print(f"[{args.arch}] train {len(ids_tr)} anh, "
          f"{np.mean([len(props_tr[i]) for i in ids_tr]):.0f} proposal/anh")

    print("gan nhan proposal...", flush=True)
    cache = build_cache(ids_tr, anns, props_tr, args.fg_thr, args.svm_bg_thr,
                        neg_max_ioa=args.neg_max_ioa)
    n_fg = sum(c["n_fg"] for c in cache.values())
    n_ig = sum(c["n_ig"] for c in cache.values())
    print(f"  {n_fg} proposal foreground (IoU>={args.fg_thr}), "
          f"{sum(c['n_bg'] for c in cache.values())} background (IoU<{args.svm_bg_thr})"
          + (f", {n_ig} bi loai vi nam trong vung ignore" if n_ig else ""))

    net = models.RCNNNet(args.arch, common.NC, pretrained=True).to(DEV)
    ck = out / "finetuned.pt"
    res = {}
    if (out / "results.json").exists():
        res = json.loads((out / "results.json").read_text())
    res.setdefault("config", {k: (v if isinstance(v, (int, float, str, bool, list)) else str(v))
                              for k, v in vars(args).items()})

    # ---- GD1
    if args.stage in ("all", "finetune") or not ck.exists():
        print("=== GD1: tinh chinh CNN bang softmax ===", flush=True)
        t0 = time.time()
        res["finetune_hist"] = finetune(net, ids_tr, anns, props_tr, cache, args)
        res["finetune_sec"] = time.time() - t0
        torch.save({"arch": args.arch, "sd": net.state_dict()}, ck)
    else:
        net.load_state_dict(torch.load(ck, map_location=DEV)["sd"])
        print(f"nap CNN da tinh chinh tu {ck}")

    # ---- GD2 + GD3 + GD4
    sv = out / "svm.npz"
    if args.stage in ("all", "svm") or not sv.exists():
        print("=== GD2: trich dac trung fc7 ===", flush=True)
        t0 = time.time()
        Pf, Pl, Nf, Rf, Rs, Rg, Rl = collect_features(net, ids_tr, anns, props_tr, cache, args)
        res["extract_sec"] = time.time() - t0
        print(f"  pos {tuple(Pf.shape)}  neg {tuple(Nf.shape)}  reg {tuple(Rf.shape)}")

        print("=== GD3: SVM tuyen tinh rieng tung lop ===", flush=True)
        t0 = time.time()
        W, B = train_svms(Pf, Pl - 1, Nf, common.NC, C=args.svm_C, epochs=args.svm_epochs)
        if args.hard_imgs:
            print(f"  hard negative mining tren {args.hard_imgs} anh...", flush=True)
            Hn = hard_negative_mining(net, ids_tr[:args.hard_imgs], anns, props_tr,
                                      cache, W, B, args,
                                      max_per_img=args.hard_per_img, seed=args.seed)
            print(f"  thu duoc {len(Hn)} hard negative -> huan luyen lai SVM")
            if len(Hn):
                Nf = torch.cat([Nf, Hn])
                W, B = train_svms(Pf, Pl - 1, Nf, common.NC, C=args.svm_C,
                                  epochs=args.svm_epochs)
        res["svm_sec"] = time.time() - t0
        res["n_pos"], res["n_neg"] = int(len(Pf)), int(len(Nf))

        Wr = None
        if not args.no_bbox_reg and len(Rf):
            print("=== GD4: hoi quy bbox (ridge) ===", flush=True)
            Wr = train_bbox_reg(Rf.float().numpy(), Rs, Rg, Rl, common.NC, args.ridge_lambda)
        np.savez_compressed(sv, W=W, B=B, **({"Wr": Wr} if Wr is not None else {}))
        del Pf, Nf, Rf
    with np.load(sv) as z:
        W, B = z["W"], z["B"]
        Wr = z["Wr"] if "Wr" in z.files else None
    print(f"SVM: W{W.shape}  bbox-reg: {'co' if Wr is not None else 'khong'}")

    # ---- danh gia
    print(f"=== Danh gia tren {args.eval_split} ===", flush=True)
    props_ev = load_props(args.eval_split)
    mAP, aps, sec, dets, gts = run_eval(net, W, B, Wr, args.eval_split, anns, props_ev,
                                        args, args.eval_imgs)
    print(f"\nmAP@{args.iou_thr} = {mAP:.4f}   ({sec:.2f} s/anh)")
    for c, a in zip(common.CLASSES, aps):
        print(f"  AP {c:10s} {a:.4f}")
    res[f"eval_{args.eval_split}"] = {
        "mAP": mAP, "AP": {c: a for c, a in zip(common.CLASSES, aps)},
        "sec_per_img": sec, "n_imgs": len(dets),
        "mean_props": float(np.mean([len(props_ev[i]) for i in dets])),
        "score_thr": args.score_thr, "nms_thr": args.nms_thr, "iou_thr": args.iou_thr}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / f"dets_{args.eval_split}.npz",
                        **{f"{k}|{n}": v[n] for k, v in dets.items() for n in range(3)})
    print(f"luu vao {out}")


if __name__ == "__main__":
    main()
