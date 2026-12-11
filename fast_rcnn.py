"""Fast R-CNN (Girshick, ICCV 2015) tren SoICT-24, dung CHUNG proposal voi R-CNN.

Ba thay doi so voi R-CNN:
  1. 1 luot conv cho ca anh + RoI pooling  (thay vi 1 luot CNN moi proposal)
  2. Huan luyen MOT LAN bang mat mat da nhiem vu L = L_cls + lambda*L_loc
     (thay vi 4 giai doan roi rac: softmax -> SVM -> ridge)
  3. Lay mau theo anh (N=2 anh x R=64 RoI) nen cac RoI cung anh dung chung
     feature map -> backward re hon ~64 lan

Chay:  python fast_rcnn.py --arch vgg16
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
BBOX_STD = np.array([0.1, 0.1, 0.2, 0.2], np.float32)   # chuan hoa muc tieu hoi quy


def scale_of(h, w, short, max_size):
    s = short / min(h, w)
    if round(s * max(h, w)) > max_size:
        s = max_size / max(h, w)
    return s


class FastRCNNDataset(Dataset):
    """Moi item = 1 anh + R RoI da lay mau (25% foreground nhu bai bao)."""

    def __init__(self, ids, anns, props, short=600, max_size=1000, rois_per_img=64,
                 fg_frac=0.25, fg_thr=0.5, bg_lo=0.1, bg_hi=0.5, flip=True, seed=0,
                 ignore_ioa=0.5):
        self.ids = ids
        self.anns, self.props = anns, props
        self.short, self.max_size = short, max_size
        self.R, self.fg_frac = rois_per_img, fg_frac
        self.fg_thr, self.bg_lo, self.bg_hi = fg_thr, bg_lo, bg_hi
        self.flip = flip
        self.seed = seed
        self.meta = {}
        for i in ids:
            p = props[i].astype(np.float64)
            gtb = np.asarray(anns[i]["boxes"], np.float64).reshape(-1, 4)
            gtl = np.asarray(anns[i]["labels"], np.int64)
            # GT box cung duoc dua vao tap RoI huan luyen (bai bao lam vay)
            p = np.concatenate([p, gtb]) if len(gtb) else p
            m = common.iou_matrix(p, gtb) if len(gtb) else np.zeros((len(p), 0))
            if m.size:
                gi = m.argmax(1); iou = m[np.arange(len(p)), gi]
            else:
                gi = np.zeros(len(p), int); iou = np.zeros(len(p))
            lab = np.where(iou >= fg_thr, gtl[gi] + 1 if len(gtl) else 0, 0)
            # RoI roi vao vung ignore khong duoc lam mau am: no co the la vat that
            # trong dam dong, day vao nen la day mo hinh tu choi vat can tim.
            # IoA (giao / dien tich RoI) chu khong IoU -- vung ignore rat lon.
            ig = np.asarray(anns[i].get("ignore") or [], np.float64).reshape(-1, 4)
            ok_bg = np.ones(len(p), bool)
            if len(ig):
                ok_bg = common.ioa_matrix(p, ig).max(1) < ignore_ioa
            self.meta[i] = dict(p=p, gtb=gtb, gi=gi, iou=iou, lab=lab, ok_bg=ok_bg,
                                fg=np.nonzero(iou >= fg_thr)[0],
                                bg=np.nonzero((iou < bg_hi) & (iou >= bg_lo) & ok_bg)[0])
        self.ids = [i for i in ids if len(self.meta[i]["fg"]) > 0]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        rng = np.random.default_rng((self.seed * 1000003 + k * 7919) % (1 << 31))
        i = self.ids[k]
        md = self.meta[i]
        img = cv2.cvtColor(cv2.imread(str(DATA / "images" / self.anns[i]["file"])),
                           cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        s = scale_of(H, W, self.short, self.max_size)
        img = cv2.resize(img, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_LINEAR)

        n_fg = min(len(md["fg"]), int(round(self.R * self.fg_frac)))
        n_bg = self.R - n_fg
        fg = rng.choice(md["fg"], n_fg, replace=False) if n_fg else np.zeros(0, int)
        # tap du phong cung phai tranh vung ignore, neu khong thi dung anh nao
        # khong co RoI trong khoang [bg_lo, bg_hi) la tat ca cong suc tren bang vo
        bg_pool = (md["bg"] if len(md["bg"])
                   else np.nonzero((md["iou"] < self.bg_hi) & md["ok_bg"])[0])
        bg = rng.choice(bg_pool, n_bg, replace=len(bg_pool) < n_bg) if len(bg_pool) else np.zeros(0, int)
        sel = np.concatenate([fg, bg]).astype(int)

        rois = md["p"][sel] * s
        labs = md["lab"][sel]
        tgt = np.zeros((len(sel), 4), np.float32)
        if n_fg:
            tgt[:n_fg] = common.bbox_transform(md["p"][fg] * s,
                                               md["gtb"][md["gi"][fg]] * s) / BBOX_STD
        if self.flip and rng.random() < 0.5:
            img = img[:, ::-1].copy()
            w_img = img.shape[1]
            x1 = w_img - 1 - rois[:, 2]; x2 = w_img - 1 - rois[:, 0]
            rois[:, 0], rois[:, 2] = x1, x2
            tgt[:, 0] *= -1                      # dx doi dau khi lat ngang
        return (torch.from_numpy(img).permute(2, 0, 1).contiguous(),
                torch.from_numpy(rois).float(), torch.from_numpy(labs).long(),
                torch.from_numpy(tgt))


def collate(batch):
    """Ghep nhieu anh kich co khac nhau bang padding, RoI mang theo batch index."""
    hs = [b[0].shape[1] for b in batch]; ws = [b[0].shape[2] for b in batch]
    H, W = max(hs), max(ws)
    imgs = torch.zeros(len(batch), 3, H, W, dtype=torch.uint8)
    rois, labs, tgts = [], [], []
    for n, (im, r, l, t) in enumerate(batch):
        imgs[n, :, :im.shape[1], :im.shape[2]] = im
        rois.append(torch.cat([torch.full((len(r), 1), float(n)), r], 1))
        labs.append(l); tgts.append(t)
    return imgs, torch.cat(rois), torch.cat(labs), torch.cat(tgts)


def multitask_loss(cls_score, bbox_pred, labels, targets, lam=1.0, n_classes=None):
    if n_classes is None:
        n_classes = common.NC
    """L = L_cls(p,u) + lambda*[u>=1]*L_loc(t^u, v)   (cong thuc (1) bai bao)."""
    l_cls = F.cross_entropy(cls_score, labels)
    fg = labels > 0
    if fg.sum() == 0:
        return l_cls, l_cls.detach(), torch.zeros((), device=cls_score.device)
    bp = bbox_pred.view(-1, n_classes + 1, 4)
    sel = bp[fg, labels[fg]]                        # chi lay hoi quy cua dung lop u
    l_loc = models.smooth_l1(sel, targets[fg]).sum() / max(len(labels), 1)
    return l_cls + lam * l_loc, l_cls.detach(), l_loc.detach()


def train(net, ds, args, out, start_it=0, opt_sd=None):
    dl = DataLoader(ds, batch_size=args.imgs_per_batch, shuffle=True,
                    num_workers=args.workers, collate_fn=collate, pin_memory=True,
                    drop_last=True, persistent_workers=args.workers > 0)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    if opt_sd is not None:
        opt.load_state_dict(opt_sd)
        print(f"  tiep tuc tu iter {start_it}")
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    net.train()
    it = start_it; t0 = time.time(); hist = []
    run = {"loss": 0.0, "cls": 0.0, "loc": 0.0, "acc": 0.0, "n": 0}
    while it < args.iters:
        for imgs, rois, labs, tgts in dl:
            if it >= args.iters:
                break
            lr = args.lr * (0.1 if it >= args.lr_step else 1.0)
            for g in opt.param_groups:
                g["lr"] = lr
            imgs = models.normalize(imgs.to(DEV, non_blocking=True), DEV)
            rois = rois.to(DEV); labs = labs.to(DEV); tgts = tgts.to(DEV)
            with torch.autocast("cuda", torch.float16, enabled=args.amp):
                cs, bp = net(imgs, rois)
                loss, lc, ll = multitask_loss(cs.float(), bp.float(), labs, tgts,
                                              args.lam, common.NC)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt); scaler.update()
            run["loss"] += loss.item(); run["cls"] += lc.item(); run["loc"] += ll.item()
            run["acc"] += (cs.argmax(1) == labs).float().mean().item(); run["n"] += 1
            it += 1
            if it % args.log_every == 0:
                n = run["n"]
                el = time.time() - t0
                done = it - start_it
                print(f"  iter {it}/{args.iters}  loss {run['loss']/n:.4f} "
                      f"(cls {run['cls']/n:.4f} loc {run['loc']/n:.4f})  acc {run['acc']/n:.4f}  "
                      f"lr {lr:.1e}  {el/done*1000:.0f} ms/iter  con {(args.iters-it)*el/done/60:.0f} phut",
                      flush=True)
                hist.append({"iter": it, "loss": run["loss"]/n, "cls": run["cls"]/n,
                             "loc": run["loc"]/n, "acc": run["acc"]/n, "lr": lr})
                run = {k: 0.0 for k in run}; run["n"] = 0
            if it % args.save_every == 0:
                tmp = out / "model.pt.tmp"
                torch.save({"arch": net.arch, "sd": net.state_dict(),
                            "it": it, "opt": opt.state_dict()}, tmp)
                tmp.replace(out / "model.pt")      # ghi nguyen tu: reboot giua luc luu khong hong file
    torch.save({"arch": net.arch, "sd": net.state_dict(), "it": it,
                "opt": opt.state_dict()}, out / "model.pt")
    return hist, time.time() - t0


@torch.no_grad()
def detect(net, img, props, args):
    """1 luot conv cho ca anh, roi RoI pooling tat ca proposal theo lo nho."""
    net.eval()
    H, W = img.shape[:2]
    s = scale_of(H, W, args.short, args.max_size)
    im = cv2.resize(img, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_LINEAR)
    x = models.normalize(torch.from_numpy(im).permute(2, 0, 1)[None].to(DEV), DEV)
    boxes = props.astype(np.float64)
    rois = torch.from_numpy(np.concatenate(
        [np.zeros((len(boxes), 1)), boxes * s], 1)).float().to(DEV)
    with torch.autocast("cuda", torch.float16, enabled=args.amp):
        fmap = net.backbone(x)
        cs, bp = net.head(fmap, rois, chunk=args.roi_chunk)
    prob = F.softmax(cs.float(), 1).cpu().numpy()
    deltas = bp.float().view(-1, common.NC + 1, 4).cpu().numpy() * BBOX_STD

    out_b, out_s, out_l = [], [], []
    for c in range(common.NC):
        sc = prob[:, c + 1]
        keep = np.nonzero(sc > args.score_thr)[0]
        if len(keep) == 0:
            continue
        if args.topk and len(keep) > args.topk:
            keep = keep[np.argsort(-sc[keep])[:args.topk]]
        bb = boxes[keep]
        if not args.no_bbox_reg:
            bb = common.bbox_apply(bb, deltas[keep, c + 1])
        bb = common.clip_boxes(bb, W, H)
        k2 = nms(torch.from_numpy(bb).float(), torch.from_numpy(sc[keep]).float(),
                 args.nms_thr).numpy()
        out_b.append(bb[k2]); out_s.append(sc[keep][k2]); out_l.append(np.full(len(k2), c))
    if not out_b:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    return np.concatenate(out_b), np.concatenate(out_s), np.concatenate(out_l)


def run_eval(net, split, anns, props, args, max_imgs=0):
    ids = sorted(props.keys())
    if max_imgs:
        ids = ids[:max_imgs]
    dets, gts, times = {}, {}, []
    for k, i in enumerate(ids, 1):
        img = cv2.cvtColor(cv2.imread(str(DATA / "images" / anns[i]["file"])),
                           cv2.COLOR_BGR2RGB)
        torch.cuda.synchronize(); t0 = time.time()
        b, s, l = detect(net, img, props[i], args)
        torch.cuda.synchronize(); times.append(time.time() - t0)
        dets[i] = (b, s, l)
        gts[i] = (np.asarray(anns[i]["boxes"], np.float64).reshape(-1, 4), anns[i]["labels"])
        if k % 50 == 0 or k == len(ids):
            print(f"  eval {k}/{len(ids)}  {np.mean(times)*1000:.0f} ms/anh", flush=True)
    mAP, aps = common.eval_detections(dets, gts, args.iou_thr,
                                      ignores=common.ignores_of(anns, gts))
    return mAP, aps, float(np.mean(times)), dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="vgg16", choices=["alexnet", "vgg16"])
    ap.add_argument("--iters", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-step", type=int, default=9000)
    ap.add_argument("--imgs-per-batch", type=int, default=2)
    ap.add_argument("--rois-per-img", type=int, default=64)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--short", type=int, default=600)
    ap.add_argument("--max-size", type=int, default=1000)
    ap.add_argument("--train-imgs", type=int, default=0)
    ap.add_argument("--eval-imgs", type=int, default=0)
    ap.add_argument("--eval-split", default="val", choices=["val", "test"])
    ap.add_argument("--score-thr", type=float, default=0.001)
    ap.add_argument("--topk", type=int, default=200)
    ap.add_argument("--nms-thr", type=float, default=0.3)
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--roi-chunk", type=int, default=2048)
    ap.add_argument("--svd-rank", type=int, default=0, help=">0: nen fc6/fc7 bang SVD cat ngan")
    ap.add_argument("--no-bbox-reg", action="store_true")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--stage", default="all", choices=["all", "train", "eval"])
    ap.add_argument("--resume", action="store_true",
                    help="nap model.pt va chay tiep tu iter da luu")
    ap.add_argument("--out", default="")
    ap.add_argument("--data", default="")
    args = ap.parse_args()
    args.amp = bool(args.amp)
    global DATA
    if args.data:
        DATA = Path(args.data)
    out = Path(args.out) if args.out else ROOT / "runs" / f"fastrcnn_{args.arch}"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    anns, _ = common.load_data(DATA)
    def load_props(split):
        with np.load(DATA / f"proposals_{split}.npz") as z:
            return {k: z[k] for k in z.files}

    net = models.FastRCNN(args.arch, common.NC, pretrained=True).to(DEV)
    ck = out / "model.pt"
    res = json.loads((out / "results.json").read_text()) if (out / "results.json").exists() else {}
    res.setdefault("config", {k: v for k, v in vars(args).items()
                              if isinstance(v, (int, float, str, bool, list))})

    start_it, opt_sd = 0, None
    if args.resume and ck.exists():
        sd = torch.load(ck, map_location=DEV)
        net.load_state_dict(sd["sd"]); start_it = sd.get("it", 0); opt_sd = sd.get("opt")
        print(f"nap {ck}: da chay {start_it}/{args.iters} iter")
        if start_it >= args.iters:
            args.stage = "eval"
    if args.stage in ("all", "train") or not ck.exists():
        props_tr = load_props("train")
        ids = sorted(props_tr.keys())
        if args.train_imgs:
            ids = ids[:args.train_imgs]
        print(f"[fast-rcnn {args.arch}] dung nhan cho {len(ids)} anh train...", flush=True)
        ds = FastRCNNDataset(ids, anns, props_tr, args.short, args.max_size,
                             args.rois_per_img, seed=args.seed)
        print(f"  {len(ds)} anh co foreground; "
              f"{np.mean([len(ds.meta[i]['fg']) for i in ds.ids]):.0f} RoI fg/anh")
        print(f"=== Huan luyen 1 giai doan, mat mat da nhiem vu ({args.iters} iter) ===",
              flush=True)
        hist, sec = train(net, ds, args, out, start_it, opt_sd)
        res["train_hist"] = res.get("train_hist", []) + hist
        res["train_sec"] = (res.get("train_sec") or 0) + sec
        del ds, props_tr
    else:
        net.load_state_dict(torch.load(ck, map_location=DEV)["sd"])
        print(f"nap model tu {ck}")

    if args.svd_rank:
        print(f"nen fc6/fc7 bang SVD cat ngan (rank={args.svd_rank})")
        net.fc6 = models.truncated_svd(net.fc6, args.svd_rank).to(DEV)
        net.fc7 = models.truncated_svd(net.fc7, args.svd_rank).to(DEV)

    print(f"=== Danh gia tren {args.eval_split} ===", flush=True)
    props_ev = load_props(args.eval_split)
    mAP, aps, sec, dets = run_eval(net, args.eval_split, anns, props_ev, args, args.eval_imgs)
    print(f"\nmAP@{args.iou_thr} = {mAP:.4f}   ({sec*1000:.0f} ms/anh)")
    for c, a in zip(common.CLASSES, aps):
        print(f"  AP {c:10s} {a:.4f}")
    key = f"eval_{args.eval_split}" + (f"_svd{args.svd_rank}" if args.svd_rank else "")
    res[key] = {"mAP": mAP, "AP": dict(zip(common.CLASSES, aps)), "sec_per_img": sec,
                "n_imgs": len(dets),
                "mean_props": float(np.mean([len(props_ev[i]) for i in dets])),
                "score_thr": args.score_thr, "nms_thr": args.nms_thr}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / f"dets_{args.eval_split}.npz",
                        **{f"{k}|{n}": v[n] for k, v in dets.items() for n in range(3)})
    print(f"luu vao {out}")


if __name__ == "__main__":
    main()
