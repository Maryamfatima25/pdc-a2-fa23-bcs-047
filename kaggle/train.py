import csv, glob, hashlib, json, random, time
from pathlib import Path
import torch, torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T

SEED, STUDENT = 41118952, "FA23-BCS-047"
EXPECTED_BATCH, EXPECTED_MD5 = "", ""   # filled in by Jenkins

def find(pattern):
    for depth in range(6):  # shallow search; never walks the 101k images
        hits = glob.glob("/kaggle/input/" + "*/" * depth + pattern)
        if hits: return Path(sorted(hits)[0])

FOOD = find("meta/classes.txt").parent.parent
CLASSES = sorted((FOOD / "meta/classes.txt").read_text().split())

def split():  # same logic as split.py
    per = {c: [] for c in CLASSES}
    for name in ("train.txt", "test.txt"):
        for l in (FOOD / "meta" / name).read_text().split():
            per[l.split("/")[0]].append(l)
    train, test = [], []
    for ci, c in enumerate(CLASSES):
        ids = sorted(per[c])
        random.Random(SEED * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * 0.7), round(len(ids) * (0.7 + 0.2))
        train += [(i, c) for i in ids[:a]]; test += [(i, c) for i in ids[a:b]]
    return train, test

NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TRAIN_TF = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0)), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), NORM])
TEST_TF = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), NORM])

class Food(Dataset):
    def __init__(self, rows, tf): self.rows, self.tf = rows, tf
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        image_id, label = self.rows[i]
        img = Image.open(FOOD / "images" / f"{image_id}.jpg").convert("RGB")
        return self.tf(img), CLASSES.index(label)

def loader(rows, tf, train):
    return DataLoader(Food(rows, tf), batch_size=128, shuffle=train, num_workers=4,
                      pin_memory=True, drop_last=train)

def fit(net, dl, epochs, lr, gpus):
    model = nn.DataParallel(net, device_ids=list(range(gpus))) if gpus > 1 else net
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(dl))
    scaler = torch.amp.GradScaler("cuda")
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    for ep in range(epochs):
        model.train(); t = time.time()
        for x, y in dl:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            opt.zero_grad()
            with torch.amp.autocast("cuda"):
                loss = lossf(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        print(f"gpus={gpus} epoch {ep+1}/{epochs} loss={loss.item():.3f} {time.time()-t:.0f}s", flush=True)

@torch.no_grad()
def evaluate(net, dl):
    net.eval(); ok = n = 0
    for x, y in dl:
        ok += (net(x.cuda()).argmax(1).cpu() == y).sum().item(); n += len(y)
    return ok / n

def build(weights):
    net = models.resnet50(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, len(CLASSES))
    return net.cuda()

if __name__ == "__main__":
    start = time.time(); torch.manual_seed(SEED); random.seed(SEED)
    gpus = torch.cuda.device_count()
    print("GPU count:", gpus, flush=True)
    assert gpus == 2, "Need GPU T4 x2"
    train, test = split()
    ckpt_path = find("model.pt")
    if ckpt_path is None:  # first run
        dl = loader(train, TRAIN_TF, True)
        bench = {}
        for g in (1, 2):  # speedup numbers, not counted in train_minutes
            net = build(models.ResNet50_Weights.IMAGENET1K_V2)
            t = time.time(); fit(net, dl, 1, 1e-4, g); bench[g] = time.time() - t
        print(f"BENCHMARK 1gpu={bench[1]:.1f}s 2gpu={bench[2]:.1f}s speedup={bench[1]/bench[2]:.2f}")
        net = build(models.ResNet50_Weights.IMAGENET1K_V2)
        t = time.time(); fit(net, dl, 15, 3e-4, gpus)
        info = {"gpus": gpus, "train_minutes": round((time.time() - t) / 60, 1)}
        batch = "none"
    else:  # retrain
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        net = build(None); net.load_state_dict(ck["state_dict"])
        info = {"gpus": ck["gpus"], "train_minutes": ck["train_minutes"]}
        f = find(EXPECTED_BATCH)
        assert f and hashlib.md5(f.read_bytes()).hexdigest() == EXPECTED_MD5, "batch missing or stale"
        with open(f, newline="", encoding="utf-8-sig") as fh:
            new = [(r["image_id"].strip(), r["label"].strip()) for r in csv.DictReader(fh)]
        test_ids = {i for i, _ in test}
        new = [r for r in new if r[0] not in test_ids]  # never train on test
        ids = {i for i, _ in new}
        old = random.sample([r for r in train if r[0] not in ids], 30000)
        fit(net, loader(new + old, TRAIN_TF, True), 5, 5e-5, gpus)
        batch = f.stem
    acc = evaluate(net, loader(test, TEST_TF, False))
    torch.save({"state_dict": net.state_dict(), "classes": CLASSES, **info}, "/kaggle/working/model.pt")
    metrics = {"accuracy": round(acc, 4), "model_version": "build-0",
               "trained_on_batch": batch, **info, "student_id": STUDENT}
    Path("/kaggle/working/metrics.json").write_text(json.dumps(metrics))
    print(metrics, f"total {(time.time()-start)/60:.1f} min")
