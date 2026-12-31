"""Train the field recognizer on aligned cards.

    python training/train_recognizer.py --cards DIR --labels labels.csv --splits splits.csv \
        --font Vazirmatn-Regular.ttf --font Vazirmatn-Medium.ttf --out runs/rec

``--cards`` holds ``<id>.jpg`` canonical card images. Only the ``train`` split is used
for fitting and ``val`` for model selection; ``test`` is never read here.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn

from idcard_ocr.real.layout import DIGIT_FIELDS, TEXT_FIELDS
from idcard_ocr.real.recognizer import HEIGHT, WIDTH, prepare

MARGIN = 10
TO_ASCII = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
TO_PERSIAN = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
CSV_KEY = {f: f for f in TEXT_FIELDS} | {"birth_date": "date_of_birth"}


def target(field: str, value: str) -> str:
    """Visual left-to-right order; zero-width joiners are not visible and are dropped."""
    value = value.replace("\u200c", "").strip()
    return value.translate(TO_ASCII) if field in DIGIT_FIELDS else value[::-1]


def load_split(args, split: str):
    labels = {r["id"]: r for r in csv.DictReader(open(args.labels, encoding="utf-8-sig"))}
    wanted = [r["id"] for r in csv.DictReader(open(args.splits)) if r["split"] == split]
    samples = []
    for i in wanted:
        card = cv2.imread(str(Path(args.cards) / f"{i}.jpg"), cv2.IMREAD_GRAYSCALE)
        if card is None:
            continue
        padded = cv2.copyMakeBorder(card, *[MARGIN] * 4, cv2.BORDER_REPLICATE)
        for field, (x0, y0, x1, y1) in TEXT_FIELDS.items():
            crop = padded[y0 : y1 + 2 * MARGIN, x0 : x1 + 2 * MARGIN].copy()
            samples.append((crop, target(field, labels[i][CSV_KEY[field]])))
    return samples


def degrade(img: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-1.5, 1.5), rng.uniform(0.94, 1.06))
    m[0, 1] += rng.uniform(-0.06, 0.06)
    img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    img = np.clip(img.astype(np.float32) * rng.uniform(0.6, 1.3) + rng.uniform(-30, 30), 0, 255)
    if rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.4))
    if rng.random() < 0.3:
        f = rng.uniform(0.45, 0.8)
        img = cv2.resize(cv2.resize(img, None, fx=f, fy=f), (w, h))
    noise = np.random.normal(0, rng.uniform(0, 6), img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def augment(padded: np.ndarray, rng: random.Random) -> np.ndarray:
    dx, dy = rng.randint(-8, 8), rng.randint(-6, 6)
    crop = padded[MARGIN + dy : padded.shape[0] - MARGIN + dy, MARGIN + dx : padded.shape[1] - MARGIN + dx]
    return degrade(crop, rng)


def synth(fonts, letters, weights, rng: random.Random):
    """Random strings (not real names) so the model cannot rely on a name lexicon."""
    if rng.random() < 0.45:
        if rng.random() < 0.5:
            value = "".join(rng.choice("0123456789") for _ in range(10))
        else:
            value = f"{rng.randint(1300, 1450)}/{rng.randint(1, 12):02d}/{rng.randint(1, 31):02d}"
        text, label = value.translate(TO_PERSIAN), value
        direction = "ltr"
    else:
        words = [
            "".join(rng.choices(letters, weights, k=rng.randint(2, 7)))
            for _ in range(2 if rng.random() < 0.15 else 1)
        ]
        text = " ".join(words)
        label, direction = text[::-1], "rtl"
    field_width = rng.choice([380, 410])
    bg = rng.randint(120, 235)
    ramp = np.linspace(0, rng.uniform(-25, 25), field_width)
    canvas = np.clip(bg + ramp[None, :].repeat(68, 0), 0, 255).astype(np.uint8)
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    font = rng.choice(fonts)[rng.randint(27, 33)]
    box = draw.textbbox((0, 0), text, font=font, direction=direction)
    x = field_width - (box[2] - box[0]) - rng.randint(8, 45) - box[0]
    y = (68 - (box[3] - box[1])) // 2 - box[1] + rng.randint(-6, 6)
    draw.text((x, y), text, font=font, fill=rng.randint(15, 85), direction=direction)
    return degrade(np.asarray(image), rng), label


class CRNN(nn.Module):
    def __init__(self, classes: int) -> None:
        super().__init__()

        def block(i: int, o: int, pool):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False),
                nn.BatchNorm2d(o),
                nn.ReLU(),
                nn.MaxPool2d(pool),
            )

        self.cnn = nn.Sequential(
            block(1, 32, 2), block(32, 64, 2), block(64, 96, (2, 1)), block(96, 128, (2, 1))
        )
        self.rnn = nn.LSTM(256, 128, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.head = nn.Linear(256, classes)

    def forward(self, x):
        f = self.cnn(x).flatten(1, 2).transpose(1, 2)
        return self.head(self.rnn(f)[0])


class Export(nn.Module):
    def __init__(self, net: CRNN) -> None:
        super().__init__()
        self.net = net

    def forward(self, image):
        return self.net(image).softmax(-1)


def greedy(logits: torch.Tensor, charset: str) -> list[str]:
    out = []
    for row in logits.argmax(-1).tolist():
        out.append("".join(charset[k - 1] for i, k in enumerate(row) if k and (i == 0 or row[i - 1] != k)))
    return out


def export(net: CRNN, charset: str, path: Path) -> None:
    import onnx

    net.eval()
    torch.onnx.export(
        Export(net),
        (torch.zeros(1, 1, HEIGHT, WIDTH),),
        str(path),
        input_names=["image"],
        output_names=["probs"],
        dynamic_axes={"image": {0: "n"}, "probs": {0: "n"}},
        dynamo=False,
    )
    model = onnx.load(str(path))
    entry = model.metadata_props.add()
    entry.key, entry.value = "charset", json.dumps(charset)
    onnx.save(model, str(path))


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("cards", "labels", "splits", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--font", action="append", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--synthetic", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cv2.setNumThreads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train, val = load_split(args, "train"), load_split(args, "val")
    counts = Counter(c for _, t in train for c in t)
    persian = "ءآأؤئابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی"
    charset = "".join(sorted(set(persian + "0123456789/ " + "".join(counts))))
    code = {c: i + 1 for i, c in enumerate(charset)}
    letters = list(persian)
    weights = [counts.get(c, 0) + 30 for c in letters]
    fonts = [{s: ImageFont.truetype(f, s) for s in range(27, 34)} for f in args.font]
    print(f"train={len(train)} val={len(val)} classes={len(charset) + 1}", flush=True)

    net = CRNN(len(charset) + 1)
    batch_size = 64
    steps = (len(train) + args.synthetic) // batch_size
    optim = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optim, 2e-3, total_steps=steps * args.epochs, pct_start=0.1
    )
    ctc = nn.CTCLoss(zero_infinity=True)
    val_x = torch.from_numpy(
        np.stack([prepare(c[MARGIN:-MARGIN, MARGIN:-MARGIN]) for c, _ in val])
    )[:, None]
    best = -1.0
    for epoch in range(args.epochs):
        start = time.time()
        order: list = list(range(len(train))) + [-1] * args.synthetic
        rng.shuffle(order)
        net.train()
        total = 0.0
        for step in range(steps):
            xs, ys = [], []
            for j in order[step * batch_size : (step + 1) * batch_size]:
                if j < 0:
                    img, label = synth(fonts, letters, weights, rng)
                else:
                    img, label = augment(train[j][0], rng), train[j][1]
                xs.append(prepare(img))
                ys.append(label)
            logits = net(torch.from_numpy(np.stack(xs))[:, None])
            logp = logits.log_softmax(-1).transpose(0, 1)
            loss = ctc(
                logp,
                torch.tensor([code[c] for y in ys for c in y]),
                torch.full((len(ys),), logp.shape[0]),
                torch.tensor([len(y) for y in ys]),
            )
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optim.step()
            schedule.step()
            total += loss.item()
        net.eval()
        with torch.no_grad():
            preds = [p for i in range(0, len(val), 128) for p in greedy(net(val_x[i : i + 128]), charset)]
        accuracy = sum(p.strip() == t for p, (_, t) in zip(preds, val)) / len(val)
        print(
            f"epoch {epoch} loss {total / steps:.3f} val_field_acc {accuracy:.4f} {time.time() - start:.0f}s",
            flush=True,
        )
        if accuracy >= best:
            best = accuracy
            torch.save({"state": net.state_dict(), "charset": charset}, out / "best.pt")

    saved = torch.load(out / "best.pt", weights_only=True)
    net.load_state_dict(saved["state"])
    export(net, charset, out / "recognizer.onnx")
    print(f"done best_val={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
