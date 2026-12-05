#!/usr/bin/env python3
"""
把漫画页裁成「只含文字的小图」+ 保留位置信息的 JSON。

两种用途一次产出：
  crops/<page>_<id>.png   给视觉模型 / 人工看的文字块（含少量留白）
  page.json               每块的 bbox(原图坐标)、阅读顺序、行数，供回填嵌字
  masked/<page>.png       文字被抹掉的原尺寸图（嵌字底图，可选）

后端：
  --backend cv    纯 OpenCV，零模型、零下载（默认，先跑通用）
  --backend ctd   comic-text-detector ONNX（更准，需另外装 onnxruntime + 模型）

用法：
  python3 crop.py pages/ --out work/
  python3 crop.py one.png --backend ctd --pad 6 --debug
"""
import argparse, json, os, sys
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ---------- 基础工具 ----------
def imread_unicode(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    path = str(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)


def iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / ua if ua else 0.0


def merge_boxes(boxes, gap=8, axis="both"):
    """迭代合并相邻/重叠的框，直到稳定。"""
    boxes = [list(map(int, b)) for b in boxes]
    changed = True
    while changed:
        changed = False
        out = []
        while boxes:
            cur = boxes.pop()
            for i, other in enumerate(boxes):
                dx = max(cur[0], other[0]) - min(cur[2], other[2])
                dy = max(cur[1], other[1]) - min(cur[3], other[3])
                near_x = dx <= gap and axis in ("both", "x")
                near_y = dy <= gap and axis in ("both", "y")
                if (near_x and near_y) or iou(cur, other) > 0.1:
                    boxes.pop(i)
                    cur = [min(cur[0], other[0]), min(cur[1], other[1]),
                           max(cur[2], other[2]), max(cur[3], other[3])]
                    changed = True
                    break
            out.append(cur)
        boxes = out
    return boxes


# ---------- 后端 cv：文字笔画 -> 连通域 -> 合并 ----------
def text_mask_cv(gray):
    m = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY_INV, 21, 12)
    # 只保留高对比像素：纹理/淡灰线稿的局部对比度很低，会被这一步去掉
    blur = cv2.GaussianBlur(gray, (0, 0), 9)
    contrast = cv2.absdiff(gray, blur)
    strong = (contrast > 45).astype(np.uint8) * 255
    m = cv2.bitwise_and(m, strong)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return m


def drop_hollow_shapes(mask, min_box=60, fill_thresh=0.28):
    """删掉大的空心连通域（圆形边框、网格线），它们不是笔画。"""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = mask.copy()
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if bw < min_box or bh < min_box:
            continue
        fill = area / float(bw * bh)
        if fill < fill_thresh:
            out[lab == i] = 0
    return out


def detect_blocks_cv(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    mask = text_mask_cv(gray)

    # 1) 竖排：纵向连字成「列」
    col_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, max(9, h // 120)))
    cols = cv2.dilate(mask, col_k)
    cnts, _ = cv2.findContours(cols, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bh < 18 or bw < 4 or bh * bw < 60:
            continue
        if bw > w * 0.9 or bh > h * 0.9:
            continue
        lines.append([x, y, x + bw, y + bh])
    if not lines:
        return [], mask

    # 2) 相邻列合成气泡（横竖两向都允许，间距按字号比例）
    gap = max(10, int(min(h, w) * 0.012))
    blocks = merge_boxes(lines, gap=gap, axis="both")
    blocks = [b for b in blocks if (b[2] - b[0]) * (b[3] - b[1]) > 400]
    return blocks, mask


# ---------- 后端 ctd：comic-text-detector ONNX ----------
_SESS = {}


def _ctd_session(model_path, threads=4):
    if model_path not in _SESS:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _SESS[model_path] = ort.InferenceSession(
            str(model_path), so, providers=["CPUExecutionProvider"])
    return _SESS[model_path]


def detect_blocks_ctd(img, model_path, thresh=0.35, threads=4):
    h, w = img.shape[:2]
    size = 1024
    sc = size / max(h, w)
    nh, nw = int(round(h * sc)), int(round(w * sc))
    canvas = np.full((size, size, 3), 255, np.float32)
    canvas[:nh, :nw] = cv2.resize(img, (nw, nh))
    inp = canvas[:, :, ::-1] / 255.0
    inp = np.transpose(inp, (2, 0, 1))[None].astype(np.float32)

    sess = _ctd_session(model_path, threads)
    outs = sess.run(None, {sess.get_inputs()[0].name: inp})

    def sigmoid(a):
        return 1.0 / (1.0 + np.exp(-a))

    # 两个 1x2x1024x1024 输出：通道0=字，通道1=行；还有一个 0-1 的 seg
    masks = []
    for o in outs:
        if o.ndim == 4 and o.shape[2] == size and o.shape[3] == size and o.shape[1] == 2:
            prob = sigmoid(o[0])
            masks.append(prob)
    if not masks:
        raise RuntimeError("未找到检测输出")
    word = masks[0][0]
    line = masks[-1][1] if masks[-1].shape[0] > 1 else word

    word = cv2.resize(word[:nh, :nw], (w, h))
    line = cv2.resize(line[:nh, :nw], (w, h))
    mask = ((word > thresh) | (line > thresh)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

    # 行级连通域 -> 竖排按列合并 -> 气泡
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, max(9, h // 110)))
    cols = cv2.dilate(mask, k)
    cnts, _ = cv2.findContours(cols, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bh * bw < 120 or bh < 14 or bw < 3:
            continue
        if bw > w * 0.95 and bh > h * 0.95:
            continue
        lines.append([x, y, x + bw, y + bh])
    gap = max(8, int(min(h, w) * 0.018))
    blocks = merge_boxes(lines, gap=gap) if lines else []
    return blocks, mask


# ---------- 后端 bubble：先找白色气泡，再框气泡里的字 ----------
def detect_blocks_bubble(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    page_area = h * w

    white = (gray > 224).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, k, iterations=2)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, k, iterations=1)

    cnts, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bubbles = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        box_area = bw * bh
        if box_area < page_area * 0.004 or box_area > page_area * 0.35:
            continue
        if bw < 40 or bh < 40:
            continue
        if area / max(box_area, 1) < 0.55:      # 太白块太方/太散，通常是背景
            continue
        if not (0.25 < bw / bh < 4.0):
            continue
        bubbles.append((x, y, x + bw, y + bh))

    mask_all = np.zeros_like(gray)
    blocks = []
    for (x0, y0, x1, y1) in bubbles:
        sub = gray[y0:y1, x0:x1]
        m = cv2.adaptiveThreshold(sub, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, 21, 12)
        blur = cv2.GaussianBlur(sub, (0, 0), 5)
        m = cv2.bitwise_and(m, (cv2.absdiff(sub, blur) > 40).astype(np.uint8) * 255)
        ys, xs = np.where(m > 0)
        if len(xs) < 30:
            continue
        tx0, tx1 = xs.min() + x0, xs.max() + x0
        ty0, ty1 = ys.min() + y0, ys.max() + y0
        if (tx1 - tx0) < 12 or (ty1 - ty0) < 12:
            continue
        blocks.append([int(tx0), int(ty0), int(tx1), int(ty1)])
        mask_all[y0:y1, x0:x1] = cv2.bitwise_or(mask_all[y0:y1, x0:x1], m)

    blocks = merge_boxes(blocks, gap=6) if blocks else []
    return blocks, mask_all


# ---------- 阅读顺序：右 -> 左，上 -> 下 ----------
def reading_order(blocks):
    if not blocks:
        return []
    blocks = sorted(blocks, key=lambda b: -b[0])
    cols, cur = [], [blocks[0]]
    for b in blocks[1:]:
        cx_prev = (cur[-1][0] + cur[-1][2]) / 2
        cx = (b[0] + b[2]) / 2
        if abs(cx - cx_prev) < (cur[-1][2] - cur[-1][0]) * 0.6:
            cur.append(b)
        else:
            cols.append(cur)
            cur = [b]
    cols.append(cur)
    ordered = []
    for col in cols:
        ordered.extend(sorted(col, key=lambda b: b[1]))
    return ordered


# ---------- 主流程 ----------
def process_page(path, out_dir, backend="cv", pad=6, save_masked=True,
                 model_path=None, debug=False):
    img = imread_unicode(path)
    if img is None:
        raise RuntimeError(f"读不了: {path}")
    h, w = img.shape[:2]
    if backend == "ctd":
        blocks, mask = detect_blocks_ctd(img, model_path)
    elif backend == "bubble":
        blocks, mask = detect_blocks_bubble(img)
    else:
        blocks, mask = detect_blocks_cv(img)
    blocks = reading_order(blocks)

    stem = Path(path).stem
    crop_dir = Path(out_dir) / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    for old in crop_dir.glob(f"{stem}_*"):
        old.unlink()
    items = []
    for i, b in enumerate(blocks):
        x0, y0, x1, y1 = b
        cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
        cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)
        crop_path = crop_dir / f"{stem}_{i+1:03d}.png"
        imwrite_unicode(crop_path, img[cy0:cy1, cx0:cx1])
        items.append({
            "id": f"{stem}_{i+1:03d}",
            "order": i + 1,
            "bbox": [int(cx0), int(cy0), int(cx1), int(cy1)],
            "size": [int(cx1 - cx0), int(cy1 - cy0)],
            "crop": str(crop_path),
            "text": None, "translation": None, "confidence": None,
        })

    page = {
        "page": Path(path).name,
        "page_size": [w, h],
        "backend": backend,
        "n_blocks": len(items),
        "blocks": items,
    }

    if save_masked:
        bg = img.copy()
        bg[mask > 0] = (255, 255, 255)
        imwrite_unicode(Path(out_dir) / "masked" / f"{stem}.png", bg)

    if debug:
        dbg = img.copy()
        for it in items:
            x0, y0, x1, y1 = it["bbox"]
            cv2.rectangle(dbg, (x0, y0), (x1, y1), (0, 0, 255), 3)
            cv2.putText(dbg, str(it["order"]), (x0 + 4, max(20, y0 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        imwrite_unicode(Path(out_dir) / "debug" / f"{stem}_boxes.png", dbg)

    return page


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="图片或目录")
    ap.add_argument("--out", default="work")
    ap.add_argument("--backend", default="cv", choices=["cv", "ctd", "bubble"])
    ap.add_argument("--model", default="models/comic-text-detector.onnx")
    ap.add_argument("--pad", type=int, default=6)
    ap.add_argument("--no-masked", action="store_true")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    p = Path(args.input)
    files = sorted([p]) if p.is_file() else sorted(
        f for f in p.iterdir() if f.suffix.lower() in IMG_EXT)
    if not files:
        sys.exit("没有找到图片")

    pages = []
    for f in files:
        pg = process_page(f, args.out, args.backend, args.pad,
                          not args.no_masked, args.model, args.debug)
        pages.append(pg)
        print(f"{pg['page']}: {pg['n_blocks']} 块 -> crops/")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out) / "page.json", "w", encoding="utf-8") as fh:
        json.dump(pages, fh, ensure_ascii=False, indent=2)
    print(f"写出 {args.out}/page.json")


if __name__ == "__main__":
    main()
