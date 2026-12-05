#!/usr/bin/env python3
"""
嵌字：把中文译文画回原图的文字位置。

流程（对应 BallonsTranslator 那套思路，但只用 100 行）：
  1. 抹字：在 bbox 内取笔画 mask，用 inpaint 修补（不是涂白，保留网点/线条）
  2. 取色：统计原文字像素的主色，译文用它（或反色做描边）
  3. 排版：竖排转横排，按框宽断行，标点不出现在行首
  4. 自适应字号：从大到小试，直到整体高度 <= 框高 * 0.9
  5. 绘制：居中 + 可加描边，输出到 out/

用法： python3 typeset.py work/real/page.json pages/real/00005.webp out/00005.png
"""
import json, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/system/fonts/NotoSansCJK-Regular.ttc"
NO_LINE_START = "，。、！？：；）」』】》"   # 不能出现在行首


def imread(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def text_mask_region(gray):
    """区域内笔画 mask，用于抹字和取色。"""
    m = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY_INV, 21, 12)
    blur = cv2.GaussianBlur(gray, (0, 0), 5)
    m = cv2.bitwise_and(m, (cv2.absdiff(gray, blur) > 40).astype(np.uint8) * 255)
    return cv2.dilate(m, np.ones((3, 3), np.uint8))


def wrap_cjk(text, max_chars):
    lines, cur = [], ""
    for ch in text:
        if ch in NO_LINE_START and cur:
            cur += ch           # 标点跟着上一行
            continue
        if len(cur) >= max_chars:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines


def fit_text(draw, text, box_w, box_h, color, outline=None):
    """从大到小找能放下的字号。"""
    for size in range(max(12, int(box_h / 2)), 11, -1):
        font = ImageFont.truetype(FONT_PATH, size)
        cols = max(1, int(box_w / (size * 1.05)))
        lines = wrap_cjk(text, cols)
        line_h = size * 1.15
        total_h = line_h * len(lines)
        widths = [draw.textlength(l, font=font) for l in lines]
        if total_h <= box_h * 0.95 and max(widths) <= box_w * 0.98:
            return font, lines, line_h
    font = ImageFont.truetype(FONT_PATH, 12)
    return font, wrap_cjk(text, max(1, int(box_w / 12.6))), 13.8


def typeset_page(page_json, image_path, out_path, stroke=2):
    img = imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pages = json.loads(Path(page_json).read_text(encoding="utf-8"))
    page = next((p for p in pages if p["page"] == Path(image_path).name), pages[0])

    canvas = img.copy()
    cleaned = img.copy()
    for b in page["blocks"]:
        if not b.get("translation"):
            continue
        x0, y0, x1, y1 = b["bbox"]
        sub = gray[y0:y1, x0:x1]
        m = text_mask_region(sub)
        # 抹字：修补而不是涂白
        region = cleaned[y0:y1, x0:x1]
        filled = cv2.inpaint(region, m, 3, cv2.INPAINT_TELEA)
        cleaned[y0:y1, x0:x1] = filled
        # 取色：原文字像素的均值
        if (m > 0).sum() > 20:
            px = region[m > 0].reshape(-1, 3).mean(axis=0)
            color = tuple(int(c) for c in px[::-1])  # BGR -> RGB
        else:
            color = (0, 0, 0)

    pil = Image.fromarray(cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)

    for b in page["blocks"]:
        zh = b.get("translation")
        if not zh:
            continue
        x0, y0, x1, y1 = b["bbox"]
        bw, bh = x1 - x0, y1 - y0
        sub = gray[y0:y1, x0:x1]
        m = text_mask_region(sub)
        color = (0, 0, 0)
        if (m > 0).sum() > 20:
            px = img[y0:y1, x0:x1][m > 0].reshape(-1, 3).mean(axis=0)
            color = tuple(int(c) for c in px[::-1])
        font, lines, line_h = fit_text(draw, zh, bw, bh, color)
        total_h = line_h * len(lines)
        y = y0 + (bh - total_h) / 2
        for line in lines:
            w = draw.textlength(line, font=font)
            x = x0 + (bw - w) / 2
            if stroke:
                draw.text((x, y), line, font=font, fill=color,
                          stroke_width=stroke, stroke_fill=(255, 255, 255))
            else:
                draw.text((x, y), line, font=font, fill=color)
            y += line_h
        b["typeset"] = {"font_size": font.size, "lines": lines}

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    pil.save(out_path)
    return page


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit("用法: typeset.py page.json 原图 输出图")
    typeset_page(sys.argv[1], sys.argv[2], sys.argv[3])
    print(f"写出 {sys.argv[3]}")
