#!/usr/bin/env python3
"""生成一张合成的竖排日文测试页（仅用于验证管线，不含任何真实作品内容）。"""
import sys, random
from PIL import Image, ImageDraw, ImageFont

W, H = 1240, 1750
BG = (232, 230, 226)
FONT = "/system/fonts/NotoSansCJK-Regular.ttc"

PAGES = [
    [("これはテストの台詞です", (120, 200), (300, 320)),
     ("もう一度言うね", (600, 180), (800, 300)),
     ("わかった", (860, 700), (1000, 780))],
    [("しかし、そんなはずは", (140, 900), (200, 1200)),
     ("静かにしてくれ", (520, 400), (620, 700)),
     ("……そうか", (860, 950), (980, 1150))],
    [("行くぞ", (300, 300), (380, 480)),
     ("待って！", (700, 500), (780, 700)),
     ("ここで終わりだ", (900, 1100), (1100, 1250))],
]

def draw_bubble(d, box, text, fs=44):
    x0, y0, x1, y1 = box
    d.ellipse(box, fill=(255, 255, 255), outline=(30, 30, 30), width=3)
    f = ImageFont.truetype(FONT, fs)
    # 竖排：每列一个字符，从右往左排
    col_on = 0
    for ch in text:
        cx = x1 - 30 - col_on * (fs + 6)
        cy = y0 + 24
        d.text((cx - fs // 2, cy), ch, font=f, fill=(20, 20, 20), anchor="ma")
        cy += fs + 4
        # 简单换行：超出气泡高度就开新列
        if cy + fs > y1 - 20:
            col_on += 1
            # 重画这一列需要回退，简化为按高度估算
    return

def render(idx, path):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    for i in range(6):
        x, y = random.randint(0, W), random.randint(0, H)
        d.ellipse([x, y, x + random.randint(40, 160), y + random.randint(40, 160)],
                  outline=(200, 198, 194), width=2)
    for text, (bx0, by0), (bx1, by1) in PAGES[idx]:
        box = (bx0 - 20, by0 - 20, bx1, by1)
        d.ellipse(box, fill=(255, 255, 255), outline=(25, 25, 25), width=3)
        f = ImageFont.truetype(FONT, 42)
        x = bx1 - 26
        y = by0
        for ch in text:
            if y + 46 > by1:
                x -= 48
                y = by0
            d.text((x, y), ch, font=f, fill=(18, 18, 18))
            y += 46
    img.save(path)
    return path

if __name__ == "__main__":
    random.seed(7)
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    for i in range(3):
        print(render(i, f"{out}/test_{i+1}.png"))
