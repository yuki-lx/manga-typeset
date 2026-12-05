#!/usr/bin/env python3
"""估算两条路线的流量：A 纯文本（本机 OCR + DeepSeek 翻译）；B 视觉（图发给多模态模型）。"""
import json

# 一页的典型统计（日漫单页：8 个气泡，平均 25 个日文字符）
PAGE = dict(bubbles=8, jp_chars=200, zh_chars=150)

JP_TOK = 1.2      # 日文字符 -> token 的保守系数
ZH_TOK = 1.0
PROMPT_TOK = 350  # 系统提示 + 术语表 + 格式要求
JSON_OVERHEAD = 120

def route_a(page=PAGE):
    up_text = page["jp_chars"] * 3          # UTF-8 日文 3 字节/字
    up_json = up_text + PAGE["bubbles"] * 60 + 200
    up_tok = int(page["jp_chars"] * JP_TOK) + PROMPT_TOK
    down_text = page["zh_chars"] * 3
    down_json = down_text + PAGE["bubbles"] * 80 + 200
    down_tok = int(page["zh_chars"] * ZH_TOK) + JSON_OVERHEAD
    return dict(up_bytes=up_json, down_bytes=down_json, up_tok=up_tok, down_tok=down_tok)

def route_b(page=PAGE, jpeg_kb=600):
    up = jpeg_kb * 1024 * 4 / 3             # base64 膨胀 33%
    up_tok = 1100 + PROMPT_TOK              # 1024px 图约 1.1k token
    down_json = page["zh_chars"] * 3 + page["bubbles"] * 80 + 200
    return dict(up_bytes=int(up), down_bytes=down_json, up_tok=up_tok, down_tok=int(page["zh_chars"] * ZH_TOK) + JSON_OVERHEAD)

a = route_a(); b = route_b()

def kb(x): return f"{x/1024:.1f} KB"
def mb(x): return f"{x/1024/1024:.2f} MB"

print("=== 每页（A：本机OCR + 纯文本翻译）===")
print(f"上行 {kb(a['up_bytes'])} / 下行 {kb(a['down_bytes'])}  |  ~{a['up_tok']} in + {a['down_tok']} out token")
print("=== 每页（B：把页图发给多模态模型）===")
print(f"上行 {kb(b['up_bytes'])} / 下行 {kb(b['down_bytes'])}  |  ~{b['up_tok']} in + {b['down_tok']} out token")

print("\n=== 按页数累计（A 路线，含 TLS/头部约 +15%）===")
for n in (3, 20, 100, 500, 1000):
    total = (a['up_bytes'] + a['down_bytes']) * n * 1.15
    print(f"{n:>4} 页: {kb(total):>10}   token 总量 ~{int((a['up_tok']+a['down_tok'])*n/1000)}k")
print("\n=== 按页数累计（B 路线）===")
for n in (3, 20, 100):
    total = (b['up_bytes'] + b['down_bytes']) * n * 1.15
    print(f"{n:>4} 页: {mb(total):>10}")

print("\n=== 校对环节（子 agent 复核）===")
print(f"每页复核再发一遍文本：+{kb(a['up_bytes']+a['down_bytes'])}/页（A 路线总计约 ×2）")
