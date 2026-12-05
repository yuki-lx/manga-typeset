#!/usr/bin/env python3
"""
调用本地/远程多模态模型（Qwen-VL 9B 等），只发「裁好的文字小块」，不发整页。
兼容 OpenAI 接口：llama.cpp server / Ollama / vLLM / LM Studio 都能接。

用法：
  export VLM_BASE=http://127.0.0.1:8080/v1   # 或 http://电脑IP:8080/v1
  export VLM_MODEL=qwen2.5-vl-9b
  python3 vlm_query.py work/crops/test_1_001.png --task ocr
  python3 vlm_query.py work/crops/test_1_001.png --task translate --ctx '{"prev":"…"}'

任务模板存在 prompts.json，可随时改，不用改代码。
"""
import argparse, base64, json, os, sys, urllib.request
from pathlib import Path

HERE = Path(__file__).parent
DEFAULT_PROMPTS = {
    "ocr": ("这是一格漫画里的日文文字块。逐字转写成日文原文，不要翻译，不要解释。"
            "忽略振假名。只输出 JSON：{\"text\": \"…\", \"vertical\": true, \"confidence\": 0.0-1.0}"),
    "translate": ("把这句日文漫画台词翻译成简体中文，口语化、符合人物语气。"
                  "只输出 JSON：{\"zh\": \"…\", \"note\": \"不确定点或空字符串\"}\n日文：{text}"),
    "qa": ("给你一格漫画原始裁切图和它的日文原文 {text}、中文译文 {zh}。"
           "检查三点：1) 是否漏字/错字 2) 译文是否通顺且符合语境 3) 译文是否过长（原格放不下）。"
           "只输出 JSON：{\"ok\": true/false, \"issues\": [\"…\"], \"fixed_zh\": \"…\"}"),
}


def load_prompts():
    p = HERE / "prompts.json"
    if p.exists():
        return {**DEFAULT_PROMPTS, **json.loads(p.read_text(encoding="utf-8"))}
    return DEFAULT_PROMPTS


def encode_image(path):
    return base64.b64encode(Path(path).read_bytes()).decode()


def call_vlm(base, model, prompt, image_b64, timeout=300, max_tokens=512):
    body = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
        ]}],
    }
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + os.environ.get("VLM_KEY", "none")},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    txt = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    return txt, usage


def parse_json(txt):
    """模型常带 ```json 围栏或前后废话，尽量抠出 JSON。"""
    s = txt.strip()
    if "```" in s:
        s = s.split("```")[1]
        s = s.replace("json", "", 1) if s.lstrip().startswith("json") else s
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        try:
            return json.loads(s[i:j + 1])
        except Exception:
            pass
    return {"raw": txt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--task", default="ocr", choices=list(DEFAULT_PROMPTS))
    ap.add_argument("--text", default="")
    ap.add_argument("--zh", default="")
    ap.add_argument("--model", default=os.environ.get("VLM_MODEL", "qwen2.5-vl"))
    ap.add_argument("--base", default=os.environ.get("VLM_BASE", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    ctx = json.loads(os.environ.get("VLM_CTX", "{}"))
    prompt = load_prompts()[args.task].format(text=args.text or ctx.get("text", ""),
                                              zh=args.zh or ctx.get("zh", ""))
    b64 = encode_image(args.image)
    txt, usage = call_vlm(args.base, args.model, prompt, b64, max_tokens=args.max_tokens)
    out = parse_json(txt)
    print(json.dumps({"image": args.image, "task": args.task, "result": out,
                      "usage": usage}, ensure_ascii=False))


if __name__ == "__main__":
    main()
