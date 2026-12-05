# manga-typeset —— 漫画汉化流水线（检测 → 翻译 → 嵌字）

一套脚本把“生肉页图”处理成“已嵌中文的页图”，把耗 GPU 的部分
（OCR / 视觉核对）留给可选的本地 VLM，翻译交给任意 LLM，本机只做
裁切、排版、嵌字。

## 流水线

```
pages/*.png
  → crop.py      → work/crops/*.png + work/page.json（bbox、阅读顺序）
  → OCR          → page.json[].text
  → 翻译         → page.json[].translation
  → 复核         → page.json[].issues
  → typeset.py   → out/*.png
```

## 命令

```bash
python3 make_test_page.py pages                  # 造合成测试页
python3 crop.py pages --out work --debug         # 检测气泡 + 裁切 + 坐标
python3 vlm_query.py work/crops/x.png --task ocr # 调本地 VL 模型
python3 typeset.py work/page.json --out out      # 按 bbox 回填中文
python3 estimate.py                              # 估算工时
```

## 本地 VLM（可选）

```bash
export VLM_BASE=http://192.168.1.10:8080/v1
export VLM_MODEL=qwen2.5-vl-9b
```

llama.cpp：`llama-server -m model.gguf --mmproj mmproj.gguf --host 0.0.0.0 --port 8080`；
Ollama 也可以（`VLM_BASE=http://IP:11434/v1`）。脚本只发裁切小块，不发整页。

## 说明

- `crop.py` 纯 CPU，0.3–0.5 s/页；气泡检测用连通域 + 白底判定，不依赖模型
- `typeset.py` 按 bbox 自动缩放字号，中文用系统 CJK 字体，缺字回退
- 仓库不含任何漫画页面素材，只有代码
- **实际踩过的坑整理在 [NOTES.md](NOTES.md)**（坐标换算、并发换页、依赖矩阵、TLS 指纹等）
