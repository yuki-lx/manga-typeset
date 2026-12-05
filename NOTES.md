# 踩坑记录：从零跑通一条漫画汉化流水线

下面这些都是在真机上把整本书（200 页 / 137 页）跑完才撞出来的，按“会浪费你半天”
排序。本仓库的 `crop.py` / `typeset.py` 是早期自写版本，正式生产后来换成了
[manga-image-translator](https://github.com/zyddnys/manga-image-translator)，
但坑是同一批。

## 1. 日志里的 bbox 不是原图坐标

检测器在**长边缩放到 1024** 的空间里出框。直接拿 `bbox` 去原图裁切，位置全错。
换算：`x * 原宽 / 缩放宽`。嵌字写回时也要换回去，否则字号和位置一起漂。

## 2. 并发没有收益，只会 swap

1.7 GB 内存跑两个进程，`vmstat` 显示 CPU 75% 空闲、`si` 8 MB/s —— 全在换页。
小机器上老老实实单进程；预计时间按 1.5 分钟/页算。

## 3. 切换机器时，旧机器的队列还在跑

把任务从 A 机搬到 B 机，忘了删 A 机的 queue 脚本和输入目录，结果 A 机又从头跑了一遍
（跑了 29 页才发现）。切机器 = 停服务 + 删队列 + 确认 `ps` 里没有残留。

## 4. `pgrep -f "<关键词>"` 会匹配到自己

`bash -c 'pgrep -f "manga_translator local"'` 的命令行本身就含这个字符串，
于是把自己（和调用它的会话）一起杀掉。要锚定解释器：
`pkill -f '^python3 -m manga_translator'`，或先 `pgrep -af` 看 PID 再 `kill`。

## 5. 依赖矩阵是真的会打架

`transformers 5.x` 要 `torch>=2.6`，而 `torchvision 0.20` 锁死 `torch==2.5.0`。
最终可用组合：`torch 2.6.0+cpu + torchvision 0.21.0+cpu`。
纯 CPU 环境下还要给 `transformers/utils/import_utils.py` 的 `get_device_type()`
加 `try/except`，否则抛 `Cannot access accelerator device`。

## 6. 下载源选错，时间差 25 倍

- `download.pytorch.org` 实测 50 KB/s；`mirrors.aliyun.com/pytorch-wheels/cpu/` 1.3 MB/s
- pip 装本地 wheel **必须用标准文件名**（`torch-2.6.0+cpu-cp312-...whl`），
  叫 `torch.whl` 会报 `Invalid wheel filename`
- 模型权重走镜像（HF 用 `hf-mirror.com`，GitHub release 用 `gh-proxy.com` 前缀）

## 7. 抓图会被 TLS 指纹拦

普通 `curl` 拿 403（Cloudflare 按 JA3 判）。用 `curl_cffi` +
`impersonate="chrome"` 就通。图片真实地址在页面 HTML 里，不在接口返回中。

## 8. 两阶段翻译救不了竖排小字

整页缩到 1024 后，竖排小字每字约 13 px，模型的 `corrected_text` 基本等于输入 ——
它能判断**版面顺序**，不能核对字符。错字要靠原生分辨率裁块单独过 OCR/VLM。

## 9. 全书一致性没有现成能力

框架只提供 `--context-size N`（滚动前 N 页）、`--pre-dict` 术语表、
`--save-text/--load-text`。想要“通读全书 → 生成术语表 → 统一重译 → 质检”，
得自己写胶水（约 150 行）。

## 10. 别把中间产物和成品混在一起

`result/` 每页一堆中间图（167 MB+），和成品放同一层，打包时容易把调试图也发出去。
成品单独目录，中间产物按页号分目录，交付前只打包 `out/`。

## 一条可复用的顺序

1. 先拿 3 页试跑，确认坐标换算和字体
2. 单进程跑满一本，记录每页耗时
3. 换机器前先停干净
4. 交付前用 `ffprobe`/Pillow 校验尺寸与原图一致
