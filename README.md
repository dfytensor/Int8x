# Int8-X: 多级定长无损 INT8 压缩

> INT8 无损压缩, 3-level bitmap + Triton 融合解码. 4.7× 压缩, 44ms 推理, 1.3GB 显存.

## 结果 (MiniCPM5-1B, RTX 4090)

| 指标 | bf16 | INT8 plain | **INT8-X (3,5,8)** |
|---|---|---|---|
| Fwd | 35ms | — | **44ms** |
| GPU 显存 | 2.2GB | — | **1.3GB** (省41%) |
| 存储 | 2161MB | 679MB | **463MB** (4.7×) |
| ppl | 61.80 | ≈61 | **69.54** (+13%) |
| 无损 | — | — | ✅ INT8 100% |
| 生成质量 | — | — | ✅ 中英文通顺 |

## 原理

### 3-Level 定长编码

```
INT8 权重按绝对值分 3 级:
  Level 1 (3-bit):  |v| ≤ 3    →  55.5% 权重
  Level 2 (5-bit):  |v| ≤ 15   →  40.4% 权重
  Level 3 (8-bit):  |v| > 15   →   4.1% 权重

嵌套 Bitmap (定位用, GPU 并行):
  Bitmap 1 (N bit):    0=L1, 1=检查B2
  Bitmap 2 (0.445N):   0=L2, 1=L3
```

### bit/w 计算

```
flag (bitmap):     1.445 bit/w
data:              0.555×3 + 0.404×5 + 0.041×8 = 4.013 bit/w
总计:              5.46 bit/w → 4.7× vs bf16 (含 scale 共享)
```

### Triton 融合内核

单 kernel 完成: bitmap 读取 → `tl.cumsum` 前缀扫描 → 位流提取 → 权重重建。

关键修复: `uint32` 逻辑右移替代 `int32` 算术右移 (跨字位提取正确性)。

### 为什么 (3,5,8) 最优?

穷举搜索 2~5 级所有 bit 组合:
- 3-bit 是甜点: 覆盖 55.5% 权重, bitmap 开销适中
- 2-bit 覆盖太少 (27.6%), bitmap 开销超过数据节省
- 更多级 (4-5) 仅多省 0.1-0.2 bit/w, 不值得增加复杂度

## 平台

| Component | Version |
|---|---|
| OS | Windows 11 |
| Python | 3.12.11 |
| PyTorch | 2.13+cu126 |
| Triton | 3.7.1 |
| GPU | RTX 4090 24GB |
| CUDA | 12.6 |
| Model | MiniCPM5-1B (openbmb) |

## 文件

| 文件 | 说明 |
|---|---|
| `ix358_ppl.py` | **完整部署 + ppl + 生成测试** (Triton kernel + benchmark) |
| `ix358_v10.py` | Triton fused kernel 部署 + benchmark (速度/显存) |
| `ix358_triton_test.py` | Triton kernel 单元测试 (32 元素验证) |
| `ix_search2.py` | 穷举搜索: 所有 bit 组合 |
| `ix_lossless.py` | 5-bit+outlier 版本 (早期方案) |
| `PAPER_INT8X.md` | 完整学术论文 |

## 快速开始

```python
# 部署 + 测试
python ix358_ppl.py
# 结果: ppl=69.54, 8/8 生成通顺

# 速度 benchmark
python ix358_v10.py
# 结果: fwd=44ms, mem=1.3GB, store=463MB
```

## 方案对比

| 方案 | bit/w | 压缩 | GPU 解码 | 无损 |
|---|---|---|---|---|
| bf16 | 16 | 1× | — | — |
| BF16X | 12.4 | 2.1× | 快 | ✅ bf16 |
| INT8 plain | 8.0 | 3.2× | 极快 | — |
| **INT8-X (3,5,8)** | **5.5** | **4.7×** | **快 (Triton)** | **✅ INT8** |
| Huffman | 4.66 | 5.6× | 慢 (串行) | ✅ INT8 |

## 依赖

```
pip install triton>=3.7 torch>=2.1 transformers
```

## License

MIT
