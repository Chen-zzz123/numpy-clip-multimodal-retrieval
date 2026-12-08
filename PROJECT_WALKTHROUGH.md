# NumPy CLIP 完全解读

> 从「这个作业在干什么」到「第 137 行为什么要写 `.T`」。
> 对照文件：`image_encoder.py`、`text_encoder.py`、`clip.py`、`preprocess_*.py`、`test.py`

---

## 0. 一句话

用纯 NumPy 重写一个**已经训练好**的 CLIP 的前向传播：把图片和句子分别压成 512 维单位向量，让语义相近的图文在向量空间里靠得近，再用点积做检索。

注意两个关键词：

- **已经训练好** —— 你不训练，不反向传播，不调参。权重是给定的，你只负责「把数字算对」。
- **纯 NumPy** —— 不许 `import torch`。每个矩阵乘法、每次 softmax、每个归一化都要自己写出来。

所以这个作业的本质不是「实现 CLIP」，而是**「把 CLIP 的每一层翻译成一行一行的数组运算」**。45 个空位，就是 45 次这样的翻译。

---

## 1. 为什么会有这个作业

CLIP 是 OpenAI 2021 年的工作，结构极简：两个编码器，一个目标函数。

| 部分 | 干什么 | 本项目里的规模 |
| --- | --- | --- |
| 图像塔 | 224×224 的图 → 512 维向量 | ViT-B/32，768 宽，12 层，12 头，约 87M 参数 |
| 文本塔 | 一句话 → 512 维向量 | Transformer，512 宽，12 层，8 头，约 63M 参数 |
| 目标 | 让正确的图文对相似度高于错误配对 | 对称交叉熵，温度由 `logit_scale` 学习 |
| 合计 | | **151,277,313** 个参数 |

课程给的是一个在 **N24News 新闻图文数据集**上微调过的 ViT-B/32 checkpoint，被无损转成 `openclip.npz`（305 个张量，float32，原名原形状）。

平常用它只要两行：

```python
model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained=...)
image_features = model.encode_image(preprocess(img))
```

这两行背后是 45 个你从没看过的步骤。作业把它们全部拆开、挖空、让你填回去。

**这么做的收益**：你会知道 `embedding` 不是一个魔法黑箱，而是一次 `weights[tokens]` 的花式索引；`attention` 不是玄学，而是三个矩阵乘加一个 softmax。

---

## 2. 验收标准：`test.py --check` 到底在验什么

`test.py` 的 `run()` 做四件事，顺序不能乱：

```python
# 1. token 必须逐字节一致
np.testing.assert_array_equal(preprocess_text(texts), reference['tokens'])

# 2. 两塔输出必须贴近教师 FP32 参考
np.testing.assert_allclose(images, reference['image_embeddings'], rtol=5e-4, atol=5e-5)
np.testing.assert_allclose(texts,  reference['text_embeddings'],  rtol=5e-4, atol=5e-5)

# 3. 损失必须有限且非负
loss = contrastive_loss(images, texts)
assert math.isfinite(loss) and loss >= 0

# 4. 十个案例 top-1 必须命中
assert gallery[rank(scores)[0]]['article_id'] == case['expected_article_id']
```

这四条各有各的用途，**不要混为一谈**：

| 检查 | 能证明什么 | 不能证明什么 |
| --- | --- | --- |
| token 一致 | 文本预处理没写错（这是最容易被忽略、也最容易全盘错的一环） | 模型对不对 |
| embedding 对齐 | 两个塔的**每一个矩阵乘法**都对 | 检索效果好不好 |
| loss 有限非负 | 数值稳定（没有 nan / inf / 除零） | loss 小就等于模型强 |
| 10/10 命中 | 端到端流程通 | 数据集准确率 |

第 4 条尤其要说清楚：这 10 条是课程包**精选的成功案例**，候选库只有 10 张图。它是一致性测试，不是性能测试。报告里也这么写的。

**为什么用 `rtol=5e-4, atol=5e-5` 而不是完全相等？**
因为浮点加法的顺序会影响最后几位。你的 `np.sum` 和教师的实现只要归约顺序不同，第 7 位小数就会不同。5e-4 的相对容差足够宽，又能挡住真正的错误（真正的错误是 1e-2 量级甚至完全无关）。

实测误差：图像 `4.13e-07`，文本 `2.76e-07`。比容差小三个数量级，说明每一步都对上了。

---

## 3. 五个文件的分工

```
                     ┌──────────────────────┐
  image.jpg ────────►│ preprocess_image.py  │──► [1, 3, 224, 224]
                     └──────────────────────┘            │
                                                          ▼
                     ┌──────────────────────┐   ┌──────────────────┐
                     │  image_encoder.py    │◄──│ patchify + ViT   │
                     │  TODO-01 ~ 06        │   └──────────────────┘
                     └──────────────────────┘            │
                                                          ▼ [1, 512]
                     ┌──────────────────────┐   ┌──────────────────┐
     "a dog" ───────►│ preprocess_text.py   │──►│ 77 个 token id   │
                     └──────────────────────┘   └──────────────────┘
                                                          │
                     ┌──────────────────────┐             ▼
                     │  text_encoder.py     │◄── 查表 + 12 层 + EOT
                     │  TODO-07             │             │
                     └──────────────────────┘             ▼ [1, 512]
                                                          │
                     ┌────────────────────────────────────┴──┐
                     │  clip.py  TODO-08 相似度 / TODO-09 损失 │
                     └───────────────────────────────────────┘
                                          │
                     ┌────────────────────┴──┐
                     │  test.py  裁判         │
                     └───────────────────────┘
```

| 文件 | 行数 | 谁写的 | 职责 |
| --- | --- | --- | --- |
| `preprocess_image.py` | 34 | 给定 | 缩放、裁剪、归一化成 `[1,3,224,224]` |
| `preprocess_text.py` | 123 | 给定 | 清洗、分词、BPE、补齐成 `[B,77]` |
| `image_encoder.py` | 247 | **你填 6 组** | 图像塔全部前向 |
| `text_encoder.py` | 65 | **你填 1 组** | 文本塔前向（复用图像塔的注意力块） |
| `clip.py` | 95 | **你填 2 组** | 相似度矩阵、对比损失、排序 |
| `test.py` | 132 | 给定 | 加载、对拍、跑 10 个案例 |
| `helpers.py` | 63 | 给定 | LayerNorm / GELU / unit_vector 的参考实现 |

**一个关键设计**：`text_encoder.py` 第 7 行 `from image_encoder import LayerNorm, TransformerBlock`。文本塔**复用**图像塔的 Transformer 块，只把 `heads` 从 12 换成 8。这不是偷懒，是 CLIP 的真实结构——两个塔的 Transformer 块在数学上完全同构，只有宽度和头数不同。你的代码必须写成「按权重形状自适应」，而不是「硬编码 768」。

---

## 4. 形状护照

这是整个项目的钥匙。任何时候你不知道下一行该写什么，就问自己：**「这一步之后，形状是什么？」**

### 图像线

| 步骤 | 形状 | 含义 |
| --- | --- | --- |
| 原图 | `[B, 3, 224, 224]` | B 张图，3 通道，224×224 |
| patchify ① | `[B, 3, 7, 32, 7, 32]` | 高拆成 7 块 × 32 像素，宽同理 |
| patchify ② | `[B, 7, 7, 3, 32, 32]` | 两个块索引提前 |
| patchify ③ | `[B, 49, 3072]` | 49 块，每块 3×32×32 压平 |
| 线性投影 | `[B, 49, 768]` | 每块变 768 维 |
| 拼 CLS | `[B, 50, 768]` | 前面插一个全局 token |
| 加位置 | `[B, 50, 768]` | 广播相加 |
| 12 × Block | `[B, 50, 768]` | 形状不变 |
| 取 CLS | `[B, 768]` | `x[:, 0, :]` |
| 投影 | `[B, 512]` | 进入共享空间 |
| 单位化 | `[B, 512]` | 长度全变成 1 |

### 文本线

| 步骤 | 形状 | 含义 |
| --- | --- | --- |
| 字符串 | `list[str]` | 任意文本 |
| token ids | `[B, 77]` | SOT + BPE + EOT + PAD(0) |
| 查表 | `[B, 77, 512]` | 每个 id 换成一个 512 维向量 |
| 加位置 | `[B, 77, 512]` | 广播相加 |
| 12 × Block（causal） | `[B, 77, 512]` | 形状不变 |
| 取 EOT | `[B, 512]` | 每个样本第一个 49407 位置 |
| 投影 | `[B, 512]` | `text_projection` 是方阵 |
| 单位化 | `[B, 512]` | 长度全变成 1 |

### 汇合

| 操作 | 形状 |
| --- | --- |
| 图像 `[N,512]` × 文本ᵀ `[512,M]` | `[N, M]` 相似度矩阵 |
| 一批 B 个图文对 | `[B, B]`，对角线是正样本 |
| `rank(scores)` | `[M]` 或 `[N]` 的整数索引 |

**记法**：整个过程里，`B`（批次）、`L`（序列长度）、`D`（宽度）一直跟着你。`D` 在图像塔是 768，在文本塔是 512，最后都被投影成 512。`L` 在图像塔是 50，在文本塔是 77。

---

## 5. 三个核心机制

### 5.1 切块为什么等于卷积

原始 ViT 用的是一个 `Conv2d(3, 768, kernel_size=32, stride=32)`。卷积核 32×32、步长 32、无重叠、无 padding，输出就是 7×7=49 个位置，每个位置一个 768 维向量。

**关键事实**：当 kernel_size == stride 且没有重叠时，卷积**等价于**「把每个 patch 拉平，做一次全连接」。

数学上：

```
conv 输出[i,j] = Σ_{c,h,w} patch[i,j,c,h,w] · weight[c,h,w]
             = patch_vec · weight_vec
             = (patch_matrix @ weight.T)
```

所以代码里没有卷积，只有：

```python
patches = images.reshape(B, 3, 7, 32, 7, 32)      # 拆
patches = patches.transpose(0, 2, 4, 1, 3, 5)     # 排
patches = patches.reshape(B, 49, 3072)            # 平
embeddings = patches @ patch_weight.T             # 乘
```

四行做完一个卷积。**这就是 ViT 论文说「用 Transformer 替代卷积」的字面含义**——不是不用卷积核，而是把卷积核换成了等价的矩阵乘法。

**为什么必须 transpose**：
`reshape` 只按内存顺序重新切分，它切出来的顺序是 `(3, 7, 32, 7, 32)`，也就是「通道在最外层，块的行列夹在中间」。而我们需要的是 `(7, 7, 3, 32, 32)`——「块的行列在最外层，通道和像素在里面」。`transpose(0,2,4,1,3,5)` 就是把这个顺序换过来。

**为什么顺序错了还能跑通**：
因为 `reshape(B, 49, 3072)` 无论如何都会产出 `[B,49,3072]` 这个形状。形状永远对，但每个 3072 维向量的**内容**是错的——第 j 个元素对应的不是同一个像素位置。矩阵乘法照样算，结果是一个「看起来正常但毫无意义」的向量。**这是本项目唯一会静默失败的步骤。**

判断方法：如果 image embedding 和后面对不上，但形状没错、也没报错，第一时间怀疑这里。

### 5.2 注意力就是加权平均

一个注意力头做的事，用一句话说：

> 对每个位置，问它「你跟其他每个位置有多配」（Q·K），把配得的分数变成概率（softmax），然后按概率把其他位置的信息加权平均过来（·V）。

拆开看形状：

```
q, k, v 各 [B, H, L, 64]
scores = q @ kᵀ / √64     → [B, H, L, L]
P = softmax(scores)        → [B, H, L, L]，每行和 = 1
out = P @ v                → [B, H, L, 64]
```

**为什么先分头再算**：分成 H 个头之后，`[B, H, L, 64]` 里的 H 被当成批次维，于是 `q @ kᵀ` 自动对每个头独立做矩阵乘法。一行代码，12 个头并行。这就是「多头」的实现方式——不是循环 12 次，是把头塞进 batch 维。

**为什么要除以 √64**：
`q·k` 是 64 个数的乘积之和。如果每个分量是均值 0、方差 1 的随机数，点积的方差就是 64，标准差 8。分数一动就是 ±20，`exp(20)` 早就溢出了，softmax 会变成近似 one-hot——只有一个位置是 1，其余全 0，梯度也几乎为 0。除以 `√64 = 8` 把方差拉回 1，softmax 才有「软」的余地。

**为什么减最大值**：
`exp` 在 float32 里，超过 88 就变成 `inf`。softmax 的分子分母同时除以 `exp(max)`，数学结果不变，但最大项变成 `exp(0)=1`，永远不会溢出。这叫 log-sum-exp 技巧，是数值稳定的标准做法。

**causal mask 是什么**：
文本塔必须保证「第 i 个位置只能看到 0..i」，否则训练时模型会偷看后面的词，预测就变得毫无意义。实现是一行：

```python
for query in range(L):
    scores[:, :, query, query+1:] = -1e9
```

`exp(-1e9) = 0`，这些位置在 softmax 后权重为 0。

**为什么用 -1e9 而不是 -inf**：
`-inf` 减 `-inf` 会得到 `nan`。当整行都是 `-inf` 时（不会发生在正常的 causal mask 上，但防御性写法更安全），`max` 也是 `-inf`，`-inf - (-inf) = nan`。`-1e9` 是个足够小的有限数，`exp(-1e9)` 在 float32 下就是 0，但不会产生 nan。

**顺带一个容易忽略的点**：这个 checkpoint 的文本塔**没有 padding mask**，只有 causal mask。因为 EOT 之后的 PAD 位置在 causal 的视角下「未来不可见」，所以 EOT 位置的输出天然不受 PAD 影响。这也是为什么 `preprocess_text.encode()` 里 PAD 填 0 就够了，不需要额外的 mask。

### 5.3 双塔怎么被拉到一起

两个塔各自输出 512 维向量后，做 L2 归一化：

```python
length = np.sqrt((x * x).sum(axis=-1, keepdims=True))
x = x / np.maximum(length, 1e-12)
```

归一化之后，**点积就等于余弦相似度**，取值范围 `[-1, 1]`。

为什么一定要归一化：
1. 尺度信息被抹掉，只留方向（方向才承载语义）。
2. 相似度有界，softmax 的温度才有意义。
3. 检索时可以用矩阵乘法一次性算完 `N×M` 个分数，不用逐个算。

然后是对称交叉熵。一批 B 个图文对，得到 `[B, B]` 矩阵，对角线是正确配对：

```
loss = ½ [ CE(行方向) + CE(列方向) ]
CE(行) = -1/B · Σ_i log( exp(s_ii) / Σ_j exp(s_ij) )
```

行方向是「给一张图，从 B 句话里挑出对的那句」，列方向是「给一句话，从 B 张图里挑出对的那张」。两个方向都算，是 CLIP 论文的对称设计。

**代码里的等价变形**：

```python
-log(p_correct) = log(Σ exp(s_ij)) - s_ii
```

因为已经减过 `row_max`，右边两项都被减了同一个常数，差不变，所以可以安全地用 `shifted` 直接算。

**关于 `logit_scale`**：
这个 checkpoint 的 `logit_scale = 4.60517`，`exp(4.60517) = 100`。也就是温度 = 0.01。这个值把 0.78 和 0.55 的余弦差放大成 23 个 logit，softmax 几乎是 one-hot。

所以实测 `loss = 1.29e-5` 接近 0，**不是因为模型多强，而是因为这 10 张图它已经烂熟了**（同一个 checkpoint 微调过的数据）。这个数字只能说明实现正确，不能当性能指标。

---

## 6. 逐文件逐 TODO

下面按执行顺序讲，每个 TODO 给：**要做什么 → 怎么写 → 为什么 → 坑在哪**。

---

### 6.1 `preprocess_image.py`（给定，但必须看懂）

```python
def __call__(self, path):
    with Image.open(path) as image:
        width, height = image.size
        if width <= height:
            size = (224, int(224 * height / width))   # 短边缩到 224
        else:
            size = (int(224 * width / height), 224)
        image = image.resize(size, Image.Resampling.BICUBIC)
        left = round((size[0] - 224) / 2)             # 中心裁剪
        top  = round((size[1] - 224) / 2)
        image = image.crop((left, top, left+224, top+224)).convert('RGB')
        return self.to_tensor(image)
```

```python
def to_tensor(self, image):
    pixels = np.array(image, dtype='float32').transpose(2, 0, 1) / 255
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)[:, None, None]
    std  = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)[:, None, None]
    return ((pixels - mean) / std)[None]
```

三个要点：

1. **短边缩放到 224，再中心裁剪**，不是直接拉伸成 224×224。拉伸会改变宽高比，让物体变形，而模型训练时见的是不变形的图。
2. **均值/标准差是 CLIP 自己的常数**，不是 ImageNet 的 `[0.485, 0.456, 0.406]`。用错常数，输入分布整体偏移，特征会明显变差但不会报错。
3. `transpose(2,0,1)` 把 HWC 变 CHW，`[None]` 加批次维。`[:, None, None]` 把 `[3]` 变成 `[3,1,1]`，才能和 `[3,224,224]` 广播。

---

### 6.2 `preprocess_text.py`（给定，但它是 token 一致性的关键）

流程：`clean` → `tokenize` → `byte_encoder` → `bpe` → `vocab` 查 id → 补 SOT/EOT/PAD。

**`clean`**：HTML 反转义两次、cp1252 修补、弯引号转直引号、连字（ﬁ→fi）展开、全角转半角（NFKC）、NFC 归一化、转小写、空白折叠。
这些看着琐碎，但少一步，token 序列就会和参考差一个 id，第一条断言直接挂。

**`tokenize`**：不用正则，按 Unicode 类别手写扫描。
- `L`（字母）连续吃掉，形成一个词；
- `N`（数字）单个成 token（CLIP 就是这么切的：`2020` → `2`,`0`,`2`,`0`）；
- 其他符号连续成串；
- 缩写 `'s 't 're 've 'm 'll 'd` 单独切出来。

这是 CLIP 原始正则的等价实现，但绕开了 `regex` 和 `ftfy` 两个依赖。

**`byte_encoder`**：把 256 个字节映射成可打印的 Unicode 字符。就是 GPT-2 那套 byte-level BPE——先转字节，保证任何字符（包括中文、emoji）都能表示，再在字节序列上做 BPE。

```python
values = list(range(33,127)) + list(range(161,173)) + list(range(174,256))
# 可打印的字节直接用；剩下 68 个不可打印的，映射到 256 以上
```

**`bpe`**：反复找「相邻对里 rank 最小」的那一对，合并，直到没有可合并的。
`ranks` 是 4 万多条合并规则的优先级表，rank 越小越先合并。

**`encode`**：

```python
tokens = np.array([[0] * 77 for text in texts], dtype='int64')   # PAD = 0
for index, text in enumerate(texts):
    ids = [49406] + self.token_ids(text) + [49407]              # SOT + ... + EOT
    ids = ids[:77]
    ids[-1] = 49407                                             # 截断后强制以 EOT 结尾
    tokens[index, :len(ids)] = ids
```

`ids[:77]` 之后为什么还要 `ids[-1] = 49407`：如果句子太长被截断，原来的 EOT 已经被切掉了，必须把最后一个位置改回 EOT，否则文本塔找不到句子结束的位置。

---

### 6.3 `image_encoder.py`

#### 已给的 `LayerNorm`

```python
mean = x.mean(axis=-1, keepdims=True)
centered = x - mean
variance = (centered * centered).mean(axis=-1, keepdims=True)
normalized = centered / np.sqrt(variance + 1e-5)
return normalized * self.weight + self.bias
```

逐 token 归一化：每个 768 维向量自己减均值、除标准差，然后乘可学习的 `weight`、加 `bias`。

`keepdims=True` 是关键——保留成 `[B,L,1]` 才能和 `[B,L,D]` 广播。如果压成 `[B,L]`，NumPy 会从右边对齐，变成按 L 维广播，结果完全错。

#### 已给的 `GELU`

```python
for value in values:
    activated.append(math.erf(float(value) / math.sqrt(2.0)))
return 0.5 * x * (1.0 + erf_values)
```

精确 GELU：`0.5·x·(1+erf(x/√2))`。为什么不用 `tanh` 近似：权重是用精确版本训练的，近似版会有微小偏差，虽然只有 1e-3 量级，但会累积到 12 层之后。

用 Python 循环是为了遵守「基础语法」的要求。实际工程里应该用 `scipy.special.erf` 或查表。

---

#### TODO-01 `patchify`（3 个空）

```python
def patchify(self, images):
    # Step 1: [B,3,224,224] -> [B,3,7,32,7,32]
    patches = images.reshape(images.shape[0], 3, 7, 32, 7, 32)

    # Step 2: [B,3,7,32,7,32] -> [B,7,7,3,32,32]
    patches = patches.transpose(0, 2, 4, 1, 3, 5)

    # Step 3: [B,7,7,3,32,32] -> [B,49,3072]
    return patches.reshape(images.shape[0], 49, 3072)
```

**每个数字的来历**：
- `7 = 224 / 32`，`49 = 7 × 7`，`3072 = 3 × 32 × 32`。
- `transpose` 的参数是**轴的编号**，不是维度大小。`(0,2,4,1,3,5)` 的意思是：新的第 0 轴取原来的第 0 轴，新的第 1 轴取原来的第 2 轴，以此类推。

**为什么不是 `(0,2,4,1,5,6)`**：
六维数组的轴编号只有 `0~5`。写 `5,6` 会直接 `AxisError`。我第一次就错在这里，报错很明确，反而好办。

**为什么是这个顺序而不是 `(0,4,2,1,3,5)`**：
`(0,2,4,...)` 取的是「高方向的块索引」，`(0,4,2,...)` 取的是「宽方向的块索引」。两者都会得到 `[B,7,7,3,32,32]`，但块的行列顺序对调了——第 k 个 patch 对应的是转置后的位置。形状对，内容错。**正确顺序是「先行后列」**，和 `reshape` 的行优先展开一致。

**验证方法**（自己动手确认，比看一百遍强）：

```python
x = np.arange(3*224*224).reshape(1,3,224,224)
p = patchify(x)                      # [1,49,3072]
# 第 0 块应该包含左上角 32×32 的像素
assert set(p[0,0]) == set(x[0,:,0:32,0:32].ravel())
# 第 1 块应该是第一行的第二个块
assert set(p[0,1]) == set(x[0,:,0:32,32:64].ravel())
```

---

#### TODO-02 `split_heads`（2 个空）

```python
def split_heads(self, x):
    batch, length, width = x.shape
    x = x.reshape(batch, length, self.heads, self.head_dim)   # [B,L,H,64]
    return x.transpose(0, 2, 1, 3)                            # [B,H,L,64]
```

**为什么 reshape 不丢数据**：`768 = 12 × 64`，整除。`reshape` 只是把最后一轴「重新贴标签」，内存里的数字顺序一点没动。第 0 个头拿到的就是原来 768 维里的前 64 维。

**为什么要把头提到前面**：后面要算 `q @ kᵀ`。`[B,L,H,64] @ [B,L,64,H]` 是错的——最后两维不匹配。而 `[B,H,L,64] @ [B,H,64,L]` 正好，而且 `H` 变成了批次维，12 个头自动并行。

**文本塔的 8 头怎么办**：`self.heads` 是从 `weights` 里读出来的（`head_dim = width // heads`），所以同一份代码，图像塔得到 12 头 × 64 维，文本塔得到 8 头 × 64 维。**不要硬编码 12。**

---

#### TODO-03 `__call__`（11 个空，全项目最重）

```python
qkv = x @ self.qkv_weight.T + self.qkv_bias       # [B,L,D] -> [B,L,3D]
q, k, v = np.split(qkv, 3, axis=-1)               # 各 [B,L,D]

q = self.split_heads(q)                            # [B,H,L,64]
k = self.split_heads(k)
v = self.split_heads(v)

kt = k.transpose(0, 1, 3, 2)                       # [B,H,64,L]
scores = (q @ kt) / np.float32(math.sqrt(self.head_dim))   # [B,H,L,L]

if causal:
    for query in range(x.shape[1]):
        scores[:, :, query, query+1:] = -1e9

shifted = scores - scores.max(axis=-1, keepdims=True)
exponentials = np.exp(shifted)
probabilities = exponentials / exponentials.sum(axis=-1, keepdims=True)

context = probabilities @ v                        # [B,H,L,64]
context = context.transpose(0, 2, 1, 3)            # [B,L,H,64]
context = context.reshape(x.shape[0], x.shape[1], self.width)   # [B,L,D]
return context @ self.out_weight.T + self.out_bias
```

**Step 1 的 `.T` 从哪来**：
PyTorch 的 `nn.Linear` 存权重是 `[out_features, in_features]`。矩阵乘法要 `[in] @ [in,out]`，所以必须转置。`x @ W.T` 的形状是 `[B,L,D] @ [D,3D] = [B,L,3D]`。
如果忘了 `.T`，形状会变成 `[B,L,D] @ [3D,D]`，直接报错——这个错误好抓。

**Step 2 为什么可以 `np.split(..., 3, axis=-1)`**：
PyTorch 的 `in_proj_weight` 是 `[3D, D]`，把 q、k、v 三个投影矩阵**竖着拼**在一起。所以一次矩阵乘法相当于三次，切三段就是 q、k、v。这叫 fused QKV，比三次单独乘快。

**Step 5 的 `np.float32(...)`**：
`scores` 是 float32，`math.sqrt` 返回 Python float（float64）。`float32 / float64` 会提升成 float64，12 层下来误差会累积。显式转成 float32 保持精度一致。这是数值对齐的关键细节，很容易忽略。

**Step 7 的 mask 为什么在 Step 8 之前**：
必须先 mask、再取 max。如果反过来，某行的最大值可能来自一个被屏蔽的位置，减完之后那一位变成 0，其余位变成 -1e9 量级，`exp` 后整行都是 0，除以 0 得到 nan。

**Step 12-13 的两步不能省**：
`[B,H,L,64]` 不能直接 `reshape(B,L,D)`——那样会把「头的顺序」和「token 的顺序」搅乱。必须先 `transpose(0,2,1,3)` 回到 `[B,L,H,64]`，再 reshape 成 `[B,L,D]`。这时 D 的前 64 维是第 0 个头，接着 64 维是第 1 个头，和 `out_proj` 权重的排列一致。

---

#### TODO-04 `TransformerBlock`（8 个空）

```python
h = self.norm1(x)              # pre-LN
a = self.attention(h, causal=causal)
x = x + a                      # 残差 1
h = self.norm2(x)
h = h @ self.fc1_weight.T + self.fc1_bias    # D -> 4D
h = self.gelu(h)
h = h @ self.fc2_weight.T + self.fc2_bias    # 4D -> D
return x + h                   # 残差 2
```

**pre-LN 还是 post-LN**：
这段是 pre-LN——归一化在残差**分支内部**，残差主干是干净的 `x + ...`。
原始 Transformer 是 post-LN（`LN(x + Attn(x))`），训练时需要 warmup，否则容易发散。pre-LN 梯度更稳，是现在的主流。CLIP 用的是 pre-LN，写反了数值会对不上。

**MLP 为什么先扩 4 倍再缩回来**：
`D → 4D → D`。4 倍是个经验值，给模型一个「更宽的工作空间」做非线性变换。图像塔 `768 → 3072 → 768`，文本塔 `512 → 2048 → 512`。

**为什么同一份代码能通吃两个塔**：
因为 `fc1_weight` 的形状是从 `weights` 读的（`[4D, D]`），不是写死的。`.T` 之后自动匹配。

---

#### TODO-05 `embed`（3 个空）

```python
patches = self.patchify(images)                  # [B,49,3072]
embeddings = patches @ self.patch_weight.T       # [B,49,768]
cls = np.tile(self.cls, (images.shape[0], 1, 1)) # [B,1,768]
tokens = np.concatenate((cls, embeddings), axis=1)   # [B,50,768]
return tokens + self.position                    # 广播 [50,768]
```

**`patch_weight` 是怎么来的**：
`weights['visual.conv1.weight']` 形状是 `[768, 3, 32, 32]`，在 `__init__` 里被 `reshape(768, 3072)`。这一步是把卷积核拉平成矩阵，等价于全连接的权重。`[768, 3072]` 是 `[out, in]`，所以乘的时候要 `.T`。

**CLS token 是什么**：
一个可学习的 768 维向量，和 49 个 patch 一起进 Transformer。它不绑定任何具体位置，作用是一个「空白的记事贴」——12 层之后，它通过注意力把全图的信息汇总到自己身上。最后取它当整图的表示。

为什么用 CLS 而不是把 49 个 patch 平均：平均是固定权重的池化，CLS 是**学习出来的池化**——它自己决定该关注哪些块。

**位置编码为什么是加法而不是拼接**：
`position` 是 `[50,768]`，直接加到 `[B,50,768]` 上，靠广播。加法让每个位置有一个「偏移」，模型可以从偏移里读出位置信息。拼接会变成 `[B,50,1536]`，维度翻倍，CLIP 没这么做。

**`np.tile` 的三个参数**：
`(B,1,1)` 表示「第 0 维复制 B 次，第 1、2 维不变」。`self.cls` 是 `[1,1,768]`，复制后是 `[B,1,768]`。

---

#### TODO-06 `__call__`（7 个空）

```python
x = self.embed(images)          # [B,50,768]
x = self.pre_norm(x)            # ln_pre
for block in self.blocks:       # 12 层
    x = block(x, causal=False)
cls = x[:, 0, :]                # [B,768]
output = self.post_norm(cls) @ self.projection   # [B,512]

squared = output * output
lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))
lengths[lengths < 1e-12] = 1e-12
return output / lengths
```

**`causal=False` 是图像塔和文本塔的唯一结构差异**：
49 个 patch 是同时「看到」整张图的，没有先后顺序，所以不遮。文本有顺序，必须遮。这个布尔值一路传到 `MultiHeadAttention`。

**`x[:, 0, :]` 为什么是 CLS**：
因为 `embed` 里把 CLS 拼在了第 0 位。取第 0 个 token 就是取 CLS。

**`visual.proj` 为什么不转置**：
这个张量在 npz 里已经是 `[768, 512]`，即 `[in, out]`。而 `nn.Linear` 的权重是 `[out, in]`。**两个来源的约定不一样**，必须照抄：
- `attn.in_proj_weight`、`mlp.c_fc.weight` 等：`[out, in]` → 要 `.T`
- `visual.proj`、`text_projection`：`[in, out]` → 不要 `.T`

写反了形状会变成 `[B,768] @ [768,512]` vs `[B,768] @ [512,768]`，后者直接报错。但如果两个都是方阵（文本的 `text_projection` 是 `[512,512]`），形状检查不出来，只能靠数值对拍发现。**这是第二个静默失败点。**

**归一化里的 `1e-12` 保护**：
如果某个向量全是 0（理论上不会，但防御性写法），长度是 0，除法得到 inf 或 nan。先把小于 `1e-12` 的长度抬到 `1e-12`，除法就安全了。

`lengths[lengths < 1e-12] = 1e-12` 是布尔索引赋值，直接改数组里的元素。注意 `lengths` 必须是可写的（`np.sqrt` 返回的是新数组，可写）。

---

### 6.4 `text_encoder.py` — TODO-07（4 个空）

```python
x = self.embed(tokens)                    # [B,77,512]
for block in self.blocks:
    x = block(x, causal=True)             # 12 层，遮未来
x = self.post_norm(x)

eot = tokens.argmax(axis=1)               # [B]
pooled = x[np.arange(x.shape[0]), eot]    # [B,512]
output = pooled @ self.projection         # [B,512]

squared = output * output
lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))
lengths[lengths < 1e-12] = 1e-12
return output / lengths
```

**`causal=True` 的意义**：
第 i 个 token 只能看到 0..i。所以最后一个真实 token（EOT）的输出，是「读完整个句子」之后的表示。这就是为什么可以用 EOT 当整句的摘要。

**为什么用 `argmax` 找 EOT**：
EOT = 49407，是词表里最大的 id（`vocab_size - 1`）。`argmax` 返回第一个最大值的下标，正好是第一个 EOT 的位置。

为什么不用固定下标 76：句子短的时候 EOT 不在 76 位，后面全是 PAD=0。取 76 会取到一个 PAD 位置的输出（虽然 causal 下 PAD 位置等于「重复 EOT 的表示」，但那是实现巧合，不该依赖）。

**`x[np.arange(B), eot]` 是什么**：
高级索引。`np.arange(B)` 是 `[0,1,...,B-1]`，`eot` 是 `[e0,e1,...,eB-1]`。两个数组配对，取 `x[0,e0]`、`x[1,e1]`……每个样本取自己那一行。如果只写 `x[:, eot]`，NumPy 会当成「取所有行、这些列」，形状变成 `[B,B,512]`。

**`text_projection` 为什么也不转置**：
它是 `[512,512]`，方阵。转不转置形状都一样，但数值不同。CLIP 的约定是 `[in,out]`，所以不转。

---

### 6.5 `clip.py` — TODO-08 / 09

#### TODO-08 相似度（1 个空）

```python
def similarity(self, images, texts):
    transposed = texts.T          # [M,512] -> [512,M]
    return images @ transposed    # [N,512] @ [512,M] = [N,M]
```

因为两侧都已经单位化，点积就是余弦相似度。`[N,M]` 里第 i 行第 j 列 = 「第 i 张图和第 j 句话有多像」。

一行矩阵乘法算完 `N×M` 个分数。如果逐个算，要写两层循环，慢几百倍。**这是向量化的意义**——不是省代码，是利用 BLAS。

#### TODO-09 对比损失（6 个空）

```python
similarities = self.similarity(images, texts)      # [B,B]
scale = np.exp(self.weights['logit_scale'])        # 标量，exp(4.605)=100
logits = similarities * scale                      # [B,B]

losses = []
for direction in (logits, logits.T):
    row_max = direction.max(axis=1, keepdims=True)
    shifted = direction - row_max
    totals = np.exp(shifted).sum(axis=1)           # [B]
    row_losses = [math.log(float(t)) - float(shifted[i, i])
                  for i, t in enumerate(totals)]
    losses.append(sum(row_losses) / len(row_losses))

return (losses[0] + losses[1]) / 2.0
```

**为什么循环两次**：
`logits` 是「图找文」（每行是一张图，从 B 句话里挑），`logits.T` 是「文找图」（转置后每行是一句话，从 B 张图里挑）。两个方向都要算，取平均。

**为什么 `shifted[i, i]` 在两方向都对**：
转置之后，原来的 `[i,j]` 变成 `[j,i]`。正确配对在转置矩阵里的位置是 `[j,i]` 其中 `j=i`，还是 `[i,i]`。对角线不变。

**为什么用 `math.log` 而不是 `np.log`**：
`math.log` 返回 Python float，`np.log` 返回 numpy 标量。这里要的是标量，而且 `math.log` 对单个数的精度更直接。用 `np.log(totals)` 然后 `.mean()` 也可以，但作业要求用基础语法。

**为什么用列表推导而不是向量化**：
同样是「基础语法」要求。工程上应该写 `np.log(totals) - np.diag(shifted)`，一行搞定，快 10 倍。

**数值验证**：
`loss` 应该在 `[0, log(B)]` 之间。B=10 时，随机猜测的 loss ≈ `log(10) = 2.3`。实测 `1.29e-5`，说明几乎完美分开。

---

### 6.6 `test.py` 的裁判逻辑（给定，但值得看）

```python
# 先算自己的 embedding，再和参考比
self.images = np.concatenate([model.encode_image(...) for row in gallery])
self.texts  = model.encode_text([row['text'] for row in gallery])

# 对拍
assert_array_equal(preprocess_text(texts), reference['tokens'])
assert_allclose(images, reference['image_embeddings'], rtol=5e-4, atol=5e-5)
assert_allclose(texts,  reference['text_embeddings'],  rtol=5e-4, atol=5e-5)
```

注意 `self.images` 是逐张 `encode_image` 再 `concatenate`，不是一次传 10 张。因为 `PreprocessImage` 一次只处理一张（`Image.open(path)` 单个路径），返回 `[1,3,224,224]`，拼起来变 `[10,3,224,224]`。

**检索案例的两种方向**：

```python
if case['direction'] == 'text_to_image':
    scores = similarity(self.images, texts[index:index+1])[:, 0]   # [10,1] -> [10]
else:
    scores = similarity(images[index:index+1], self.texts)[0]      # [1,10] -> [10]
```

两种都压成一维的 10 个分数，然后 `rank(scores)` 排序取第一个。

**`rank` 为什么用 Python 的 `list.sort` 而不是 `np.argsort`**：
`np.argsort` 默认不稳定（quicksort），相同分数时顺序不确定。`list.sort` 是稳定的（Timsort），相同分数保持原顺序。作业要求「stable basic list sorting」，是为了让结果可复现。

```python
order.sort(key=lambda index: -float(scores[index]))
```

`-float(...)` 把升序变成降序。注意 `scores[index]` 是 numpy 标量，转成 float 再取负，避免 numpy 类型参与比较时的意外行为。

---

## 7. 七个最容易踩的坑

| # | 坑 | 表现 | 怎么发现 |
| --- | --- | --- | --- |
| 1 | patchify 的 transpose 顺序错 | 形状全对，embedding 差 0.1 量级 | 只能靠对拍；单样本手算 |
| 2 | 忘了 `.T` | 形状报错（多数）或数值错（方阵） | 看形状；`text_projection` 是方阵，特别隐蔽 |
| 3 | 图像 `visual.proj` 多转了 | 形状报错 | 记住 `[in,out]` 不转 |
| 4 | mask 在 max 之后 | 整行 nan | `np.isnan` 检查 |
| 5 | `math.sqrt` 提升成 float64 | 误差累积到 1e-3 | 显式 `np.float32` |
| 6 | EOT 用固定下标 76 | 短句全错 | 打印 `tokens` 看 EOT 位置 |
| 7 | 除法没做 `1e-12` 保护 | 偶发 inf | 只在特定输入出现，难复现 |

---

## 8. 建议的阅读 / 理解顺序

不要从头读。按数据流的顺序，每一步都能立刻验证：

1. **先跑通**：`python -B test.py --check`，看它 PASS。先有正确结果，再理解为什么。
2. **读 `preprocess_image.py`**（34 行）：打印 `model.preprocess_image(path).shape`，确认 `[1,3,224,224]`。
3. **手推 `patchify`**：用 `np.arange` 造假图，验证第 0 块和第 1 块的内容（见 TODO-01 的验证代码）。这一步花 15 分钟，能省掉后面两小时的困惑。
4. **读 `TransformerBlock`**：只有 8 行有效代码，先理解「两个残差 + 两个 LN」的骨架，再往里填。
5. **读 `MultiHeadAttention`**：重点看形状，别管数学。每个 `@` 左边右边各是什么形状，写下来。
6. **读 `text_encoder.py`**：对比图像塔，找出三个差异（8 头、causal、EOT 池化）。
7. **读 `clip.py`**：最抽象但最短，20 行。
8. **最后读 `test.py`**：看它怎么用这些函数，反过来验证你的理解。

---

## 9. 运行

```bash
cd submit
python -B test.py --check                                    # 数值校验
python -B test.py --text "a dog running on the beach"        # 文搜图
python -B test.py --image demo_data/images/xxx.jpg           # 图搜文
python -B test.py --interactive                              # 交互模式
```

需要 `openclip.npz`（613 MB）和 `demo_data/`。前者因为超过 GitHub 100 MB 限制，仓库里没有，从课程包复制：

```bash
copy "..\project4-multimodal-student\openclip.npz" ".\openclip.npz"
```

实测输出：

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921942248535493e-05
T2I-01 PASS For Naomi Watts, Art Is Like a Tattoo. She Explains How.
...
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

---

## 10. 和你之前自学内容的连接

这个项目和你在学的两门课是直接接上的：

- **CS231n 的 CNN 部分**：`patchify + 线性投影` 就是「用矩阵乘法实现一个 stride=kernel 的卷积」。想通这一点，ViT 和 CNN 的关系就清楚了——ViT 不是不要卷积，是把卷积变成了 attention 之前的 token 化。
- **李宏毅的 Transformer 课**：`q @ kᵀ / √d`、`softmax`、`P @ v` 这三行，是他课上那张图的逐字翻译。自己写一遍，比看十遍动画有用。
- **CLIP 原文**：`loss = ½[CE(行) + CE(列)]` 就是论文里的 `L = (L_i2t + L_t2i)/2`。你写的这 20 行，就是那篇论文的核心公式。

**下一步可以自己动手的**：
- 把 `GELU` 的 Python 循环换成 `scipy.special.erf`，看误差和速度变化。
- 把 `contrastive_loss` 的列表推导换成 `np.log(totals) - np.diag(shifted)`，验证数值一致。
- 把 `encode_image` 改成真正的批量处理（一次传 10 张），看能否提速。
- 用 `--text` 输入一些「模型没见过的」描述，观察失败案例——这比 10/10 更能说明模型的边界。
