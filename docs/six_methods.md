# 六种比较方法

`src/subject_aware_l0/experiments.py` 的 `compare()` 运行下面六种方法。
它是 Python 模块，不是名为 `experiments` 的顶层文件夹。
单图命令入口是 `scripts/run_image.py`；批量 manifest 实验尚未连接。

记输入为 $I$、输出为 $S$，主体二值 mask 为 $M$。

| 输出名 | 含义 | 是否使用主体 mask |
| --- | --- | --- |
| `global_l0` | 全图使用同一个梯度计数惩罚，原论文核心方法 | 否 |
| `weighted_l0_hard` | 主体内部弱平滑，背景强平滑，边界直接切换 | 是 |
| `weighted_l0_soft` | 主体内部弱平滑，向外逐渐过渡到背景强度 | 是 |
| `composite_l0` | 先全图 L0，再用软保护图把原图主体混合回来 | 是 |
| `bilateral` | 按空间距离、颜色相似度做局部加权平均 | 否 |
| `tvl1_per_channel` | 每个 RGB 通道分别做 TV-L1 去噪/平滑 | 否 |

## 核心公式

全局和加权 L0 共享以下形式：

$$E(S)=\sum_p\|S_p-I_p\|_2^2+\sum_p\lambda_p\mathbf1[\|(D_xS)_p\|_2^2+\|(D_yS)_p\|_2^2>0].$$

- Global：$\lambda_p=\lambda_{bg}$。
- Hard：$P=M$。
- Soft：主体内 $P_p=1$；主体外 $P_p=\max(1-d(p,M)/r,0)$。
- 两种 weighted 方法都用 $\lambda_p=(1-P_p)\lambda_{bg}+P_p\lambda_{fg}$。

主体保护使用较小的 $\lambda_{fg}$，并不保证主体完全不变。
Soft 的过渡带位于 mask 外部，不是把主体内部也模糊成渐变。

Composite 则是 $S=P\odot I+(1-P)\odot S_{global}$；
在 $P=1$ 的主体内部，它直接保留原图像素。

Bilateral 的输出是邻域加权平均 $S_p=\sum_q w_{pq}I_q/\sum_q w_{pq}$，
权重取决于空间距离和颜色差异。实际调用 OpenCV。

TV-L1 的目标形式为 $\mathrm{TV}(S_c)+\tau\|S_c-I_c\|_1$，每个通道 $c$ 分别处理。
实际实现先量化成 uint8 再调用 OpenCV；$\tau$ 是保真权重，不能与 L0 的 lambda 直接比较。

## Overleaf 当前覆盖（2026-12-11 核对）

- §3.1–3.2：全局 L0 目标与交替优化公式已有。
- §3.3：hard 的 $P=M$、soft 距离保护和局部 lambda 公式已有；完整 weighted 目标通过文字说明如何修改全局目标，没有单独展开。
- §3.4：composite 公式已有；bilateral 和 TV-L1 只有文字与实现说明，尚无各自的独立公式。
- 本次只补代码注释和说明，没有修改 Overleaf。

六种核心方法之外，`--extra-controls` 会再增加 `composite_bilateral` 和
`composite_tvl1`，共八种。默认参数只是开发示例；正式对比仍需匹配背景简化程度。

## 图片准备

用户会直接在聊天中发图，再统一整理。优先原图 JPEG/PNG，保留原始分辨率；
HEIC 保留原件并另转实验副本。现有素材含截图与同场景不同动作，不能按文件数当作独立场景数。
现有内容包括约四处户外岩石背景，以及多组室内攀岩墙面；具体地点和拍摄 session 尚待确认。
最终目标是约十张有差异的图片，不是同一张图的多个处理版本。
优先补砂岩/简单天空背景、远景小主体、低对比或局部遮挡、细小装备等情况。
不要求每张来自不同运动或地点；若加入滑雪等场景，应在报告中说明扩展范围。
