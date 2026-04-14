import inspect
import torch
import torch.nn.functional as F
from typing import Callable, Dict

# =========================================
# Registry / Factory with kwarg filtering
# =========================================

_LOSS_REGISTRY: Dict[str, Callable[..., "ProjectionLoss"]] = {}

def register_loss(name: str):
    def deco(cls):
        _LOSS_REGISTRY[name] = cls
        cls.__loss_name__ = name
        return cls
    return deco

def available_losses():
    return sorted(_LOSS_REGISTRY.keys())

def _apply_aliases(cls, kwargs: dict) -> dict:
    # Optional per-class alias map, e.g. {"temperature": "tau", "t": "tau"}
    aliases = getattr(cls, "KWARG_ALIASES", None) or {}
    out = dict(kwargs)
    for a, target in aliases.items():
        if a in out and target not in out:
            out[target] = out.pop(a)
    return out

def make_projection_loss(name: str, strict: bool = False, **kwargs) -> "ProjectionLoss":
    if name not in _LOSS_REGISTRY:
        raise ValueError(f"Unknown loss '{name}'. Available: {available_losses()}")
    cls = _LOSS_REGISTRY[name]
    kw = _apply_aliases(cls, kwargs)
    sig = inspect.signature(cls.__init__)
    valid = {k: v for k, v in kw.items() if k in sig.parameters}
    unused = {k: v for k, v in kw.items() if k not in sig.parameters}
    if strict and unused:
        raise TypeError(f"Unused kwargs for loss '{name}': {sorted(unused)}")
    return cls(**valid)

# =========================================
# Base
# =========================================

class ProjectionLoss:
    """All projection losses implement __call__(zs, zs_tilde, **kwargs) with tensors shaped [B, T, D]."""
    def _check(self, zs, zs_tilde):
        if zs.ndim != 3 or zs_tilde.ndim != 3:
            raise ValueError(f"zs and zs_tilde must be [B,T,D]; got {zs.shape=} {zs_tilde.shape=}")
        if zs.shape != zs_tilde.shape:
            raise ValueError(f"Shape mismatch: {zs.shape=} vs {zs_tilde.shape=}")

    def __call__(self, zs, zs_tilde, z_tilde_original=None, *args, **kwargs):
        raise NotImplementedError

# =========================================
# Cosine
# =========================================

@register_loss("cosine")
class CosineProjectionLoss(ProjectionLoss):
    # accepts only these kwargs; others will be ignored by factory unless strict=True
    def __init__(self, **kwargs):
        pass

    def __call__(self, zs, zs_tilde, zs_tilde_original=None, **kwargs):
        self._check(zs, zs_tilde)
        # normalize zs and zs_tilde
        zs = F.normalize(zs, dim=-1)
        zs_tilde = F.normalize(zs_tilde, dim=-1)
        # compute cosine similarity
        cos_sim = (zs * zs_tilde).sum(dim=-1)    # [B,T]
        loss = -cos_sim
        return loss.mean()


@register_loss("vanilla_nce")
class VanillaNCE(ProjectionLoss):
    def __init__(self, temperature=0.07, **kwargs):
        super().__init__()
        self.temperature = temperature

    def __call__(self, zs, zs_tilde, zs_tilde_original=None, **kwargs):
        self._check(zs, zs_tilde)

        # 1. 纯净的 L2 归一化 (匹配 DINO 流形)
        zs = F.normalize(zs, dim=-1)
        zs_tilde = F.normalize(zs_tilde, dim=-1)

        B, T_seq, _ = zs.shape

        # 2. 计算相似度矩阵 (没有任何 Teacher 裁判的干预！)
        sim = torch.bmm(zs_tilde, zs.transpose(1, 2)) / self.temperature

        # 3. 构造对角线标签 (只认为 i==i 是正样本，其他全是死对头)
        labels = torch.arange(T_seq, device=zs.device).unsqueeze(0).expand(B, -1)

        # 4. 交叉熵计算推斥力
        loss = F.cross_entropy(sim.view(B * T_seq, T_seq), labels.flatten())

        return loss


@register_loss("gram_matching")
class GramMatchingLoss(ProjectionLoss):
    def __init__(self, **kwargs):
        super().__init__()

    def __call__(self, zs, zs_tilde, zs_tilde_original=None, **kwargs):
        self._check(zs, zs_tilde)
        
        s_norm = F.normalize(zs_tilde, dim=-1)
        t_norm = F.normalize(zs, dim=-1)
        
        # 计算空间自相似度 (相当于注意力 Map)
        gram_s = torch.bmm(s_norm, s_norm.transpose(1, 2))
        gram_t = torch.bmm(t_norm, t_norm.transpose(1, 2))
        
        # 强迫 Student 学习 Teacher 的空间结构拓扑
        loss = F.mse_loss(gram_s, gram_t)
        
        return loss



@register_loss("semantic_nce")
class SemanticAwareNCE(ProjectionLoss):
    def __init__(self, temperature=0.07, pos_threshold=0.7, **kwargs):
        super().__init__()
        self.temperature = temperature
        # 语义阈值：如果 Teacher 认为两个 Patch 相似度大于 0.7，就不把它们当负样本推开
        self.pos_threshold = pos_threshold

    def __call__(self, zs, zs_tilde, zs_tilde_original=None, **kwargs):
        self._check(zs, zs_tilde)

        # 1. L2 归一化
        zs = F.normalize(zs, dim=-1)
        zs_tilde = F.normalize(zs_tilde, dim=-1)

        B, T_seq, _ = zs.shape

        # =======================================================
        # 2. Teacher 裁判阶段 (不产生梯度)
        # =======================================================
        with torch.no_grad():
            # 计算 Teacher 自己的 Patch 两两相似度 [B, T, T]
            t_sim = torch.bmm(zs, zs.transpose(1, 2))

            # 找出 "假负样本"：Teacher 认为相似度很高的地方 (>0.7)
            false_neg_mask = t_sim > self.pos_threshold

            # 对角线 (i==j) 是真正的正样本，不能被屏蔽
            diag_mask = torch.eye(T_seq, device=zs.device, dtype=torch.bool).unsqueeze(0)

            # 我们需要屏蔽的，是那些 "既不在对角线上，又高度相似" 的坑人样本
            mask_to_ignore = false_neg_mask & (~diag_mask)

        # =======================================================
        # 3. Student 对齐阶段
        # =======================================================
        # 计算 Student 和 Teacher 的相似度矩阵
        sim = torch.bmm(zs_tilde, zs.transpose(1, 2)) / self.temperature

        # 核心：把假负样本的 Logit 设为极小值（-1e4），这样 CrossEntropy 就会无视它们，不产生排斥梯度！
        sim.masked_fill_(mask_to_ignore, -1e4)

        # 4. 计算对比损失
        labels = torch.arange(T_seq, device=zs.device).unsqueeze(0).expand(B, -1)
        loss = F.cross_entropy(sim.view(B * T_seq, T_seq), labels.flatten())

        return loss


@register_loss("cls_topk_cosine")
class ClsTopKCosineProjectionLoss(ProjectionLoss):
    def __init__(self, keep_ratio=0.25, **kwargs):
        """
        keep_ratio: 保留与 CLS token 最相似的前 % 的 Token 进行对齐。
                    0.25 表示只对齐最相似的前 25%，抛弃剩下的 75%。
        """
        super().__init__()
        self.keep_ratio = keep_ratio
        # 加一个锁，防止每个 batch 都 print，导致日志爆炸
        self._debug_printed = False 

    def __call__(self, zs, zs_tilde, zs_tilde_original=None, **kwargs):
        self._check(zs, zs_tilde)

        B, T_seq, D = zs.shape

        # ==========================================
        # 1. 提取 CLS Token 作为参考基准
        # ==========================================
        with torch.no_grad():
            zs_norm_target = F.normalize(zs, dim=-1) # Teacher 侧归一化

            # 严格获取 cls_token
            cls_token = kwargs.get('cls_token', None)

            # 🚨 严格阻断：如果没有传 cls_token，直接抛出异常！
            if cls_token is None:
                raise ValueError("💥 [致命错误] 必须传入 cls_token！请检查 train.py 和 loss.py 是否正确传递了 cls_token。")

            # 🌟 调试信息：只在第一个 step 打印一次，证明管道通了
            if not self._debug_printed:
                print(f"✅ [Debug] ClsTopKCosine 成功接收到了 cls_token! Shape: {cls_token.shape}")
                self._debug_printed = True

            # 确保维度匹配 [B, 1, D]
            if cls_token.dim() == 2:
                cls_token = cls_token.unsqueeze(1)
            anchor = F.normalize(cls_token, dim=-1)

            # ==========================================
            # 2. 计算相似度并筛选 Top-25%
            # ==========================================
            # 计算每个 Teacher Patch 与 CLS token 的余弦相似度 [B, T_seq]
            sim_to_anchor = (zs_norm_target * anchor).sum(dim=-1)

            # 计算需要保留的 Patch 数量 K (25%)
            k = int(T_seq * self.keep_ratio)
            k = max(1, min(k, T_seq)) # 兜底保护，防止 K 变成 0

            # 找出相似度最高的 Top-K 个 Patch 的索引
            # topk_indices shape: [B, K]
            _, topk_indices = torch.topk(sim_to_anchor, k, dim=-1)

            # 构造 0/1 Mask
            mask = torch.zeros_like(sim_to_anchor)
            mask.scatter_(dim=-1, index=topk_indices, value=1.0) # shape: [B, T_seq]

        # ==========================================
        # 3. 对齐阶段 (仅计算 Mask 选中的区域)
        # ==========================================
        zs_norm = F.normalize(zs, dim=-1)
        zs_tilde_norm = F.normalize(zs_tilde, dim=-1)

        # 计算所有 Patch 的基础 Point-wise Cosine Loss
        patch_loss = - (zs_norm * zs_tilde_norm).sum(dim=-1) # [B, T_seq]

        # 施加 Mask：只有跟 CLS 相似度排前 25% 的 Patch 保留损失，其余 75% 强制归零，不产生任何梯度！
        masked_loss = patch_loss * mask

        # 求平均：注意这里不能除以 T_seq，必须只除以实际保留的 Token 数量 k
        # 否则 75% 的零值会把整体 Loss 的量级拉得极低，导致网络无法收敛
        loss = masked_loss.sum(dim=-1) / k

        return loss.mean()


@register_loss("avg_topk_cosine")
class AvgTopKCosineProjectionLoss(ProjectionLoss):
    def __init__(self, keep_ratio=0.25, **kwargs):
        """
        keep_ratio: 保留与“全局均值 (Average Token)”最相似的前 % 的 Token 进行对齐。
                    0.25 表示只对齐最相似的前 25%，抛弃剩下的 75%。
        """
        super().__init__()
        self.keep_ratio = keep_ratio
        # 加一个锁，防止每个 batch 都 print，导致日志爆炸
        self._debug_printed = False 

    def __call__(self, zs, zs_tilde, zs_tilde_original=None, **kwargs):
        self._check(zs, zs_tilde)

        B, T_seq, D = zs.shape

        # ==========================================
        # 1. 提取全局均值 (Average Token) 作为参考基准
        # ==========================================
        with torch.no_grad():
            zs_norm_target = F.normalize(zs, dim=-1) # Teacher 侧归一化

            # 🌟 核心区别：不再向外索要 cls_token，而是自己计算均值
            # 计算整张图的全局均值特征，并归一化为单位向量
            anchor = F.normalize(zs_norm_target.mean(dim=1, keepdim=True), dim=-1) # shape: [B, 1, D]

            if not self._debug_printed:
                print(f"[Debug] AvgTopKCosine successfully calculated Average Token as Anchor! Shape: {anchor.shape}")
                self._debug_printed = True

            # ==========================================
            # 2. 计算相似度并筛选 Top-25%
            # ==========================================
            # 计算每个 Teacher Patch 与 Average Token 的余弦相似度 [B, T_seq]
            sim_to_anchor = (zs_norm_target * anchor).sum(dim=-1)

            # 计算需要保留的 Patch 数量 K (例如 25%)
            k = int(T_seq * self.keep_ratio)
            k = max(1, min(k, T_seq)) # 兜底保护，防止 K 变成 0

            # 找出相似度最高的 Top-K 个 Patch 的索引
            # topk_indices shape: [B, K]
            _, topk_indices = torch.topk(sim_to_anchor, k, dim=-1, largest=True)

            # 构造 0/1 Mask
            mask = torch.zeros_like(sim_to_anchor)
            mask.scatter_(dim=-1, index=topk_indices, value=1.0) # shape: [B, T_seq]

        # ==========================================
        # 3. 对齐阶段 (仅计算 Mask 选中的区域)
        # ==========================================
        zs_norm = F.normalize(zs, dim=-1)
        zs_tilde_norm = F.normalize(zs_tilde, dim=-1)

        # 计算所有 Patch 的基础 Point-wise Cosine Loss
        patch_loss = - (zs_norm * zs_tilde_norm).sum(dim=-1) # [B, T_seq]

        # 施加 Mask：只有跟 Average Token 相似度排前 25% 的 Patch 保留损失，其余 75% 强制归零，不产生任何梯度！
        masked_loss = patch_loss * mask

        # 求平均：注意这里不能除以 T_seq，必须只除以实际保留的 Token 数量 k
        # 否则 75% 的零值会把整体 Loss 的量级拉得极低，导致网络无法收敛
        loss = masked_loss.sum(dim=-1) / k

        return loss.mean()