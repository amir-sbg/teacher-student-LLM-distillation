from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def distillation_schedule(
    step: int,
    total_steps: int,
    *,
    start_alpha: float = 0.45,
    end_alpha: float = 0.75,
    start_temperature: float = 3.0,
    end_temperature: float = 2.0,
    warmup_steps: int = 0,
) -> dict[str, float]:
    if total_steps < 1:
        raise ValueError("total_steps must be at least 1")
    if step < 0:
        raise ValueError("step must be non-negative")
    if not 0 <= warmup_steps < total_steps:
        raise ValueError("warmup_steps must be within the training schedule")
    if not math.isfinite(start_alpha) or not math.isfinite(end_alpha) or not 0 <= start_alpha <= 1 or not 0 <= end_alpha <= 1:
        raise ValueError("alpha values must be between 0 and 1")
    if not math.isfinite(start_temperature) or not math.isfinite(end_temperature) or start_temperature <= 0 or end_temperature <= 0:
        raise ValueError("temperature values must be positive")

    clipped_step = min(step, total_steps - 1)
    if clipped_step < warmup_steps:
        progress = 0.0
    else:
        denominator = max(total_steps - warmup_steps - 1, 1)
        progress = min((clipped_step - warmup_steps) / denominator, 1.0)
    return {
        "alpha": _lerp(start_alpha, end_alpha, progress),
        "temperature": _lerp(start_temperature, end_temperature, progress),
    }


def masked_mean(values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if mask is None:
        return values.mean()
    if mask.shape != values.shape:
        raise ValueError("mask must have the same shape as values")
    weights = mask.to(dtype=values.dtype)
    if not torch.isfinite(weights).all() or torch.any(weights < 0):
        raise ValueError("mask weights must be finite and non-negative")
    denominator = weights.sum().clamp_min(torch.finfo(values.dtype).eps)
    return (values * weights).sum() / denominator


def temperature_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have the same shape")
    if student_logits.ndim != 3:
        raise ValueError("logits must have shape (batch, sequence, vocab)")

    scaled_student = student_logits / temperature
    scaled_teacher = teacher_logits / temperature
    token_kl = F.kl_div(
        F.log_softmax(scaled_student, dim=-1),
        F.softmax(scaled_teacher, dim=-1),
        reduction="none",
    ).sum(dim=-1)
    return masked_mean(token_kl, mask) * temperature**2


def reverse_temperature_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute KL(student || teacher) to expose mode-seeking behavior."""

    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if student_logits.shape != teacher_logits.shape or student_logits.ndim != 3:
        raise ValueError("student and teacher logits must share (batch, sequence, vocab)")
    student_log = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_log = F.log_softmax(teacher_logits / temperature, dim=-1)
    student_probabilities = student_log.exp()
    token_kl = (student_probabilities * (student_log - teacher_log)).sum(dim=-1)
    return masked_mean(token_kl, mask) * temperature**2


def standardized_logit_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
    mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Match token distributions after removing per-token logit scale and offset."""

    if eps <= 0:
        raise ValueError("eps must be positive")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have the same shape")
    if student_logits.ndim != 3:
        raise ValueError("logits must have shape (batch, sequence, vocab)")

    def standardize(logits: torch.Tensor) -> torch.Tensor:
        centered = logits - logits.mean(dim=-1, keepdim=True)
        scale = centered.square().mean(dim=-1, keepdim=True).add(eps).sqrt()
        return centered / scale

    return temperature_kl_loss(
        standardize(student_logits),
        standardize(teacher_logits),
        temperature=temperature,
        mask=mask,
    )


def temperature_js_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have the same shape")
    if student_logits.ndim != 3:
        raise ValueError("logits must have shape (batch, sequence, vocab)")

    student_probabilities = F.softmax(student_logits / temperature, dim=-1)
    teacher_probabilities = F.softmax(teacher_logits / temperature, dim=-1)
    mixture = 0.5 * (student_probabilities + teacher_probabilities)

    student_log = torch.log(student_probabilities.clamp_min(1e-12))
    teacher_log = torch.log(teacher_probabilities.clamp_min(1e-12))
    mixture_log = torch.log(mixture.clamp_min(1e-12))
    token_js = 0.5 * (
        teacher_probabilities * (teacher_log - mixture_log)
    ).sum(dim=-1) + 0.5 * (
        student_probabilities * (student_log - mixture_log)
    ).sum(dim=-1)
    return masked_mean(token_js, mask) * temperature**2


def soft_target_entropy(
    logits: torch.Tensor,
    temperature: float = 1.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if logits.ndim != 3:
        raise ValueError("logits must have shape (batch, sequence, vocab)")

    probabilities = F.softmax(logits / temperature, dim=-1)
    token_entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum(dim=-1)
    return masked_mean(token_entropy, mask)


def teacher_token_confidence(
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if teacher_logits.ndim != 3:
        raise ValueError("teacher_logits must have shape (batch, sequence, vocab)")
    if teacher_logits.shape[-1] < 2:
        raise ValueError("teacher vocabulary must contain at least two tokens")

    probabilities = F.softmax(teacher_logits / temperature, dim=-1)
    entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum(dim=-1)
    maximum_entropy = teacher_logits.new_tensor(float(teacher_logits.shape[-1])).log()
    return (1.0 - entropy / maximum_entropy).clamp(0.0, 1.0)


def teacher_adaptive_temperature(
    teacher_logits: torch.Tensor,
    min_temperature: float = 1.0,
    max_temperature: float = 4.0,
    confidence_power: float = 1.0,
) -> torch.Tensor:
    if min_temperature <= 0 or max_temperature <= 0:
        raise ValueError("temperatures must be positive")
    if min_temperature > max_temperature:
        raise ValueError("min_temperature must not exceed max_temperature")
    if confidence_power <= 0:
        raise ValueError("confidence_power must be positive")

    confidence = teacher_token_confidence(teacher_logits).pow(confidence_power)
    return min_temperature + (max_temperature - min_temperature) * confidence


def adaptive_temperature_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    min_temperature: float = 1.0,
    max_temperature: float = 4.0,
    confidence_power: float = 1.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have the same shape")
    if student_logits.ndim != 3:
        raise ValueError("logits must have shape (batch, sequence, vocab)")

    temperatures = teacher_adaptive_temperature(
        teacher_logits,
        min_temperature=min_temperature,
        max_temperature=max_temperature,
        confidence_power=confidence_power,
    ).detach()
    scaled_student = student_logits / temperatures.unsqueeze(-1)
    scaled_teacher = teacher_logits / temperatures.unsqueeze(-1)
    token_kl = F.kl_div(
        F.log_softmax(scaled_student, dim=-1),
        F.softmax(scaled_teacher, dim=-1),
        reduction="none",
    ).sum(dim=-1)
    return masked_mean(token_kl * temperatures.square(), mask)


def teacher_top2_margin(
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if teacher_logits.ndim != 3 or teacher_logits.shape[-1] < 2:
        raise ValueError("teacher_logits must include at least two vocabulary entries")
    top_two = F.softmax(teacher_logits / temperature, dim=-1).topk(2, dim=-1).values
    return top_two[..., 0] - top_two[..., 1]


def margin_weighted_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
    mask: torch.Tensor | None = None,
    minimum_weight: float = 0.05,
) -> torch.Tensor:
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have the same shape")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not 0.0 <= minimum_weight <= 1.0:
        raise ValueError("minimum_weight must be between 0 and 1")

    teacher_probabilities = F.softmax(teacher_logits / temperature, dim=-1)
    token_kl = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=-1),
        teacher_probabilities,
        reduction="none",
    ).sum(dim=-1)
    weights = teacher_top2_margin(teacher_logits, temperature).clamp_min(minimum_weight)
    if mask is not None:
        if mask.shape != token_kl.shape:
            raise ValueError("mask must have the same batch and sequence shape as logits")
        weights = weights * mask.to(weights.dtype)
    return (token_kl * weights).sum() / weights.sum().clamp_min(1e-12) * temperature**2


def confidence_weighted_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
    mask: torch.Tensor | None = None,
    confidence_power: float = 1.0,
    minimum_weight: float = 0.05,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if confidence_power < 0:
        raise ValueError("confidence_power must not be negative")
    if not 0.0 <= minimum_weight <= 1.0:
        raise ValueError("minimum_weight must be between 0 and 1")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have the same shape")
    if student_logits.ndim != 3:
        raise ValueError("logits must have shape (batch, sequence, vocab)")

    teacher_probabilities = F.softmax(teacher_logits / temperature, dim=-1)
    token_kl = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=-1),
        teacher_probabilities,
        reduction="none",
    ).sum(dim=-1)
    confidence = teacher_token_confidence(teacher_logits, temperature=temperature)
    weights = confidence.pow(confidence_power).clamp_min(minimum_weight)
    if mask is not None:
        if mask.shape != token_kl.shape:
            raise ValueError("mask must have the same batch and sequence shape as logits")
        weights = weights * mask.to(dtype=weights.dtype)
    denominator = weights.sum().clamp_min(torch.finfo(weights.dtype).eps)
    return (token_kl * weights).sum() / denominator * temperature**2


def top1_agreement(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have the same shape")
    if student_logits.ndim != 3:
        raise ValueError("logits must have shape (batch, sequence, vocab)")

    agreement = student_logits.argmax(dim=-1).eq(teacher_logits.argmax(dim=-1)).float()
    return masked_mean(agreement, mask)


def teacher_rank_metrics(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    k: int = 5,
    mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have the same shape")
    if student_logits.ndim != 3:
        raise ValueError("logits must have shape (batch, sequence, vocab)")
    if k < 1:
        raise ValueError("k must be positive")

    teacher_choice = teacher_logits.argmax(dim=-1, keepdim=True)
    teacher_choice_score = torch.gather(student_logits, dim=-1, index=teacher_choice)
    ranks = 1 + (student_logits > teacher_choice_score).sum(dim=-1)
    effective_k = min(k, student_logits.shape[-1])
    return {
        "top1_agreement": masked_mean(ranks.eq(1).float(), mask),
        "topk_agreement": masked_mean(ranks.le(effective_k).float(), mask),
        "mean_reciprocal_rank": masked_mean(ranks.float().reciprocal(), mask),
        "mean_teacher_token_rank": masked_mean(ranks.float(), mask),
    }


def teacher_mass_captured_at_k(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    k: int = 5,
    temperature: float = 1.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Measure teacher probability mass retained by the student's top-k set."""

    if student_logits.shape != teacher_logits.shape or student_logits.ndim != 3:
        raise ValueError("student and teacher logits must share (batch, sequence, vocab)")
    if k < 1 or temperature <= 0:
        raise ValueError("k and temperature must be positive")
    effective_k = min(k, student_logits.shape[-1])
    student_topk = student_logits.topk(effective_k, dim=-1).indices
    teacher_probabilities = F.softmax(teacher_logits / temperature, dim=-1)
    captured = torch.gather(teacher_probabilities, dim=-1, index=student_topk).sum(dim=-1)
    return masked_mean(captured, mask)


def linear_cka_similarity(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    if student_hidden.ndim != 3 or teacher_hidden.ndim != 3:
        raise ValueError("hidden states must have shape (batch, sequence, features)")
    if student_hidden.shape[:2] != teacher_hidden.shape[:2]:
        raise ValueError("student and teacher hidden states must share batch and sequence dimensions")
    if eps <= 0:
        raise ValueError("eps must be positive")

    student = student_hidden.reshape(-1, student_hidden.shape[-1])
    teacher = teacher_hidden.reshape(-1, teacher_hidden.shape[-1])
    if mask is not None:
        if mask.shape != student_hidden.shape[:2]:
            raise ValueError("mask must have the same batch and sequence shape as hidden states")
        active = mask.reshape(-1).bool()
        student = student[active]
        teacher = teacher[active]
    if student.shape[0] < 2:
        raise ValueError("CKA requires at least two active token representations")

    student = student - student.mean(dim=0, keepdim=True)
    teacher = teacher - teacher.mean(dim=0, keepdim=True)
    cross_covariance = student.transpose(0, 1) @ teacher
    student_covariance = student.transpose(0, 1) @ student
    teacher_covariance = teacher.transpose(0, 1) @ teacher
    numerator = cross_covariance.square().sum()
    denominator = torch.sqrt(
        student_covariance.square().sum() * teacher_covariance.square().sum()
    ).clamp_min(eps)
    return (numerator / denominator).clamp(0.0, 1.0)


def representation_alignment_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    return 1.0 - linear_cka_similarity(student_hidden, teacher_hidden, mask=mask)


def relational_similarity_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Match pairwise cosine geometry without requiring equal hidden widths."""

    if student_hidden.ndim != 3 or teacher_hidden.ndim != 3:
        raise ValueError("hidden states must have shape (batch, sequence, features)")
    if student_hidden.shape[:2] != teacher_hidden.shape[:2]:
        raise ValueError("student and teacher hidden states must share batch and sequence dimensions")
    if eps <= 0:
        raise ValueError("eps must be positive")

    student = student_hidden.reshape(-1, student_hidden.shape[-1])
    teacher = teacher_hidden.reshape(-1, teacher_hidden.shape[-1])
    if mask is not None:
        if mask.shape != student_hidden.shape[:2]:
            raise ValueError("mask must have the same batch and sequence shape as hidden states")
        active = mask.reshape(-1).bool()
        student = student[active]
        teacher = teacher[active]
    if student.shape[0] < 2:
        raise ValueError("relational alignment requires at least two active token representations")

    student = F.normalize(student, dim=-1, eps=eps)
    teacher = F.normalize(teacher, dim=-1, eps=eps)
    student_relations = student @ student.transpose(0, 1)
    teacher_relations = teacher @ teacher.transpose(0, 1)
    off_diagonal = ~torch.eye(
        student_relations.shape[0],
        dtype=torch.bool,
        device=student_relations.device,
    )
    return F.mse_loss(student_relations[off_diagonal], teacher_relations[off_diagonal])


def topk_temperature_kl_loss(
    student_logits: torch.Tensor,
    teacher_topk_indices: torch.Tensor,
    teacher_topk_logits: torch.Tensor,
    temperature: float = 2.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive")
    if student_logits.ndim != 3:
        raise ValueError("student_logits must have shape (batch, sequence, vocab)")
    if teacher_topk_indices.shape != teacher_topk_logits.shape:
        raise ValueError("teacher top-k indices and logits must have the same shape")
    if teacher_topk_indices.ndim != 3:
        raise ValueError("teacher top-k tensors must have shape (batch, sequence, top_k)")
    if teacher_topk_indices.shape[:2] != student_logits.shape[:2]:
        raise ValueError("teacher top-k tensors must match the student batch and sequence shape")
    if teacher_topk_indices.numel() == 0:
        raise ValueError("teacher top-k tensors must not be empty")
    if not torch.isfinite(student_logits).all() or not torch.isfinite(teacher_topk_logits).all():
        raise ValueError("student and teacher top-k logits must be finite")
    if teacher_topk_indices.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("teacher top-k token ids must be integers")
    if teacher_topk_indices.min().item() < 0 or teacher_topk_indices.max().item() >= student_logits.shape[-1]:
        raise ValueError("teacher_topk_indices contain ids outside the student vocabulary")
    sorted_ids = teacher_topk_indices.sort(dim=-1).values
    if torch.any(sorted_ids[..., 1:] == sorted_ids[..., :-1]):
        raise ValueError("teacher top-k token ids must be distinct at each position")

    student_log_probabilities = F.log_softmax(student_logits / temperature, dim=-1)
    gathered_student_log = torch.gather(
        student_log_probabilities,
        dim=-1,
        index=teacher_topk_indices.long(),
    )
    teacher_distribution = F.softmax(teacher_topk_logits / temperature, dim=-1)
    teacher_log_distribution = torch.log(teacher_distribution.clamp_min(1e-12))
    token_kl = (teacher_distribution * (teacher_log_distribution - gathered_student_log)).sum(dim=-1)
    return masked_mean(token_kl, mask) * temperature**2


def hard_ce_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    if student_logits.ndim != 3:
        raise ValueError("student_logits must have shape (batch, sequence, vocab)")
    if labels.shape != student_logits.shape[:2]:
        raise ValueError("labels must have shape (batch, sequence)")
    if not torch.any(labels != ignore_index):
        return student_logits.sum() * 0.0
    return F.cross_entropy(
        student_logits.reshape(-1, student_logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=ignore_index,
    )


def blended_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.7,
    temperature: float = 2.0,
    mask: torch.Tensor | None = None,
    ignore_index: int = -100,
) -> dict[str, torch.Tensor]:
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    if mask is None:
        mask = labels.ne(ignore_index)

    kl = temperature_kl_loss(
        student_logits,
        teacher_logits,
        temperature=temperature,
        mask=mask,
    )
    ce = hard_ce_loss(student_logits, labels, ignore_index=ignore_index)
    loss = alpha * kl + (1.0 - alpha) * ce
    return {
        "loss": loss,
        "kl_loss": kl,
        "ce_loss": ce,
    }


def blended_standardized_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.7,
    temperature: float = 2.0,
    mask: torch.Tensor | None = None,
    ignore_index: int = -100,
) -> dict[str, torch.Tensor]:
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    if mask is None:
        mask = labels.ne(ignore_index)

    kl = standardized_logit_kl_loss(
        student_logits,
        teacher_logits,
        temperature=temperature,
        mask=mask,
    )
    ce = hard_ce_loss(student_logits, labels, ignore_index=ignore_index)
    return {
        "loss": alpha * kl + (1.0 - alpha) * ce,
        "kl_loss": kl,
        "ce_loss": ce,
    }


def blended_confidence_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.7,
    temperature: float = 2.0,
    mask: torch.Tensor | None = None,
    confidence_power: float = 1.0,
    minimum_weight: float = 0.05,
    ignore_index: int = -100,
) -> dict[str, torch.Tensor]:
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    if mask is None:
        mask = labels.ne(ignore_index)

    kl = confidence_weighted_kl_loss(
        student_logits,
        teacher_logits,
        temperature=temperature,
        mask=mask,
        confidence_power=confidence_power,
        minimum_weight=minimum_weight,
    )
    ce = hard_ce_loss(student_logits, labels, ignore_index=ignore_index)
    return {
        "loss": alpha * kl + (1.0 - alpha) * ce,
        "kl_loss": kl,
        "ce_loss": ce,
    }


def blended_adaptive_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.7,
    min_temperature: float = 1.0,
    max_temperature: float = 4.0,
    confidence_power: float = 1.0,
    mask: torch.Tensor | None = None,
    ignore_index: int = -100,
) -> dict[str, torch.Tensor]:
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    if mask is None:
        mask = labels.ne(ignore_index)

    kl = adaptive_temperature_kl_loss(
        student_logits,
        teacher_logits,
        min_temperature=min_temperature,
        max_temperature=max_temperature,
        confidence_power=confidence_power,
        mask=mask,
    )
    ce = hard_ce_loss(student_logits, labels, ignore_index=ignore_index)
    return {
        "loss": alpha * kl + (1.0 - alpha) * ce,
        "kl_loss": kl,
        "ce_loss": ce,
    }


def blended_js_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.7,
    temperature: float = 2.0,
    mask: torch.Tensor | None = None,
    ignore_index: int = -100,
) -> dict[str, torch.Tensor]:
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    if mask is None:
        mask = labels.ne(ignore_index)

    js = temperature_js_loss(
        student_logits,
        teacher_logits,
        temperature=temperature,
        mask=mask,
    )
    ce = hard_ce_loss(student_logits, labels, ignore_index=ignore_index)
    return {
        "loss": alpha * js + (1.0 - alpha) * ce,
        "js_loss": js,
        "ce_loss": ce,
    }


def blended_topk_distillation_loss(
    student_logits: torch.Tensor,
    teacher_topk_indices: torch.Tensor,
    teacher_topk_logits: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.7,
    temperature: float = 2.0,
    mask: torch.Tensor | None = None,
    ignore_index: int = -100,
) -> dict[str, torch.Tensor]:
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    if mask is None:
        mask = labels.ne(ignore_index)

    kl = topk_temperature_kl_loss(
        student_logits,
        teacher_topk_indices,
        teacher_topk_logits,
        temperature=temperature,
        mask=mask,
    )
    ce = hard_ce_loss(student_logits, labels, ignore_index=ignore_index)
    return {
        "loss": alpha * kl + (1.0 - alpha) * ce,
        "kl_loss": kl,
        "ce_loss": ce,
    }


def _lerp(start: float, end: float, weight: float) -> float:
    return float(start + (end - start) * weight)
