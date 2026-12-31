# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Tuple

if TYPE_CHECKING:
    from swift.rl_core.data import GRPOSample


@dataclass
class TokenConstraints:
    """Sparse legal-token sets in the padded HF completion frame, shared by all policy forwards."""
    batch: torch.Tensor
    column: torch.Tensor
    group: torch.Tensor
    tokens: torch.Tensor
    selected: torch.Tensor
    max_id: int
    needs_full_scores: bool
    excluded: Optional[Tuple[torch.Tensor, ...]] = None
    vocab_size: Optional[int] = None

    @classmethod
    def from_rollout(cls, samples: List['GRPOSample'], input_ids: torch.Tensor,
                     completion_mask: torch.Tensor) -> Optional['TokenConstraints']:
        if len(samples) != completion_mask.size(0):
            raise ValueError('Expected one constraint list per sample')
        suffix = input_ids[:, -completion_mask.size(1):]
        if suffix.shape != completion_mask.shape:
            raise ValueError('Completion mask and response frame do not match')
        positions = completion_mask.nonzero().tolist()
        actual = suffix[completion_mask].tolist()
        rows, columns, groups, tokens, selected = [], [], [], [], []
        excluded_rows, excluded_cols, excluded_ids = [], [], []
        vocab_size = None
        offset = 0
        for row, sample in enumerate(samples):
            if any(0 in turn for turn in sample.response_loss_mask):
                raise ValueError('Token constraints do not support partial response_loss_mask')
            ids = sample.response_token_ids
            if ids and isinstance(ids[0], list):
                if len(ids) != 1:
                    raise ValueError('Token constraints require a single rollout turn')
                ids = ids[0]
            allowed = sample.rollout_infos.get('allowed_token_ids')
            if not ids or not isinstance(allowed, list) or len(allowed) != len(ids):
                raise ValueError(f'Sample {row} requires one allowed_token_ids entry per response token')
            for i, (token, choices) in enumerate(zip(ids, allowed)):
                if offset >= len(actual) or positions[offset][0] != row or actual[offset] != token:
                    raise ValueError(f'Sample {row} response token {i} does not match the training completion')
                column = positions[offset][1]
                offset += 1
                if choices is None:
                    continue
                if isinstance(choices, dict):
                    size = choices.get('vocab_size')
                    banned = choices.get('exclude')
                    if (set(choices) != {'vocab_size', 'exclude'} or type(size) is not int or size <= token
                            or vocab_size not in (None, size) or not isinstance(banned, list) or not banned
                            or any(type(t) is not int or not 0 <= t < min(size, 2**63)
                                   for t in banned) or len(set(banned)) != len(banned) or token in banned):
                        raise ValueError(f'Invalid exclusion at sample {row}, response token {i}')
                    vocab_size = size
                    excluded_rows.extend([row] * len(banned))
                    excluded_cols.extend([column] * len(banned))
                    excluded_ids.extend(banned)
                    continue
                if (not isinstance(choices, list) or not choices
                        or any(type(t) is not int or not 0 <= t < 2**63 for t in choices)
                        or len(set(choices)) != len(choices) or token not in choices):
                    raise ValueError(f'Invalid allowed_token_ids at sample {row}, response token {i}')
                selected.append(len(tokens) + choices.index(token))
                groups.extend([len(rows)] * len(choices))
                tokens.extend(choices)
                rows.append(row)
                columns.append(column)
        if offset != len(actual):
            raise ValueError('Completion contains extra tokens with no rollout constraints')
        if not tokens and not excluded_ids:
            return None
        indices = [
            torch.tensor(x, dtype=torch.long, device=input_ids.device)
            for x in (rows, columns, groups, tokens, selected)
        ]
        excluded = None
        if excluded_ids:
            excluded = tuple(
                torch.tensor(x, dtype=torch.long, device=input_ids.device)
                for x in (excluded_rows, excluded_cols, excluded_ids))
        return cls(
            *indices,
            max_id=max(tokens, default=-1),
            needs_full_scores=len(rows) < offset,
            excluded=excluded,
            vocab_size=vocab_size)

    def score(self, logits, input_ids, *, compute_entropy=False):
        """Score a disposable, temperature-scaled HF logits tensor in the completion frame."""
        from swift.rlhf_trainers.utils import selective_log_softmax

        logps = entropies = None
        if self.excluded is not None:
            if logits.size(-1) != self.vocab_size:
                raise ValueError('Exclusion vocab_size must match the model output vocabulary')
            logits[self.excluded] = -torch.inf
        if self.needs_full_scores:
            logps = selective_log_softmax(logits, input_ids)
            if compute_entropy:
                entropies = self.masked_entropy(logits)
        return self.apply(logits, logps, entropies, compute_entropy=compute_entropy)

    @staticmethod
    def masked_entropy(logits):
        # Excluded entries have log p = -inf. Set their contribution to zero before multiplication.
        result = []
        for row in logits:
            chunks = []
            for chunk in row.split(128):
                lp = chunk.float().log_softmax(-1)
                chunks.append(-(lp.exp() * lp.masked_fill(lp.isneginf(), 0)).sum(-1))
            result.append(torch.cat(chunks))
        return torch.stack(result)

    def apply(self, logits, logps=None, entropies=None, *, compute_entropy=False):
        """Normalize only legal logits. Mixed batches retain the existing scores at unrestricted positions."""
        if self.max_id >= logits.size(-1):
            raise ValueError('allowed_token_ids contains an ID outside the model vocabulary')
        if self.needs_full_scores and (logps is None or (compute_entropy and entropies is None)):
            raise ValueError('Missing scores for unrestricted tokens')
        if not self.tokens.numel():
            return logps, entropies
        # Index all legal entries at once, without copying a full vocabulary per constrained position.
        g = self.group
        scores = logits[self.batch[g], self.column[g], self.tokens].float()
        zeros = scores.new_zeros(self.batch.numel())
        maxima = zeros.scatter_reduce(0, g, scores.detach(), 'amax', include_self=False)
        shifted = scores - maxima[g]
        log_z = zeros.scatter_add(0, g, shifted.exp()).log()
        legal_logps = shifted - log_z[g]
        pos = (self.batch, self.column)
        base = scores.new_zeros(logits.shape[:2]) if logps is None else logps.float()
        result = base.index_put(pos, legal_logps[self.selected])
        if compute_entropy:
            entropy = -zeros.scatter_add(0, g, legal_logps.exp() * legal_logps)
            base = scores.new_zeros(logits.shape[:2]) if entropies is None else entropies.float()
            entropies = base.index_put(pos, entropy)
        return result, entropies
