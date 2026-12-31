# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    from .data import GRPOSample


@dataclass
class TokenConstraints:
    """Sparse legal-token sets in the padded HF completion frame, shared by all policy forwards."""
    batch: torch.Tensor
    column: torch.Tensor
    group: torch.Tensor
    tokens: torch.Tensor
    selected: torch.Tensor
    max_id: int
    has_unrestricted: bool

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
        offset = 0
        for row, sample in enumerate(samples):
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
        if not tokens:
            return None
        indices = [torch.tensor(x, dtype=torch.long, device=input_ids.device)
                   for x in (rows, columns, groups, tokens, selected)]
        return cls(*indices, max_id=max(tokens), has_unrestricted=len(rows) < offset)

    def apply(self, logits, logps=None, entropies=None, *, compute_entropy=False):
        """Normalize only legal logits. Mixed batches retain the existing scores at unrestricted positions."""
        if self.max_id >= logits.size(-1):
            raise ValueError('allowed_token_ids contains an ID outside the model vocabulary')
        if self.has_unrestricted and (logps is None or (compute_entropy and entropies is None)):
            raise ValueError('Missing scores for unrestricted tokens')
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
