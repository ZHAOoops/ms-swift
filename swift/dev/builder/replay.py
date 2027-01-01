# Copyright (c) ModelScope Contributors. All rights reserved.
from dataclasses import dataclass
from twinkle.data_format import SamplingParams


@dataclass(frozen=True)
class ReplayPolicy:
    """Run-level constraints, kept separate from Twinkle's per-row sampling overrides."""

    schema: str
    temperature: float
    top_k: int
    top_p: float


@dataclass(kw_only=True)
class SchemaSamplingParams(SamplingParams):
    """Keep the schema serializable until Twinkle builds the request on the sampler worker."""

    policy: ReplayPolicy

    def to_vllm(self, **kwargs):
        from vllm.sampling_params import StructuredOutputsParams

        # MultiTurnRollout uses dataclasses.replace with JSON fields from the row. A row
        # cannot provide a ReplayPolicy and must never replace the run's validation values.
        if not isinstance(self.policy, ReplayPolicy) or 'structured_outputs' in kwargs:
            raise ValueError('Cannot override the replay policy or structured_outputs.')
        params = super().to_vllm(structured_outputs=StructuredOutputsParams(json=self.policy.schema), **kwargs)
        for key in ('temperature', 'top_k', 'top_p'):
            if getattr(params, key) != getattr(self.policy, key):
                raise ValueError(f'Sampling replay requires the policy {key} on every request.')
        return params
