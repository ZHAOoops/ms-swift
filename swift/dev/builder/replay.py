# Copyright (c) ModelScope Contributors. All rights reserved.
from dataclasses import dataclass
from twinkle.data_format import SamplingParams
from typing import Optional


@dataclass
class SchemaSamplingParams(SamplingParams):
    """Keep the schema serializable until Twinkle builds the request on the sampler worker."""

    replay_json_schema: Optional[str] = None
    policy_temperature: float = 1.0

    def to_vllm(self, **kwargs):
        from vllm.sampling_params import StructuredOutputsParams

        if 'structured_outputs' in kwargs or self.replay_json_schema is None:
            raise ValueError('Expected a single replay_json_schema for structured_outputs.')
        params = super().to_vllm(structured_outputs=StructuredOutputsParams(json=self.replay_json_schema), **kwargs)
        # MultiTurnRollout can override sampling fields per row. Training uses the run's temperature.
        if params.temperature != self.policy_temperature:
            raise ValueError('Sampling replay requires the policy temperature on every request.')
        if params.top_k < 1:
            raise ValueError('Sampling replay requires positive top_k on every request.')
        return params
