# Copyright (c) ModelScope Contributors. All rights reserved.
"""Record real single-turn trajectories for the tiny JSON replay regression."""
import json
import os
from dataclasses import asdict

from swift.dev.reward.reward import RewardRule
from swift.dev.utils.plugin import PluginRegistry


@PluginRegistry.register('reward', 'replay_choice')
class ReplayChoice(RewardRule):

    def __call__(self, trajectories, **kwargs):
        rewards = []
        with open(os.environ['REPLAY_TRACE'], 'a') as trace:
            for row in trajectories:
                text = self.completion(row).strip()
                record = {
                    key: row[key]
                    for key in ('input_ids', 'response_positions', 'response_token_ids', 'rollout_logps')
                }
                record.update(text=text, support=asdict(row['sampling_masks']))
                print(json.dumps(record, allow_nan=False), file=trace)
                rewards.append(float(text == '1'))
        return rewards
