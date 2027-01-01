# Copyright (c) ModelScope Contributors. All rights reserved.
"""Build a local random Llama with one byte per ordinary token."""
import json
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast


def prepare():
    torch.manual_seed(42)
    alphabet = ['<pad>', '<s>', '</s>'] + sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = Tokenizer(models.BPE({word: i for i, word in enumerate(alphabet)}, []))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token='<pad>', bos_token='<s>', eos_token='</s>')
    tokenizer.chat_template = ("{% for m in messages %}{{m['role'] + ': ' + m['content'] + '\\n'}}{% endfor %}"
                               "{% if add_generation_prompt %}{{'assistant: '}}{% endif %}")
    tokenizer.save_pretrained('tiny')
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2)
    LlamaForCausalLM(config).half().save_pretrained('tiny')
    with open('prompts.jsonl', 'x') as prompts:
        row = {'messages': [{'role': 'user', 'content': 'Pick 1 or 2.'}]}
        print(json.dumps(row), file=prompts)


if __name__ == '__main__':
    prepare()
