# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from pathlib import Path
from safetensors.torch import load_file
from typing import TYPE_CHECKING

from .base import PeftTuner

if TYPE_CHECKING:
    from swift.arguments import SftArguments


class DummyTuner(PeftTuner):

    @staticmethod
    def prepare_model(args: 'SftArguments', model: torch.nn.Module) -> torch.nn.Module:
        return model

    @staticmethod
    def from_pretrained(model: torch.nn.Module, model_id: str, **kwargs) -> torch.nn.Module:
        is_trainable = kwargs.pop('is_trainable', False)
        if kwargs:
            raise TypeError(f'Unsupported DummyTuner load arguments: {sorted(kwargs)}')
        weights = Path(model_id) / 'model.safetensors'
        if not weights.is_file():
            raise FileNotFoundError(f'DummyTuner full-model weights not found: {weights}')
        state = load_file(str(weights), device='cpu')
        # save_pretrained omits a shared output head; restore its alias before strict loading.
        if 'lm_head.weight' not in state and 'model.embed_tokens.weight' in state:
            tied = model.get_output_embeddings().weight is model.get_input_embeddings().weight
            if not (model.config.tie_word_embeddings and tied):
                raise RuntimeError('DummyTuner checkpoint omits an untied output head')
            state['lm_head.weight'] = state['model.embed_tokens.weight']
        model.load_state_dict(state, strict=True)
        model.requires_grad_(bool(is_trainable))
        return model
