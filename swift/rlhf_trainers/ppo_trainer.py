# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
import os
import torch
import trl
from contextlib import contextmanager
from packaging import version
from torch.utils.data import DataLoader
from transformers import PreTrainedModel
from transformers import Trainer as HfTrainer
from typing import Optional

from swift.trainers import SwiftMixin
from swift.utils import patch_getattr

if version.parse(trl.__version__) >= version.parse('0.26.0'):
    from trl.experimental.ppo import PPOTrainer as HFPPOTrainer
else:
    from trl import PPOTrainer as HFPPOTrainer

ppo_trainer_init = HFPPOTrainer.__init__
del HFPPOTrainer.__init__


class PPOTrainer(SwiftMixin, HFPPOTrainer):

    @staticmethod
    @contextmanager
    def _patch_dataloader(collate_fn):
        __init__ = DataLoader.__init__

        def __new_init__(self, *args, **kwargs):
            kwargs['collate_fn'] = collate_fn
            __init__(self, *args, **kwargs)

        DataLoader.__init__ = __new_init__
        try:
            yield
        finally:
            DataLoader.__init__ = __init__

    def __init__(self, model: PreTrainedModel, ref_model: PreTrainedModel, *_args, **kwargs):
        super().__init__(model, *_args, **{k: v for k, v in kwargs.items() if k not in {'reward_model', 'value_model'}})
        kwargs['data_collator'] = self.data_collator
        with self._patch_dataloader(kwargs['data_collator']):
            new_kwargs = {
                k: v
                for k, v in kwargs.items() if k in [
                    'train_dataset',
                    'data_collator',
                    'reward_model',
                    'value_model',
                    'eval_dataset',
                    'callbacks',
                ]
            }
            parameters = inspect.signature(ppo_trainer_init).parameters
            if 'config' in parameters:
                new_kwargs['config'] = kwargs['args']
            else:
                new_kwargs['args'] = kwargs['args']
            if 'processing_class' in parameters:
                new_kwargs['processing_class'] = self.tokenizer
            else:
                new_kwargs['tokenizer'] = self.tokenizer
            ppo_trainer_init(self, model=model, ref_model=ref_model, **new_kwargs)
        unwrap_model = self.accelerator.unwrap_model(self.model)
        patch_getattr(unwrap_model.__class__, 'policy')

    def create_loss_and_eval_metric(self, args):
        return {}

    def train(self, resume_from_checkpoint=None, **kwargs):
        if kwargs:
            raise TypeError(f'Unsupported PPO train arguments: {sorted(kwargs)}')
        if resume_from_checkpoint and self.args.resume_only_model:
            raise ValueError('PPO complete resume cannot use resume_only_model')
        return super().train(resume_from_checkpoint=resume_from_checkpoint)

    def _value_checkpoint_state(self):
        value_model = self.accelerator.unwrap_model(self.model).value_model
        parameters = dict(value_model.named_parameters())
        state = value_model.state_dict()
        # Frozen base weights are reconstructed from the bound reward model.
        # Persist every trainable value weight and persistent buffer.
        names = {name for name, parameter in parameters.items() if parameter.requires_grad}
        names.update(name for name in state if name not in parameters)
        return {
            'format_version': 1,
            'trainable_names': sorted(name for name, p in parameters.items() if p.requires_grad),
            'state': {
                name: state[name].detach().cpu().clone()
                for name in sorted(names)
            },
        }

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        path = os.path.join(resume_from_checkpoint, 'ppo_value_model.pt')
        if not os.path.isfile(path):
            raise ValueError('PPO checkpoint is incomplete: missing ppo_value_model.pt')
        saved = torch.load(path, map_location='cpu', weights_only=True)
        current = self._value_checkpoint_state()
        if (saved.get('format_version') != 1 or saved.get('trainable_names') != current['trainable_names']
                or set(saved.get('state', {})) != set(current['state'])):
            raise ValueError('PPO value-model checkpoint does not match the trainable model')
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        value_state = unwrapped_model.value_model.state_dict()
        for name, value in saved['state'].items():
            target = value_state[name]
            if value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError(f'PPO value-model state shape/dtype mismatch: {name}')
        # Use the existing HF policy loader, not the policy/value wrapper.
        HfTrainer._load_from_checkpoint(self, resume_from_checkpoint, model=unwrapped_model.policy)
        with torch.no_grad():
            for name, value in saved['state'].items():
                value_state[name].copy_(value.to(device=value_state[name].device))

    def _save_checkpoint(self, *args, **kwargs):
        kwargs.pop('metrics', None)

        backup_model = self.model
        try:
            # Unwrap model if needed
            self.model = self.accelerator.unwrap_model(self.model)
            result = super()._save_checkpoint(*args, **kwargs)
            if self.args.should_save and not self.args.save_only_model:
                output_dir = self.state.last_model_checkpoint
                path = os.path.join(output_dir, 'ppo_value_model.pt')
                torch.save(self._value_checkpoint_state(), path + '.tmp')
                os.replace(path + '.tmp', path)
            return result
        finally:
            self.model = backup_model

    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        # https://github.com/huggingface/trl/issues/2122
        backup_model = self.model

        # Unwrap model if needed to access the policy
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        self.model = unwrapped_model.policy  # save only the policy

        try:
            HfTrainer.save_model(self, output_dir, _internal_call)
        finally:
            self.model = backup_model

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        if self.is_deepspeed_enabled:
            state_dict = {
                name.removeprefix('policy.'): param
                for name, param in state_dict.items() if name.startswith('policy.')
            }

        super()._save(output_dir, state_dict)

    def _prepare_gradient_checkpointing(self, model):
        # Be consistent with TRL
        # models = list(set([self.model.policy, self.model.value_model]))
        # for model in models:
        #     SwiftMixin._prepare_gradient_checkpointing(self, model)
        pass

    def generate_completions(self, *args, **kwargs):
        if self.eval_dataset is None:
            return
        return super().generate_completions(*args, **kwargs)
