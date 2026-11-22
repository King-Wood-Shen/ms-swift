import hashlib
import re
import tempfile
import unittest
from pathlib import Path

import torch
from peft import LoraConfig
from safetensors.torch import save_file
from torch import nn

from swift.tuners.base import _peft_config_for_checkpoint_targets


class _SmallModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module()])
        self.model.layers[0].self_attn = nn.Module()
        self.model.layers[0].self_attn.q_proj = nn.Linear(1, 1, bias=False)


class TestPeftCheckpointTargets(unittest.TestCase):

    def _adapter(self, path, pattern, include_b=True):
        LoraConfig(r=1, lora_alpha=1, target_modules=pattern).save_pretrained(path)
        prefix = 'base_model.model.model.layers.0.self_attn.q_proj'
        weights = {f'{prefix}.lora_A.weight': torch.ones((1, 1))}
        if include_b:
            weights[f'{prefix}.lora_B.weight'] = torch.ones((1, 1))
        save_file(weights, str(path / 'adapter_model.safetensors'))

    def test_overmatching_regex_uses_checkpoint_leaf_without_editing_config(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            self._adapter(path, '^model.*')
            config_path = path / 'adapter_config.json'
            before = hashlib.sha256(config_path.read_bytes()).hexdigest()
            config = _peft_config_for_checkpoint_targets(_SmallModel(), str(path))
            self.assertIsNotNone(config)
            self.assertTrue(re.fullmatch(config.target_modules, 'model.layers.0.self_attn.q_proj'))
            self.assertFalse(re.fullmatch(config.target_modules, 'model'))
            self.assertEqual(hashlib.sha256(config_path.read_bytes()).hexdigest(), before)

    def test_precise_regex_keeps_peft_default_path(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            self._adapter(path, r'^model\.layers\.0\.self_attn\.q_proj$')
            self.assertIsNone(_peft_config_for_checkpoint_targets(_SmallModel(), str(path)))

    def test_incomplete_checkpoint_pair_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            self._adapter(path, '^model.*', include_b=False)
            with self.assertRaisesRegex(ValueError, 'incomplete A/B'):
                _peft_config_for_checkpoint_targets(_SmallModel(), str(path))


if __name__ == '__main__':
    unittest.main()
