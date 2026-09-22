import os
import logging

import sys
import numpy as np
import torch


class Params:
    '''
    All hyperparameters / settings for a DIP-STER run.

    ``_DEFAULT`` (name -> default) is the single source of truth: it drives
    ``__init__``, ``to_dict()`` and ``from_dict()``, so the key list cannot
    drift between them. Defaults are applied unconditionally, so
    ``Params()`` is always a complete object (every field exists).

    Data-derived fields ``proj_size`` (data.shape[0]) and ``frames``
    (data.shape[2]) have no sensible default: they are filled from the tilt
    series when ``ts`` is provided, and ``from_dict`` asserts that a state
    dictionary contains them (there is no way to infer them later).
    '''

    _DEFAULT = {
        # -- Data parameters --------------------------------------------
        'proj_size': None,
        'frames': None,
        'noise_regularizer': 0.0001,
        'dev': 0,
        'seed': 0,

        # -- Model parameters -------------------------------------------
        'latent_dim': 4,
        'hidden_dim': 512,
        'style_size': 8,
        'depth': 2,
        'Nr': 1,
        'input_nch': 1,
        'output_nch': 1,
        'need_bias': False,
        'up_factor': 16,
        'upsample_mode': 'nearest',
        # 'none' (unbounded, default), 'relu', 'sigmoid' -> (0,1),
        # 'hardtanh' -> [0,1].
        'output_activation': 'none',

        # -- Training parameters -----------------------------------------
        'epochs': 20,
        'lr': 1e-3,
        'gamma': 0.5,
        'lr_patience': 10,
        'lr_threshold': 1e-6,
        'lr_cooldown': 1,
        'lr_min_lr': 1e-6,
        'batch_size': 1,
        'training_split': 0.8,
        'intval_eval': True,
        'intval_per_epoch': 8,
        'intval_duration': 64,
        'mapnet_freeze_epoch': None,
        'step_size': None,  # retro compatibility
        'max_steps': None,  # retro compatibility

        # -- Affine forward-model correction (per-frame 2x3 affine; off by
        #    default) -----------------------------------------------------
        'affine_start_epoch': None,    # step to switch the affine on; None => never
        'affine_lr': 1e-3,             # lr for the affine param group
        'affine_regularizer': 1.0,     # weight on identity_penalty()

        # -- torch.compile the CNN/MLP submodules -------------------------
        'compile_net': False,
        'compile_mode': 'default',

        # -- Testing / reporting parameters -------------------------------
        'wandb_local_dir': './wandb',
        'wandb_project': 'Default',
        'wandb_name': 'Default',
        'evaluate': True,
        'eval_vol': False,
        'save_period': 100,
        'hypertrain': False,
    }

    DATA_REQUIRED = ('proj_size', 'frames')

    def __init__(self, ts=None):
        for key, val in type(self)._DEFAULT.items():
            setattr(self, key, val)
        if ts is not None:
            # Sinogram.data shape is (x, depth, frames[, ch]).
            self.proj_size = int(ts.data.shape[0])
            self.frames = int(ts.data.shape[2])

    def set_env(self):
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        dev = self.dev if isinstance(self.dev, torch.device) else torch.device(self.dev)
        if dev.type == 'cuda':
            idx = dev.index if dev.index is not None else 0
            os.environ["CUDA_VISIBLE_DEVICES"] = str(idx)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)

    def to_dict(self):
        return {key: getattr(self, key) for key in type(self)._DEFAULT}

    def __str__(self):
        return "\n".join(f"{key} = {getattr(self, key)!r}" for key in type(self)._DEFAULT)

    @classmethod
    def from_dict(cls, state_dict):
        params = cls()                      # all defaults already applied
        for key, val in state_dict.items():
            if key in cls._DEFAULT:
                setattr(params, key, val)
            else:
                logging.warning("Params.from_dict: ignoring unknown key %r", key)
        missing = [key for key in cls.DATA_REQUIRED if getattr(params, key) is None]
        if missing:
            raise ValueError(
                f"Params.from_dict: missing required field(s) {missing}. "
                "They are derived from the tilt series and must be present "
                "in the saved state.")
        return params

    def log(self):
        # set up logging in jupyter notebook
        logging.basicConfig(level=logging.DEBUG, format='%(asctime)s %(message)s', datefmt='%m/%d/%Y %I:%M:%S %p', stream=sys.stdout)
        for key, val in self.to_dict().items():
            logging.info("%s: %s", key, val)
