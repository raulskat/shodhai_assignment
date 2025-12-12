"""
Thin wrapper for training an offline RL policy with d3rlpy.
"""

from typing import Dict

from d3rlpy.algos import DiscreteCQLConfig


def train_cql(dataset, n_steps: int = 20000, device: str = "cpu") -> Dict:
    """
    Train a Conservative Q-Learning agent on the provided MDPDataset.
    Returns the fitted agent; downstream code can compute custom policy
    value estimates based on business-specific rewards.
    """
    config = DiscreteCQLConfig(batch_size=256, gamma=0.99, learning_rate=1e-3)
    cql = config.create(device=device)
    cql.fit(dataset, n_steps=n_steps)
    return {"agent": cql}

