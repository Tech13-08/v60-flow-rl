import gymnasium as gym

from .env import FlowBrewEnv

gym.register(id="V60Flow-v0", entry_point="v60_flow_rl.env:FlowBrewEnv")

__all__ = ["FlowBrewEnv"]


def main() -> None:
    print("v60-flow-rl: use gymnasium.make('V60Flow-v0') or v60_flow_rl.FlowBrewEnv")
