import gymnasium as gym
from gymnasium.spaces import Box, Dict, Discrete
import numpy as np
from blackscholes import BlackScholesCall
from geo_brownian_motion import gbm_fast


class HedgingEnv(gym.Env):

    def __init__(self,
        strike_price = 240,
        init_price = 234,
        growth_rate = 0.6547,
        volitility = 33/100,
        days_to_expiry = 62,
        ir = 4.06 / 100, # current risk free interest rates
        dividend_yield = 0,
        multiplier = 100, # options contract multiplier
        step_size = 0.5, # days/step for GBM simulator
        num_calls = 2, # number of calls we are selling
        hedge_freq = 1 # how many steps per re-hedge
        ):
        super().__init__()
        # Storing initial variables
        self.strike_price = strike_price
        self.init_price = init_price
        self.growth_rate = growth_rate
        self.volitility = volitility
        self.days_to_expiry = days_to_expiry
        self.ir = ir
        self.dividend_yield = dividend_yield
        self.multiplier = multiplier
        self.step_size = step_size
        self.num_calls = num_calls
        self.hedge_freq = hedge_freq

        # Initial calculations
        self.current_price = init_price
        self.call = BlackScholesCall(self.current_price, self.strike_price, self.days_to_expiry / 252,  self.ir, self.volitility, self.dividend_yield)
        self.account = self.call.price() * multiplier * num_calls # liquid money
        self.num_shares = 0
        self.time_range, self.traj = gbm_fast(init_price,  growth_rate, volitility, step_size, days_to_expiry)
        self.t = 0

        self.action_space = Box(0, np.inf)
        self.observation_space = Dict({
            "current holding": Box(-np.inf, np.inf),
            "delta": Box(0, 1),
            "gamma": Box(-np.inf, np.inf),
            "time_to_expiry": Box(0, days_to_expiry) 
        }
        )

    def step(self, action) -> tuple:
        """
        Args:
            action: stock to hold
        
        Returns:
            observations, reward, terminated truncated, info
        """
        self.current_price = self.traj[self.t]
        self.call = BlackScholesCall(self.current_price, self.strike_price, self.days_to_expiry / 252,  self.ir, self.volitility, self.dividend_yield)
        self.account -= (action - self.num_shares) * self.current_price
        self.account *= np.exp(self.ir * self.step_size * self.hedge_freq/252)
        self.num_shares = action
        self.days_to_expiry -= self.hedge_freq * self.step_size

    def reset(self, *, seed = None, options = None):
        """
        returns (obs, info)
        """
        super().reset(seed=seed, options=options)
        return (1, 2)

    def render(self):
        return super().render()

    def close(self):
        return super().close()