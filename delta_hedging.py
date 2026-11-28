from geo_brownian_motion import gbm
from blackscholes import BlackScholesCall
import numpy as np
import matplotlib.pyplot as plt

def hedge(num_contracts, delta, multiplier=100):
    """
    Number of shares to hold to delta hedge a short call position.

    Parameters
    ----------
    num_contracts : int
        Number of call contracts sold.
    delta : float
        Delta of one call (between 0 and 1).
    multiplier : int
        Shares per contract (100 for US equity options).

    Returns
    -------
    float
        Shares of stock to hold long.
    """
    return delta * multiplier * num_contracts

# Running a delta hedging example case for a short european call on NVIDA
def sim_delta_hedge(
    strike_price = 240,
    init_price = 234,
    growth_rate = 0.6547,
    volitility = 33/100,
    num_days = 62,
    ir = 4.06 / 100, # current risk free interest rates
    dividend_yield = 0,
    multiplier = 100, # options contract multiplier
    step_size = 0.5, # days/step for GBM simulator
    num_calls = 2 # number of calls we are selling
    ):
    call = BlackScholesCall(init_price, strike_price, num_days / 252,  ir, volitility, dividend_yield)
    num_shares = 0
    current_price = init_price
    account = call.price() * multiplier * num_calls
    t, traj = gbm(init_price,  growth_rate, volitility, step_size, num_days)
    hedge_freq = 1 # How many steps per hedge

    for i in range(0, len(traj)-1, hedge_freq):
        current_price = traj[i]
        call = BlackScholesCall(current_price, strike_price, num_days / 252,  ir, volitility, dividend_yield)
        target_shares = hedge(num_calls, call.delta(), multiplier)
        account -= (target_shares - num_shares) * current_price
        account *= np.exp(ir * step_size * hedge_freq/252)
        num_shares += target_shares - num_shares
        num_days -= hedge_freq * step_size

    # Excercise option
    account -= max((traj[-1] - strike_price) * multiplier * num_calls, 0)
    # Liquidate stock holdings
    account += traj[-1] * num_shares
    num_shares = 0
    return t, traj, account

if __name__ == "__main__":
    _, _, account = sim_delta_hedge()
    print(f"After delta hedging you end up with a final account balance of {account}")