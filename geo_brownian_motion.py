import numpy as np
import matplotlib.pyplot as plt
import torch
from time import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def gbm_fast(s0=100, gr=15/100, volitility = 20/100, step=0.25, num_days=1000, numpy_array=False):
    """
        Simulate one geometric Brownian motion path (Euler discretization).
    
        Parameters
        ----------
        s0 : float
            Initial price.
        gr : float
            Annual compounded growth rate of the expected price (252 trading days/year).
        volitility : float
            Annualized volatility of returns.
        step : float
            Time step in trading days.
        num_days : int
            Total trading days to simulate.
        numpy_array: bool
            If the output is a numpy array or not
    
        Returns
        -------
        times : numpy.ndarray
            Time of each point, in trading days.
        prices : numpy.ndarray
            Simulated prices, with prices[0] == s0.
    """
    # derived numbers
    num_steps = int(num_days // step)
    mu = torch.log(1+ gr) / 252 # per day growth rate
    vol_day = volitility / np.sqrt(252) # per step volitility

    log_muls = (torch.normal(0, 1, size=(num_steps,), device=device) * vol_day * step ** 0.5 + 
        torch.ones((num_steps,), device=device) * step * (mu - 0.5 * vol_day ** 2)
    )
    cum_log_muls = torch.cumsum(log_muls, dim=0)
    traj = torch.cat((torch.tensor([s0], device=device), s0 * torch.exp(cum_log_muls)))

    if not numpy_array:
        return torch.arange(num_steps + 1) * step, traj
    else:
        return np.arange(num_steps + 1) * step, traj.cpu().numpy()


def gbm(s0=100, gr=15/100, volitility = 20/100, step=0.25, num_days=1000):
    """
    Simulate one geometric Brownian motion path (Euler discretization).

    Parameters
    ----------
    s0 : float
        Initial price.
    gr : float
        Annual compounded growth rate of the expected price (252 trading days/year).
    volitility : float
        Annualized volatility of returns.
    step : float
        Time step in trading days.
    num_days : int
        Total trading days to simulate.

    Returns
    -------
    times : numpy.ndarray
        Time of each point, in trading days.
    prices : numpy.ndarray
        Simulated prices, with prices[0] == s0.
    """
    # derived numbers
    num_steps = int(num_days // step)
    mu = (1+gr) ** (step/252) - 1 # per step drift
    vol_step = volitility / np.sqrt(252) # per day volitility

    # time data
    time_data = np.zeros(num_steps + 1)
    time_data[0] = s0

    for i in range(1, num_steps+1):
        time_data[i] = time_data[i-1] * (mu+1) + time_data[i-1] * np.random.randn() * np.sqrt(step) * vol_step

    return np.arange(num_steps + 1) * step, time_data

if __name__ == "__main__":
    # Visualization
    num_paths = 20
    colors = plt.cm.viridis(np.linspace(0, 1, num_paths))
    for color in colors:
        plt.plot(*gbm_fast(numpy_array=True), color=color, linewidth=0.8)
    plt.xlabel("Trading days")
    plt.ylabel("Price")
    plt.title(f"{num_paths} GBM paths")
    plt.show()