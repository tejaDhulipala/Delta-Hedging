import inspect
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import TextBox, Button
from delta_hedging import sim_delta_hedge

LABELS = {
    "strike_price": "Strike price",
    "init_price": "Initial stock price",
    "growth_rate": "Growth rate (annual)",
    "volitility": "Volatility (annual)",
    "num_days": "Trading days to expiry",
    "ir": "Risk-free rate",
    "dividend_yield": "Dividend yield",
    "multiplier": "Contract multiplier",
    "step_size": "Step size (days)",
    "num_calls": "Calls sold",
}
INT_PARAMS = {"multiplier", "num_calls"}
MAX_PATHS_SHOWN = 300 # older paths are removed from the chart to keep redraws fast

# Defaults come straight from sim_delta_hedge so the two never drift apart
DEFAULTS = {name: p.default for name, p in inspect.signature(sim_delta_hedge).parameters.items()}


def parse(name, raw):
    """Convert user text to the right number type for a parameter."""
    return int(raw) if name in INT_PARAMS else float(raw)


def ask_terminal(values):
    """Prompt for each parameter in the terminal; Enter keeps the current value."""
    print("Press Enter to keep the value in brackets.")
    for name, value in values.items():
        while True:
            raw = input(f"{LABELS.get(name, name)} [{value}]: ").strip()
            if not raw:
                break
            try:
                values[name] = parse(name, raw)
                break
            except ValueError:
                print("  Please enter a number." if name not in INT_PARAMS else "  Please enter a whole number.")
    return values


class HedgeGUI:
    def __init__(self, values):
        self.fig = plt.figure(figsize=(13, 7))
        if self.fig.canvas.manager is not None:
            self.fig.canvas.manager.set_window_title("Delta Hedging Simulator")
        self.ax_path = self.fig.add_axes([0.37, 0.56, 0.6, 0.37])
        self.ax_pnl = self.fig.add_axes([0.37, 0.08, 0.6, 0.36])

        # One text box per simulation parameter
        self.boxes = {}
        for row, (name, value) in enumerate(values.items()):
            ax = self.fig.add_axes([0.18, 0.9 - row * 0.065, 0.12, 0.045])
            self.boxes[name] = TextBox(ax, LABELS.get(name, name) + " ", initial=str(value))

        self.btn_one = Button(self.fig.add_axes([0.03, 0.2, 0.08, 0.05]), "Run 1")
        self.btn_many = Button(self.fig.add_axes([0.125, 0.2, 0.08, 0.05]), "Run 100")
        self.btn_clear = Button(self.fig.add_axes([0.22, 0.2, 0.08, 0.05]), "Clear")
        self.btn_one.on_clicked(lambda _: self.run(1))
        self.btn_many.on_clicked(lambda _: self.run(100))
        self.btn_clear.on_clicked(lambda _: self.clear())
        self.status = self.fig.text(0.03, 0.12, "Set parameters and press Run.", fontsize=10, wrap=True)

        self.pnls = []
        self.path_lines = deque()
        self.last_params = None
        self.clear()

    def read_params(self):
        params = {}
        for name, box in self.boxes.items():
            try:
                params[name] = parse(name, box.text)
            except ValueError:
                raise ValueError(f"{LABELS.get(name, name)} must be a number, got '{box.text}'")
        return params

    def clear(self):
        """Reset both charts and the collected P&L results."""
        self.pnls = []
        self.path_lines.clear()
        self.ax_path.clear()
        self.ax_path.set_title("Simulated stock paths")
        self.ax_path.set_xlabel("Trading days")
        self.ax_path.set_ylabel("Stock price")
        try:
            strike = parse("strike_price", self.boxes["strike_price"].text)
            self.ax_path.axhline(strike, color="gray", linestyle="--", label="Strike")
            self.ax_path.legend(loc="upper left")
        except ValueError:
            pass
        self.ax_pnl.clear()
        self.ax_pnl.set_title("Hedging P&L at expiry")
        self.ax_pnl.set_xlabel("Final account balance ($)")
        self.ax_pnl.set_ylabel("Paths")
        self.fig.canvas.draw_idle()

    def run(self, num_paths):
        try:
            params = self.read_params()
        except ValueError as e:
            self.show_status(str(e))
            return

        # Mixing results from different parameters would make the histogram meaningless
        if params != self.last_params:
            self.last_params = params
            self.clear()

        self.show_status(f"Running {num_paths} path(s)...")
        try:
            for _ in range(num_paths):
                t, traj, account = sim_delta_hedge(**params)
                line, = self.ax_path.plot(t, traj, linewidth=0.8, alpha=0.9 if num_paths == 1 else 0.35)
                self.path_lines.append(line)
                if len(self.path_lines) > MAX_PATHS_SHOWN:
                    self.path_lines.popleft().remove()
                self.pnls.append(account)
        except (AssertionError, ValueError, ZeroDivisionError) as e:
            self.show_status(f"Simulation failed: {e}")
            return
        # Rescale so the axes fit only the paths still shown
        self.ax_path.relim()
        self.ax_path.autoscale_view()

        self.ax_pnl.clear()
        self.ax_pnl.hist(self.pnls, bins=min(40, max(5, len(self.pnls) // 5)), color="tab:blue", alpha=0.8)
        self.ax_pnl.axvline(0, color="gray", linestyle="--")
        self.ax_pnl.set_title(f"Hedging P&L at expiry over {len(self.pnls)} paths: "
                              f"mean \\${np.mean(self.pnls):,.0f}, std \\${np.std(self.pnls):,.0f}")
        self.ax_pnl.set_xlabel("Final account balance ($)")
        self.ax_pnl.set_ylabel("Paths")
        self.show_status(f"Last path ended with \\${self.pnls[-1]:,.2f}.")

    def show_status(self, text):
        self.status.set_text(text)
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()


if __name__ == "__main__":
    values = dict(DEFAULTS)
    if input("Enter values in the terminal first? [y/N]: ").strip().lower().startswith("y"):
        ask_terminal(values)
    gui = HedgeGUI(values)
    plt.show()
