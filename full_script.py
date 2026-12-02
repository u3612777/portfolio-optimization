import pandas as pd
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
plt.switch_backend('TkAgg')

price_df = pd.read_csv("g7_fx_1min_252d.csv")
volume_df = pd.read_csv('g7_fx_volume_1min_252d.csv')
rates_df = pd.read_csv('g7_rates_daily_252d.csv')
price_df['USDJPY'] = 1 / price_df['USDJPY']
price_df = price_df.rename(columns={'USDJPY': 'JPYUSD'})
volume_df['USDJPY'] = 1 / volume_df['USDJPY']
volume_df = volume_df.rename(columns={'USDJPY': 'JPYUSD'})
price_df.index = pd.to_datetime(price_df['time'])
price_df = price_df.drop(columns=['time'])
df_1d = price_df.resample("1d").last()
return_df_fx = df_1d / df_1d.shift(1) - 1
rates_df.index = pd.to_datetime(rates_df['date'])
rates_df = rates_df.drop(columns=['date'])
return_df_rates = rates_df / rates_df.shift(1) - 1
return_df_fx = return_df_fx.rename(columns={'JPYUSD': 'JPY', 'EURUSD': 'EUR', 'GBPUSD': 'GBP', 'AUDUSD': 'AUD', 'CADUSD': 'CAD', 'CHFUSD': 'CHF'})
rates_df = rates_df.rename(columns={'JPY_3M': 'JPY', 'EUR_3M': 'EUR', 'GBP_3M': 'GBP', 'AUD_3M': 'AUD', 'CAD_3M': 'CAD', 'CHF_3M': 'CHF', 'USD_3M': 'USD'})
return_df_fx = return_df_fx.dropna()
rates_df = rates_df.dropna()
combined_df = pd.DataFrame(index=return_df_fx.index)
# combined_return = (1+rates_df/252/100) * (1+return_df_fx) - 1
# combined_return
rate = rates_df.reindex(return_df_fx.index).ffill()
for col in return_df_fx.columns:
    combined_df[col] = (1 + return_df_fx[col]) * (1 + rate[col]/252/100) - 1 if rates_df[col].notna().any() else (1 + return_df_fx[col]) - 1
combined_df['USD'] = rate['USD']/252/100
window = 22
returns = combined_df.sort_index().copy()
rolling_returns = returns.rolling(window).mean()
rolling_std = returns.rolling(window).std()
rolling_returns = rolling_returns.dropna()
rolling_std = rolling_std.dropna()
rolling_cov = returns.rolling(window).cov()
rolling_cov = rolling_cov.dropna()

def transaction_fee(notional):
    first_tier = min(notional, 500000)
    second_tier = max(notional - 500000, 0)
    return first_tier * 0.0006 + second_tier * 0.0003

def transaction_fee_amount(target_weight, current_weight, notional):
    weight_change = target_weight - current_weight
    weight_change_pos = weight_change[weight_change > 0]
    total_weight_change = weight_change_pos.sum()
    return transaction_fee(total_weight_change * notional)

def decide_rebalance(current_weight, target_weight, notional, returns):
    return_spread = target_weight.T@returns - current_weight.T@returns
    if return_spread*(notional - transaction_fee_amount(target_weight, current_weight, notional)) > notional*current_weight.T@returns:
        return True
    else:
        return False

def mv_opt(ret, cov, lam):
    n = len(ret)
    w = cp.Variable(n, nonneg=True)
    obj = cp.Maximize(w.T@ret - lam * cp.quad_form(w, cov))
    cons = [cp.sum(w) == 1]
    prob = cp.Problem(obj, cons)
    prob.solve(solver=cp.CLARABEL, verbose=False)
    if prob.status == cp.OPTIMAL:
        return w.value
    else:
        return None

def get_best_sharpe_weight(ret, cov, lambda_grid):
    best_sharpe = -np.inf
    best_w = None
    for lam in lambda_grid:
        w = mv_opt(ret, cov, lam)
        if w is None:
            continue
        mu_p = w.T @ ret
        vol_p = np.sqrt(w.T @ cov @ w)
        if vol_p < 1e-12:
            sharpe = 0.0
        else:
            sharpe = mu_p / vol_p
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_w = w.copy()
    return best_w

initial_capital = 1000000.0
initial_weight = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
lambda_grid = np.arange(1e-4, 10, 0.01)

nav_series = pd.Series(dtype=float, index=rolling_returns.index)
backtest_date = rolling_returns.index
date_list = backtest_date.tolist()

current_w = initial_weight.copy()
nav = initial_capital

for i, dt in enumerate(date_list):
    if i == 0:
        target_w = current_w.copy()
        rebal_flag = False
        fee = 0.0
    else:
        dt_prev = date_list[i - 1]
        mu_t = rolling_returns.loc[dt_prev].to_numpy()
        cov_t = rolling_cov.loc[dt_prev].to_numpy().reshape(7, 7)
        target_w = get_best_sharpe_weight(mu_t, cov_t, lambda_grid)
        if target_w is None:
            target_w = current_w.copy()
        rebal_flag = decide_rebalance(current_w, target_w, nav, mu_t)
        fee = 0.0
        if rebal_flag:
            fee = transaction_fee_amount(target_w, current_w, nav)
            nav -= fee
            current_w = target_w.copy()
    real_ret_vec = returns.loc[dt].to_numpy()
    port_real_ret = current_w.T @ real_ret_vec
    nav = nav * (1 + port_real_ret)
    nav_series.loc[dt] = nav
    

plt.figure(figsize=(13, 6))
nav_series.plot(label="Strategy NAV", linewidth=1.6)
plt.title("NAV Curve, Lambda Grid Search (Max Expected Sharpe)")
plt.ylabel("NAV USD")
plt.grid(alpha=0.3)
plt.legend()
plt.show(block=True)
plt.savefig("nav_curve.png", dpi=300, bbox_inches="tight")
plt.close()