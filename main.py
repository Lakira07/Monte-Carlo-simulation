import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime as dt
import yfinance as yf

# fetch data using yfinance instead of pandas_datareader

def get_data(stock, start, end):
    try:
        stockdata = yf.download(stock, start=start, end=end, progress=False)
    except Exception as e:
        print(f"error fetching data: {e}")
        return None, None

    if stockdata is None or stockdata.empty:
        print("received no data from Yahoo (yfinance)")
        return None, None

    stockdata = stockdata.get('Close')
    if stockdata is None or stockdata.empty:
        print("no 'Close' column in returned data (yfinance)")
        return None, None

    returns = stockdata.pct_change()
    meanreturn = returns.mean()
    covMatrix = returns.cov()
    # debug prints
    print("-- debug info --")
    print("stockdata head:", stockdata.head())
    print("returns head:", returns.head())
    print("meanreturn:", meanreturn)
    print("covMatrix:", covMatrix)
    return meanreturn, covMatrix

stocklist = ['CBA', 'BHP', 'WBC', 'ANZ', 'NAB']
stocks = [ stock + '.AX' for stock in stocklist]
endate = dt.datetime.now()
startdate = endate - dt.timedelta(days=300)

meanreturns, covMatrix = get_data(stocks, startdate, endate)

print(meanreturns)

weights = np.random.random(len(meanreturns))
weights /= np.sum(weights)


# Monte Carlo simulation
mc_sims = 100
T = 100  # timeframe in days
N = len(weights)

# Generate correlated daily returns
Z = np.random.normal(size=(T, N, mc_sims))  # shape: days × stocks × sims
L = np.linalg.cholesky(covMatrix)

# correlated returns
daily_returns = np.zeros_like(Z)
for m in range(mc_sims):
    daily_returns[:, :, m] = Z[:, :, m] @ L.T + meanreturns.values

# compute portfolio value
portfolio_sims = np.zeros((T, mc_sims))
for m in range(mc_sims):
    portfolio_sims[:, m] = np.cumprod(1 + daily_returns[:, :, m] @ weights)

# plot
plt.figure(figsize=(10,6))
plt.plot(portfolio_sims)
plt.xlabel('Days')
plt.ylabel('Portfolio value')
plt.title('Monte Carlo Simulation of Portfolio Value')
plt.show()

def mcCVar(returns, alpha= 5):
    if isinstance(returns, pd.Series):
        return np.percentile(returns, alpha)
    else:
        return TypeError("Input must be a pandas Series")
    
def mcCVaR(returns, alpha= 5):
    if isinstance(returns, pd.Series):
        belowVaR = returns[returns <= mc.VaR(returns, alpha = alpha)]
        return returns[belowVaR].mean()
    else:
        return TypeError("Input must be a pandas Series")
    
portResults = pd.Series(portfolio_sims[-1, :])

VaR =  mcCVar(portResults, alpha=5)
CVaR = mcCVaR(portResults, alpha=5)

print(f"Estimated 5% VaR: {VaR:.2f}")
print(f"Estimated 5% CVaR: {CVaR:.2f}")
                