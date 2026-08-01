import yfinance as yf
import pandas as pd

# Download NIFTY50 data
nifty = yf.download(
    "^NSEI",
    start="2015-01-01",
    end="2025-01-01",
    auto_adjust=False
)

# If the columns are multi-level, keep only the first level
if isinstance(nifty.columns, pd.MultiIndex):
    nifty.columns = nifty.columns.get_level_values(0)

# Make Date a normal column
nifty.reset_index(inplace=True)

# Save the CSV file
nifty.to_csv("data/nifty50.csv", index=False)

print("NIFTY50 downloaded successfully!")