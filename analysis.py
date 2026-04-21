import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

# Load your files (change paths)
trades = pd.read_csv("historical_data.csv")
sentiment = pd.read_csv("fear_greed_index.csv")

print(trades.head())
print(sentiment.head())

# Convert timestamp to datetime
trades['Timestamp'] = pd.to_datetime(trades['Timestamp'], unit='ms', errors='coerce')

# Extract date
trades['date'] = trades['Timestamp'].dt.date

# Convert numeric columns
numeric_cols = ['Execution Price', 'Size Tokens', 'Size USD', 'Closed PnL', 'Fee']
for col in numeric_cols:
    trades[col] = pd.to_numeric(trades[col], errors='coerce')

# Fill missing values
trades.fillna(0, inplace=True)

# Convert timestamp
sentiment['timestamp'] = pd.to_datetime(sentiment['timestamp'], unit='s', errors='coerce')

# Extract date
sentiment['date'] = sentiment['timestamp'].dt.date

# Clean classification
sentiment['classification'] = sentiment['classification'].str.strip()

merged = pd.merge(trades, sentiment, on='date', how='inner')

print("Merged Shape:", merged.shape)
print(merged[['date', 'classification']].head())

# Profitability flag
merged['is_profit'] = merged['Closed PnL'] > 0

# Trade direction encoding
merged['side_encoded'] = merged['Side'].map({'BUY': 1, 'SELL': -1})

# Daily aggregation
daily_stats = merged.groupby(['date', 'classification']).agg({
    'Closed PnL': 'sum',
    'Size USD': 'sum',
    'Fee': 'sum',
    'Account': 'count',
    'is_profit': 'mean'
}).reset_index()

daily_stats.rename(columns={
    'Account': 'num_trades',
    'is_profit': 'win_rate'
}, inplace=True)

print(daily_stats.head())

pnl_by_sentiment = merged.groupby('classification')['Closed PnL'].mean().sort_values()
print(pnl_by_sentiment)

trade_count = merged['classification'].value_counts()
print(trade_count)

win_rate = merged.groupby('classification')['is_profit'].mean()
print(win_rate)

plt.figure(figsize=(8,5))
sns.barplot(x=pnl_by_sentiment.index, y=pnl_by_sentiment.values)
plt.title("Average PnL by Market Sentiment")
plt.ylabel("PnL")
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(8,5))
sns.countplot(x='classification', data=merged)
plt.title("Trade Count by Sentiment")
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(8,5))
sns.barplot(x=win_rate.index, y=win_rate.values)
plt.title("Win Rate by Sentiment")
plt.ylabel("Win Rate")
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(10,6))
sns.boxplot(x='classification', y='Closed PnL', data=merged)
plt.title("PnL Distribution by Sentiment")
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(12,6))
sns.lineplot(data=daily_stats, x='date', y='Closed PnL', hue='classification')
plt.title("Daily PnL Trend by Sentiment")
plt.xticks(rotation=45)
plt.show()

best_sentiment = pnl_by_sentiment.idxmax()
worst_sentiment = pnl_by_sentiment.idxmin()

print("\n🔍 KEY INSIGHTS")
print(f"Best performing sentiment: {best_sentiment}")
print(f"Worst performing sentiment: {worst_sentiment}")

print("\nWin Rate by Sentiment:")
print(win_rate)

print("\nAverage PnL by Sentiment:")
print(pnl_by_sentiment)

corr = merged[['Closed PnL', 'Size USD', 'Fee', 'value']].corr()

plt.figure(figsize=(6,5))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

side_perf = merged.groupby(['classification', 'Side'])['Closed PnL'].mean().unstack()

side_perf.plot(kind='bar', figsize=(10,6))
plt.title("BUY vs SELL Performance by Sentiment")
plt.xticks(rotation=45)
plt.show()

