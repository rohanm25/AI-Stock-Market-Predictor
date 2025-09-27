#!/usr/bin/env python
# coding: utf-8

# In[39]:


import yfinance as yf
import pandas as pd


# In[3]:


sp500 = yf.Ticker("^GSPC")


# In[5]:


sp500 = sp500.history(period="max")


# In[7]:


sp500


# In[11]:


sp500.index


# In[13]:


sp500.plot.line(y="Close", use_index=True)


# In[15]:


del sp500["Dividends"]
del sp500["Stock Splits"]


# In[19]:


sp500["Tomorrow"] = sp500["Close"].shift(-1)


# In[21]:


sp500


# In[25]:


sp500["Target"] = (sp500["Tomorrow"] > sp500["Close"]).astype(int)


# In[27]:


sp500


# In[31]:


sp500 = sp500.loc["1990-01-01":].copy()


# In[33]:


sp500


# In[35]:


from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=100, min_samples_split=100, random_state=1)

train = sp500.iloc[:-100]
test = sp500.iloc[-100:]

predictors = ["Close", "Volume", "Open", "High", "Low"]
model.fit(train[predictors], train["Target"])


# In[37]:


from sklearn.metrics import precision_score

preds = model.predict(test[predictors])


# In[45]:


preds = pd.Series(preds, index=test.index)


# In[47]:


preds


# In[49]:


precision_score(test["Target"], preds)


# In[51]:


combined = pd.concat([test["Target"], preds], axis=1)


# In[53]:


combined.plot()


# In[67]:


def predict(train, test, predictors, model):
    model.fit(train[predictors], train["Target"])
    preds = model.predict(test[predictors])
    preds = pd.Series(preds, index=test.index, name="Predictions")
    combined = pd.concat([test["Target"], preds], axis=1)
    return combined


# In[63]:


def backtest(data, model, predictors, start=2500, step=250):
    all_predictions = []

    for i in range(start, data.shape[0], step):
        train = data.iloc[0:1].copy()
        test = data.iloc[i:(i+step)].copy()
        predictions = predict(train, test, predictors, model)
        all_predictions.append(predictions)
    return pd.concat(all_predictions)


# In[69]:


predictions = backtest(sp500, model, predictors)


# In[73]:


predictions["Predictions"].value_counts()


# In[79]:


precision_score(predictions["Target"], predictions["Predictions"])


# In[81]:


predictions["Target"].value_counts() / predictions.shape[0]


# In[89]:


horizons = [2,5,60,250,100]
new_predictors = [1]

for horizon in horizons:
    rolling_averages = sp500.rolling(horizon).mean()

    ratio_column = f"Close_Ratio_{horizon}"
    sp500[ratio_column] = sp500["Close"] / rolling_averages["Close"]

    trend_column = f"Trend_{horizon}"
    sp500[trend_column] = sp500.shift(1).rolling(horizon).sum()["Target"]

    new_predictors += [ratio_column, trend_column]


# In[91]:


sp500


# In[93]:


sp500 = sp500.dropna()


# In[95]:


sp500


# In[106]:


model = RandomForestClassifier(n_estimators=200, min_samples_split=50, random_state=1)


# In[ ]:




