import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. GENERATE FAKE DATA (Since we don't have a real dataset yet)
# We create 500 fake startups with random stats
n_samples = 500
np.random.seed(42)

data = {
    'funding': np.random.randint(10, 500, n_samples) * 10000, # $100k to $5M
    'team_size': np.random.randint(1, 50, n_samples),
    'has_patents': np.random.randint(0, 2, n_samples), # 0 or 1
    'market_growth': np.random.randint(5, 50, n_samples), # % growth
}

df = pd.DataFrame(data)

# 2. DEFINE "SUCCESS" LOGIC (Target Variable)
# We assume startups with high funding + patents + market growth are "Successful" (1)
df['success'] = np.where(
    (df['funding'] > 2000000) & (df['has_patents'] == 1) & (df['market_growth'] > 20), 
    1, 0
)

# 3. TRAIN THE MODEL
X = df[['funding', 'team_size', 'has_patents', 'market_growth']]
y = df['success']

model = RandomForestClassifier()
model.fit(X, y)

# 4. SAVE THE MODEL
joblib.dump(model, 'startup_model.pkl')
print("✅ Model trained and saved as 'startup_model.pkl'")