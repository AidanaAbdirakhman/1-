# Тапсырма 21: синтетикалық деректер (осы кодты main.py файлына көшіріңіз)
import pandas as pd

data = pd.DataFrame({
    "wage": [5.10, 12.50, 7.80, 20.00, 9.40, 6.30, 15.20, 8.00],
    "education": [10, 16, 12, 18, 12, 11, 16, 13],
    "age": [25, 41, 33, 52, 29, 38, 45, 27],
    "gender": ["female", "male", "female", "male", "male", "female", "female", "male"],
    "union": ["no", "yes", "no", "no", "yes", "no", "no", "yes"],
    "occupation": ["worker", "management", "office", "management", "worker", "services", "technical", "worker"],
})
from features import prepare_features

result = prepare_features(data)

print(result.round(2))
print("Кестенің өлшемі:", result.shape)
print("Мәтіндік бағандар саны:", result.select_dtypes(exclude="number").shape[1])
print("Бос мәндер саны:", result.isna().sum().sum())