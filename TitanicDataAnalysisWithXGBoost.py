import pandas as pd
import numpy as np
import pickle
import time
import psutil
import matplotlib.pyplot as plt
import seaborn as sns

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Veriyi yükle
df = pd.read_csv("Titanic-Dataset.csv")

# Eksik değer temizliği
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Fare'].fillna(df['Fare'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Yeni kategoriler
df['AgeGroup'] = pd.cut(
    df['Age'],
    bins=[0, 18, 35, 60, 100],
    labels=['0-18', '19-35', '36-60', '60+']
)

df['FareGroup'] = pd.cut(
    df['Fare'],
    bins=[0, 10, 30, 100, 1000],
    labels=['0-10', '11-30', '31-100', '100+']
)

df['SibSpGroup'] = np.where(df['SibSp'] > 0, 'Var', 'Yok')
df['ParchGroup'] = np.where(df['Parch'] > 0, 'Var', 'Yok')

features = ['Sex', 'AgeGroup', 'FareGroup', 'SibSpGroup', 'ParchGroup', 'Embarked', 'Pclass']

# Kategorik verileri dönüştür
df = pd.get_dummies(df, columns=features, drop_first=False)

# X ve y ayır
X = df.drop(['Survived', 'PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1, errors='ignore')
y = df['Survived']

# Train-Test böl
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Eğitim zamanı ve bellek ölç
process = psutil.Process()
before = process.memory_info().rss / (1024 * 1024)
start_time = time.time()

model = XGBClassifier(
    use_label_encoder=False,
    eval_metric='logloss'
)

model.fit(X_train, y_train)

end_time = time.time()
after = process.memory_info().rss / (1024 * 1024)

# Test verisi ile tahmin yap
y_pred = model.predict(X_test)

# Doğruluk oranı
acc = accuracy_score(y_test, y_pred)
print(f"\nModel Doğruluk Oranı (Accuracy): %{acc * 100:.2f}")

# Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred)
print("\nKarmaşıklık Matrisi (Confusion Matrix):")
print(conf_matrix)

# Detaylı sınıflandırma raporu
print("\nSınıflandırma Raporu (Precision, Recall, F1-Score):")
print(classification_report(y_test, y_pred, digits=2))

print(f"Eğitim Süresi: {end_time - start_time:.2f} saniye")
print(f"Kullanılan Bellek (fark): {after - before:.2f} MB")

# Model kaydet
with open("xgb_model.pkl", "wb") as f:
    pickle.dump(model, f)

# Model yükle
with open("xgb_model.pkl", "rb") as f:
    loaded_model = pickle.load(f)

# Kategorik analiz
results = []

category_columns = [
    col for col in X_test.columns
    if any(x in col for x in [
        'Sex_',
        'AgeGroup_',
        'FareGroup_',
        'SibSpGroup_',
        'ParchGroup_',
        'Embarked_',
        'Pclass_'
    ])
]

for col in category_columns:
    subset = X_test[X_test[col] == 1]

    if len(subset) == 0:
        continue

    preds = loaded_model.predict(subset)
    rate = (preds.sum() / len(preds)) * 100
    results.append(f"{col}: %{rate:.2f} ({len(subset)} kişi)")

# Sonuçları yazdır
print("\n--- Kategori Bazlı Hayatta Kalma Tahmin Oranları ---")
for res in results:
    print(res)

# Görselleştirme
category_rates = {}

for res in results:
    if res:
        label = res.split(":")[0]
        rate = float(res.split("%")[1].split("(")[0])
        category_rates[label] = rate

df_rates = pd.DataFrame.from_dict(
    category_rates,
    orient='index',
    columns=['Survival Rate']
)

df_rates = df_rates.sort_values(by='Survival Rate', ascending=False)

norm = plt.Normalize(df_rates['Survival Rate'].min(), df_rates['Survival Rate'].max())
cmap = sns.color_palette("coolwarm", as_cmap=True)
colors = cmap(norm(df_rates['Survival Rate'].max() - df_rates['Survival Rate']))

plt.figure(figsize=(12, 8))
bars = plt.barh(df_rates.index, df_rates['Survival Rate'], color=colors)

plt.xlabel('Survival Rate (%)')
plt.title('Titanic - XGBoost Modeline Göre Hayatta Kalma Oranı')
plt.gca().invert_yaxis()

for bar in bars:
    width = bar.get_width()
    plt.text(width + 1, bar.get_y() + bar.get_height() / 2, f'{width:.2f}%', va='center')

plt.tight_layout()
plt.show()