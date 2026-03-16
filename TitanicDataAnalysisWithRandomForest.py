import pandas as pd
import time
import pickle
import os
import psutil
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Model dosyası ismi
model_filename = 'random_forest_titanic33.pkl'

# Veriyi oku
file_path = os.path.join(script_dir, "Titanic-Dataset.csv")

# --------- VERİ TEMİZLEME ---------
# Gereksiz sütunları silme
df.drop(['Name', 'Ticket', 'Cabin'], axis=1, inplace=True, errors='ignore')

# Eksik verileri doldur
for column in df.columns:
    if df[column].dtype == 'object':
        df[column].fillna(df[column].mode()[0], inplace=True)  # Kategorik kolon
    else:
        df[column].fillna(df[column].median(), inplace=True)  # Sayısal kolon

# Kategorik verileri işleme
df = pd.get_dummies(df)

# X, y ayır
X = df.drop('Survived', axis=1)
y = df['Survived']

model_features = X.columns.tolist()
# ----------------------------------

# Model dosyasını yükle
if os.path.exists(model_filename):
    print("Kayıtlı model bulundu, yükleniyor...")
    with open(model_filename, 'rb') as file:
        model = pickle.load(file)
else:
    print("Model bulunamadı, eğitim başlıyor...")

    start_time = time.time()
    process = psutil.Process(os.getpid())
    mem_before = process.memory_info().rss / 1024 / 1024  # MB cinsinden bellek

    # Veriyi böl
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Model oluştur
    model = RandomForestClassifier(n_estimators=100, random_state=42)

    # Model eğitimi
    model.fit(X_train, y_train)

    end_time = time.time()
    mem_after = process.memory_info().rss / 1024 / 1024

    print(f"Eğitim süresi: {end_time - start_time:.2f} saniye")
    print(f"Kullanılan bellek: {mem_after - mem_before:.2f} MB")

    # Modeli kaydet
    with open(model_filename, 'wb') as file:
        pickle.dump(model, file)

# Test performansı
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

y_pred = model.predict(X_test)
print(f"Test doğruluğu: {accuracy_score(y_test, y_pred):.4f}")


def calculate_survival_rate(data, label, condition):
    group = data[condition]

    if len(group) == 0:
        return None

    # Sadece modelin eğitimde kullandığı sütunları ver
    group_for_prediction = group[model_features]

    predictions = model.predict(group_for_prediction)
    survived = (predictions == 1).sum()
    rate = survived / len(group) * 100

    return f"{label}: %{rate:.2f} ({survived}/{len(group)})"


print("\n--- Kategori Bazlı Hayatta Kalma Tahmin Oranları ---")

results = []

# Sex kategorisi
if 'Sex_female' in X_test.columns:
    results.append(calculate_survival_rate(X_test, "Sex_Female", X_test['Sex_female'] == 1))

if 'Sex_male' in X_test.columns:
    results.append(calculate_survival_rate(X_test, "Sex_Male", X_test['Sex_male'] == 1))

# Age kategorisi
X_test_with_extra = X_test.copy()
X_test_with_extra["Age"] = df.loc[X_test.index, "Age"]

results.append(calculate_survival_rate(X_test_with_extra, "Age_0-18", X_test_with_extra["Age"] <= 18))
results.append(
    calculate_survival_rate(
        X_test_with_extra,
        "Age_19-35",
        (X_test_with_extra["Age"] > 18) & (X_test_with_extra["Age"] <= 35)
    )
)
results.append(
    calculate_survival_rate(
        X_test_with_extra,
        "Age_36-60",
        (X_test_with_extra["Age"] > 35) & (X_test_with_extra["Age"] <= 60)
    )
)
results.append(calculate_survival_rate(X_test_with_extra, "Age_60+", X_test_with_extra["Age"] > 60))

# Fare kategorisi
X_test_with_extra["Fare"] = df.loc[X_test.index, "Fare"]

results.append(calculate_survival_rate(X_test_with_extra, "Fare_0-10", X_test_with_extra["Fare"] <= 10))
results.append(
    calculate_survival_rate(
        X_test_with_extra,
        "Fare_11-30",
        (X_test_with_extra["Fare"] > 10) & (X_test_with_extra["Fare"] <= 30)
    )
)
results.append(
    calculate_survival_rate(
        X_test_with_extra,
        "Fare_31-100",
        (X_test_with_extra["Fare"] > 30) & (X_test_with_extra["Fare"] <= 100)
    )
)
results.append(calculate_survival_rate(X_test_with_extra, "Fare_100+", X_test_with_extra["Fare"] > 100))

# SibSp - varsa / yoksa
results.append(calculate_survival_rate(X_test_with_extra, "SibSp_var", X_test_with_extra["SibSp"] >= 1))
results.append(calculate_survival_rate(X_test_with_extra, "SibSp_yok", X_test_with_extra["SibSp"] == 0))

# Parch - varsa / yoksa
results.append(calculate_survival_rate(X_test_with_extra, "Parch_var", X_test_with_extra["Parch"] >= 1))
results.append(calculate_survival_rate(X_test_with_extra, "Parch_yok", X_test_with_extra["Parch"] == 0))

# Embarked
for port in ['Embarked_C', 'Embarked_Q', 'Embarked_S']:
    if port in X_test.columns:
        results.append(calculate_survival_rate(X_test, f"Embarked_{port[-1]}", X_test[port] == 1))

# Pclass
X_test_with_extra["Pclass"] = df.loc[X_test.index, "Pclass"]

for p in [1, 2, 3]:
    results.append(calculate_survival_rate(X_test_with_extra, f"Pclass_{p}", X_test_with_extra["Pclass"] == p))

# Sonuçları yazdır
for res in results:
    if res:
        print(res)

# Sonuçları dictionary formatına çevir
category_rates = {}

for res in results:
    if res:
        label = res.split(":")[0]
        rate = float(res.split("%")[1].split("(")[0])
        category_rates[label] = rate

# DataFrame oluşturma ve sıralama
df_rates = pd.DataFrame.from_dict(category_rates, orient='index', columns=['Survival Rate'])
df_rates = df_rates.sort_values(by='Survival Rate', ascending=False)

# Renk paleti
norm = plt.Normalize(df_rates['Survival Rate'].min(), df_rates['Survival Rate'].max())
cmap = sns.color_palette("coolwarm", as_cmap=True)
colors = cmap(norm(df_rates['Survival Rate'].max() - df_rates['Survival Rate']))

# Grafik çizimi
plt.figure(figsize=(12, 8))
bars = plt.barh(df_rates.index, df_rates['Survival Rate'], color=colors)

plt.xlabel('Survival Rate (%)')
plt.title('Titanic - Kategorilere Göre Hayatta Kalma Oranı (Model Tahmini)')
plt.gca().invert_yaxis()

for bar in bars:
    width = bar.get_width()
    plt.text(width + 1, bar.get_y() + bar.get_height() / 2, f'{width:.2f}%', va='center')

plt.tight_layout()
plt.show()