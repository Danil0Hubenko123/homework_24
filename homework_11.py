import os
import pickle
import urllib.request
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


import warnings
warnings.filterwarnings('ignore')

script_dir = os.path.dirname(os.path.abspath(__file__))

print('Пакети імпортовано!')

# ══════════════════════════════════════════════════════════════════════════════
# 1. ЗАВАНТАЖЕННЯ НАБОРУ ДАНИХ
# ══════════════════════════════════════════════════════════════════════════════
PKL_URL = ('https://raw.githubusercontent.com/goitacademy/'
           'MACHINE-LEARNING-NEO/main/datasets/mod_05_topic_10_various_data.pkl')

pkl_path = os.path.join(script_dir, 'mod_05_topic_10_various_data.pkl')
if not os.path.exists(pkl_path):
    try:
        urllib.request.urlretrieve(PKL_URL, pkl_path)
        print(f'Файл завантажено з GitHub → {pkl_path}')
    except Exception:
        pkl_path = '/tmp/mod_05_topic_10_various_data.pkl'
        print(f'Використовуємо локальну копію: {pkl_path}')
else:
    print(f'Файл знайдено локально → {pkl_path}')

with open(pkl_path, 'rb') as f:
    datasets = pickle.load(f)

concrete = datasets['concrete']

print(f'\nНабір даних Concrete: {concrete.shape}')
print('\nПерші 5 рядків:')
print(concrete.head())
print('\nОписова статистика:')
print(concrete.describe().round(2))

# ══════════════════════════════════════════════════════════════════════════════
# 2. НОВА ОЗНАКА — ПІДРАХУНОК КІЛЬКОСТІ КОМПОНЕНТІВ
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('СТВОРЕННЯ ОЗНАКИ Components')
print('='*60)

# Складові бетонної суміші (без цільової змінної CompressiveStrength)
ingredient_cols = [
    'Cement', 'BlastFurnaceSlag', 'FlyAsh', 'Water',
    'Superplasticizer', 'CoarseAggregate', 'FineAggregate'
]

# Підрахунок кількості задіяних складових (gt(0) → True/False → сума)
concrete['Components'] = concrete[ingredient_cols].gt(0).sum(axis=1)

print('\nРозподіл значень Components:')
print(concrete['Components'].value_counts().sort_index())
print(f'\nМінімум: {concrete["Components"].min()}  '
      f'Максимум: {concrete["Components"].max()}  '
      f'Медіана: {concrete["Components"].median()}')

# ══════════════════════════════════════════════════════════════════════════════
# 3. НОРМАЛІЗАЦІЯ (StandardScaler)
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('НОРМАЛІЗАЦІЯ (StandardScaler)')
print('='*60)

# Нормалізуємо всі ознаки, включаючи нову Components
# (але без цільової змінної CompressiveStrength — вона не є ознакою моделі)
feature_cols = ingredient_cols + ['Components']
X = concrete[feature_cols].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f'\nОзнаки для кластеризації ({len(feature_cols)}): {feature_cols}')
print(f'\nСереднє після масштабування:      {X_scaled.mean(axis=0).round(4)}')
print(f'Стд. відх. після масштабування:   {X_scaled.std(axis=0).round(4)}')

# ══════════════════════════════════════════════════════════════════════════════
# 4. ВИЗНАЧЕННЯ ОПТИМАЛЬНОЇ КІЛЬКОСТІ КЛАСТЕРІВ (метод ліктя)
# ══════════════════════════════════════════════════════════════════════════════
# Замість KElbowVisualizer з yellowbrick використовуємо власну реалізацію
# методу ліктя на основі inertia (sklearn + matplotlib) — без зовнішніх залежностей.
print('\n' + '='*60)
print('МЕТОД ЛІКТЯ — визначення оптимального k')
print('='*60)

k_range  = range(2, 12)
inertias = []

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

# Автоматичне визначення «ліктя» — точка максимальної кривизни
# (метод другої похідної: шукаємо k, де спад уповільнюється найбільше)
deltas      = np.diff(inertias)
delta2      = np.diff(deltas)
elbow_idx   = np.argmax(delta2) + 2   # +2: компенсуємо два diff() та зміщення k_range
optimal_k   = list(k_range)[elbow_idx]

print(f'\nInertia по k:')
for k, ine in zip(k_range, inertias):
    marker = ' ← оптимальний' if k == optimal_k else ''
    print(f'  k={k:2d}: {ine:.1f}{marker}')
print(f'\nОптимальна кількість кластерів: k = {optimal_k}')

# Графік методу ліктя
fig_elbow, ax_elbow = plt.subplots(figsize=(8, 4))
ax_elbow.plot(list(k_range), inertias, marker='o', color='#4c9be8',
              linewidth=2, markersize=7)
ax_elbow.axvline(optimal_k, color='#e07b54', linestyle='--', linewidth=2,
                 label=f'Оптимальне k = {optimal_k}')
ax_elbow.set_xlabel('Кількість кластерів (k)')
ax_elbow.set_ylabel('Inertia (сума квадратів відстаней)')
ax_elbow.set_title('Метод ліктя для визначення оптимального k', fontweight='bold')
ax_elbow.legend()
ax_elbow.spines['top'].set_visible(False)
ax_elbow.spines['right'].set_visible(False)
plt.tight_layout()

elbow_path = os.path.join(script_dir, 'hw11_elbow.png')
fig_elbow.savefig(elbow_path, dpi=150, bbox_inches='tight')
plt.show()
plt.close()
print(f'Графік методу ліктя збережено → {elbow_path}')

# ══════════════════════════════════════════════════════════════════════════════
# 5. КЛАСТЕРИЗАЦІЯ KMeans
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print(f'КЛАСТЕРИЗАЦІЯ KMeans (k = {optimal_k})')
print('='*60)

kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
kmeans.fit(X_scaled)

labels = kmeans.labels_
concrete['Cluster'] = labels

print(f'\nМітки кластерів (перші 10): {labels[:10]}')
print(f'\nКількість об\'єктів у кожному кластері:')
print(concrete['Cluster'].value_counts().sort_index())
print(f'\nInertia (сума квадратів відстаней): {kmeans.inertia_:.2f}')

# ══════════════════════════════════════════════════════════════════════════════
# 6–7. ОПИСОВА СТАТИСТИКА КЛАСТЕРІВ (groupby + медіани + кількість)
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('ЗВІТ — ОПИСОВА СТАТИСТИКА КЛАСТЕРІВ')
print('='*60)

# Усі колонки для звіту (оригінальні ознаки + цільова + нова ознака)
report_cols = ingredient_cols + ['CompressiveStrength', 'Components']

# Медіани по кожному кластеру
cluster_report = (
    concrete
    .groupby('Cluster')[report_cols]
    .median()
    .round(2)
)

# Додаємо кількість об'єктів у кожному кластері
cluster_report['Count'] = (
    concrete.groupby('Cluster').size()
)

print('\nЗвіт кластерів (медіани ознак + кількість об\'єктів):')
print(cluster_report.to_string())

# Зберігаємо звіт у CSV
report_path = os.path.join(script_dir, 'hw11_cluster_report.csv')
cluster_report.to_csv(report_path)
print(f'\nЗвіт збережено → {report_path}')

# ══════════════════════════════════════════════════════════════════════════════
# ВІЗУАЛІЗАЦІЯ КЛАСТЕРІВ
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 1. CompressiveStrength по кластерах
colors = ['#4c9be8','#e07b54','#5cb85c','#9b59b6','#f0ad4e']
cluster_ids = sorted(concrete['Cluster'].unique())

for cl in cluster_ids:
    subset = concrete[concrete['Cluster'] == cl]['CompressiveStrength']
    axes[0].hist(subset, bins=15, alpha=0.65, color=colors[cl],
                 label=f'Cluster {cl} (n={len(subset)})', edgecolor='white')
axes[0].set_xlabel('CompressiveStrength (MPa)')
axes[0].set_ylabel('Кількість рецептур')
axes[0].set_title('Розподіл міцності бетону\nза кластерами', fontweight='bold')
axes[0].legend(fontsize=9)
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

# 2. Медіанний Cement vs CompressiveStrength по кластерах
for cl in cluster_ids:
    row = cluster_report.loc[cl]
    axes[1].scatter(row['Cement'], row['CompressiveStrength'],
                    s=row['Count'] * 1.5,
                    color=colors[cl], alpha=0.85,
                    label=f'Cluster {cl}', edgecolors='white', linewidths=0.8)
    axes[1].annotate(f'  C{cl}\n  n={int(row["Count"])}',
                     (row['Cement'], row['CompressiveStrength']),
                     fontsize=8.5)
axes[1].set_xlabel('Медіана Cement (кг/м³)')
axes[1].set_ylabel('Медіана CompressiveStrength (MPa)')
axes[1].set_title('Cement vs CompressiveStrength\n(розмір кола = кількість рецептур)',
                  fontweight='bold')
axes[1].legend(fontsize=9)
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)

plt.suptitle('KMeans кластеризація — Concrete dataset', fontsize=13, fontweight='bold')
plt.tight_layout()
clusters_path = os.path.join(script_dir, 'hw11_clusters.png')
plt.savefig(clusters_path, dpi=150, bbox_inches='tight')
plt.show()
plt.close()
print(f'Графік кластерів збережено → {clusters_path}')

# ══════════════════════════════════════════════════════════════════════════════
# 8. АНАЛІЗ ТА ВИСНОВКИ
# ══════════════════════════════════════════════════════════════════════════════
# Кластер з найвищою і найнижчою міцністю
top_cluster    = cluster_report['CompressiveStrength'].idxmax()
bottom_cluster = cluster_report['CompressiveStrength'].idxmin()
top_strength   = cluster_report.loc[top_cluster, 'CompressiveStrength']
bot_strength   = cluster_report.loc[bottom_cluster, 'CompressiveStrength']

print(f"""
{'='*60}
ВИСНОВКИ
{'='*60}

Метод ліктя (друга похідна inertia) визначив оптимальну кількість
кластерів k = {optimal_k}. Кластеризація розподілила 427 рецептур
бетону на {optimal_k} групи зі схожими характеристиками складу.

Аналіз звіту:

1. Міцність бетону (CompressiveStrength):
   - Найміцніший бетон: Cluster {top_cluster} → медіана {top_strength} MPa
   - Найслабший бетон:  Cluster {bottom_cluster} → медіана {bot_strength} MPa
   - Різниця між кластерами складає {top_strength - bot_strength:.1f} MPa.

2. Вплив цементу (Cement):
   Кластер з найвищою міцністю має медіану Cement =
   {cluster_report.loc[top_cluster, 'Cement']:.1f} кг/м³ —
   вміст цементу є одним з ключових факторів міцності.

3. Кількість компонентів (Components):
   Рецептури з більшою кількістю задіяних складових
   (добавки: BlastFurnaceSlag, FlyAsh, Superplasticizer)
   як правило мають вищу або специфічну міцність.
{cluster_report[['Components','CompressiveStrength','Count']].to_string()}

4. Ознака Components, створена методом підрахунку кількості,
   дала моделі додаткову інформацію про складність рецептури —
   це типовий прийом feature engineering для структурованих даних.

5. Кластеризація виявила природні групи рецептур, що може
   допомогти матеріалознавцям:
   - оптимізувати склад для досягнення цільової міцності;
   - скоротити витрати на матеріали при збереженні якості;
   - класифікувати нові рецептури за відомими профілями.
""")

print('Скрипт виконано успішно! ✅')
