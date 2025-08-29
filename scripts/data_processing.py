from operator import index
import pandas as pd
import numpy as np
import glob
from pathlib import Path
from collections import defaultdict
import subprocess
import json
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import pyarrow
import fastparquet
import dask.dataframe as dd
import os

plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("Загружаем тренировочные данные...")

orders_files = glob.glob('ml_ozon_recsys_train_final_apparel_orders_data/ml_ozon_recsys_train_final_apparel_orders_data_first/*.parquet')
tracker_files = glob.glob('ml_ozon_recsys_train_final_apparel_tracker_data/ml_ozon_recsys_train_final_apparel_tracker_data/*.parquet')
items_files = glob.glob('ml_ozon_recsys_train_final_apparel_items_data/ml_ozon_recsys_train_final_apparel_items_data/*.parquet')

print(f"Найдено файлов заказов: {len(orders_files)}")
print(f"Найдено файлов взаимодействий: {len(tracker_files)}")
print(f"Найдено файлов товаров: {len(items_files)}")
def load_orders(orders):
    orders_data = []
    for file_path in tqdm(orders, desc='Загрузка заказов'):
        df = pd.read_parquet(file_path)
        orders_data.append(df)
    orders_df = pd.concat(orders_data, ignore_index=True)
    print(f'Загружено заказов: {len(orders_df):,}')

# load_orders(orders_files)

def analyze_tracker_data():
    tr_df = pd.read_parquet('ml_ozon_recsys_train_final_apparel_tracker_data/ml_ozon_recsys_train_final_apparel_tracker_data/part-00000-582d88ee-8dd6-41f6-9f90-375910468cb7-c000.snappy.parquet')
    print(tr_df.head(15))
    for col_name in tr_df.columns:
        print(f'Column: {col_name}')
        print(tr_df[col_name])
    unique_count_date = tr_df['date'].nunique()
    unique_count_action_widget = tr_df['action_widget'].nunique()
    unique_count_action_type = tr_df['action_type'].nunique()
    print(f'unique_count_date: {unique_count_date}, unique_count_action_type: {unique_count_action_type}, unique_count_action_widget: {unique_count_action_widget}')

def load_tracker_data():
    ddf = dd.read_parquet(tracker_files)

    print("Информация о столбцах:")
    print(ddf.dtypes)

    categorical_columns = ['item_id', 'user_id', 'action_type', 'action_widget']
    for col in categorical_columns:
        if col in ddf.columns:
            ddf[col] = ddf[col].astype('category')

    if 'date' in ddf.columns:
        ddf['date'] = dd.to_datetime(ddf['date'], format='%Y-%m-%d')

    if 'timestamp' in ddf.columns:
        ddf['timestamp'] = dd.to_datetime(ddf['timestamp'])

    # Если нужно точно указать точность для timestamp
    ddf['timestamp'] = ddf['timestamp'].astype('datetime64[s]')


    sample = ddf.head(10)
    print("Образец данных после преобразования:")
    print(sample)
    print("\nТипы данных после преобразования:")
    print(sample.dtypes)

    print(f'Загружено взаимодействий: {len(ddf):,}')




def load_items_data(items):
    os.makedirs('optimized_items', exist_ok=True)
    for i, file_path in enumerate(tqdm(items, desc='обработка файлов товаров')):
        try:
            df = pd.read_parquet(file_path)
            df = df.astype({
                'item_id': 'int32',
                'catalogid': 'int32',
                'variant_id': 'int32',
                'model_id': 'int32'
            })
            df['itemname'] = df['itemname'].astype('category')
            output_path = f'optimized_items/part{i:03d}.parquet'
            df.to_parquet(output_path, index=False)
            del df
        except Exception as e:
            print(f'ошибка при обработке файла {file_path}: {e}')
            continue
    optimized_files = glob.glob('optimized_items/*.parquet')
    items_ddf = dd.read_parquet(optimized_files)
    print("Информация о столбцах товаров:")
    print(items_ddf.dtypes)
    print(f'Загружено товаров: {len(items_ddf):,}')
    print('первые три строки данных:')
    print(items_ddf.head(3))
    return items_ddf

# load_items_data(items_files)