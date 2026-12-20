import pandas as pd
sehat = pd.read_csv('data/ssd_smart.csv')
gagal = pd.read_csv('data/ssd_failure_ticket.csv')
print(sehat.shape, gagal.shape)               # jumlah baris dan kolom
print(sehat.columns.tolist())                 # nama kolom sebenarnya
print(gagal.columns.tolist())
print(sehat[['S1', 'S4', 'S5']].describe())   # rentang nilai, cari yang sangat besar
print(sehat.isna().sum())                     # jumlah nilai kosong per kolom
print(sehat['disk_id'].duplicated().sum())    # jumlah disk_id ganda