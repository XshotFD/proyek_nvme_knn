from src.data_prep import load_data, split_indices
df = load_data('data')
i_tr, i_val, i_te = split_indices(df.label.values)
assert len(set(i_tr) & set(i_val)) == 0      # tidak boleh ada baris yang sama
assert len(set(i_tr) & set(i_te)) == 0
assert len(set(i_val) & set(i_te)) == 0
for nama, idx in [('latih', i_tr), ('validasi', i_val), ('uji', i_te)]:
    print(nama, len(idx), df.label.values[idx].mean())   # proporsi gagal tiap bagian