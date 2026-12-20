# File ini adalah kerangka kontrak untuk Anggota 1.
# Ganti/isi implementasinya dengan versi final dari Anggota 1.

USAGE = ["WAF", "S1", "S4", "S5"]
ERRORS = ["S2", "S3", "S6", "S7", "S8", "S9", "S10", "S11", "S12"]
SCENARIOS = {"A": USAGE, "B": USAGE + ERRORS}
RATIOS = [1, 5]


def load_data(data_dir, max_healthy=0, seed=42):
    raise NotImplementedError("Isi dengan implementasi Anggota 1.")


def split_indices(y, seed=42):
    raise NotImplementedError("Isi dengan implementasi Anggota 1.")


def make_pipeline(clf):
    raise NotImplementedError("Isi dengan implementasi Anggota 1.")


def undersample(X, y, ratio, seed=42):
    raise NotImplementedError("Isi dengan implementasi Anggota 1.")
