import io
import os
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Dinaikkan agar pengujian rekursif hingga ~2.000 data terurut tetap bisa berjalan.
sys.setrecursionlimit(10000)

DATASET_CANDIDATES = [
    "facebook_combined.txt/facebook_combined.txt",  # struktur folder di laptop saat ini
    "facebook_combined.txt",                        # struktur file normal (misal di GitHub)
]

DATASET_OPTIONS = {
    "Akun (node) — urut Jumlah Follower": ("accounts", "followers"),
    "Akun (node) — urut ID Pengguna": ("accounts", "id"),
    "Relasi (edge) — urut ID Sumber": ("relations", "source"),
    "Relasi (edge) — urut Follower Sumber": ("relations", "source_follower"),
}

SCENARIO_OPTIONS = {
    "Acak (average case)": "random",
    "Sudah terurut menaik (worst case pivot ujung)": "sorted",
    "Hampir terurut (tukar 2% pasangan bersebelahan)": "nearly_sorted",
    "Terurut menurun (worst case lain untuk pivot ujung)": "reverse",
}

PIVOT_OPTIONS = {
    "Elemen terakhir (default Lomuto)": "last",
    "Median-of-three (perbaikan)": "median3",
    "Acak (random pivot)": "random",
    "Elemen pertama": "first",
    "Elemen tengah": "middle",
}

ALGO_OPTIONS = [
    "Bandingkan Keduanya",
    "Rekursif saja",
    "Iteratif saja",
]


@dataclass
class SortStats:
    """Metrik yang dikumpulkan selama proses pengurutan."""

    comparisons: int = 0
    swaps: int = 0
    partitions: int = 0
    max_depth: int = 0
    max_stack: int = 0


def resolve_dataset_path():
    """Mencari file facebook_combined.txt secara otomatis."""
    for path in DATASET_CANDIDATES:
        if os.path.isfile(path):
            return path
    return None


def _pivot_index(data, low, high, key_func, pivot_mode, pivot_rng):
    if pivot_mode == "last":
        return high
    if pivot_mode == "first":
        return low
    if pivot_mode == "middle":
        return (low + high) // 2
    if pivot_mode == "random":
        return pivot_rng.randint(low, high)
    if pivot_mode == "median3":
        mid = (low + high) // 2
        candidates = [low, mid, high]
        candidates.sort(key=lambda idx: key_func(data[idx]))
        return candidates[1]
    raise ValueError(f"pivot_mode tidak dikenal: {pivot_mode}")


def partition(data, low, high, key_func, stats, pivot_mode="last", pivot_rng=None):
    """Partisi Lomuto: elemen <= pivot ke kiri, elemen > pivot ke kanan."""
    p = _pivot_index(data, low, high, key_func, pivot_mode, pivot_rng)
    if p != high:
        data[p], data[high] = data[high], data[p]
        stats.swaps += 1

    pivot_value = key_func(data[high])
    i = low - 1

    for j in range(low, high):
        stats.comparisons += 1
        if key_func(data[j]) <= pivot_value:
            i += 1
            if i != j:
                data[i], data[j] = data[j], data[i]
                stats.swaps += 1

    if i + 1 != high:
        data[i + 1], data[high] = data[high], data[i + 1]
        stats.swaps += 1

    stats.partitions += 1
    return i + 1


def quick_sort_recursive(data, key_func, pivot_mode="last", pivot_rng=None):
    """Quick Sort rekursif."""
    if pivot_rng is None:
        pivot_rng = random.Random(42)
    stats = SortStats()

    def _sort(low, high, depth):
        if depth > stats.max_depth:
            stats.max_depth = depth
        if low < high:
            p = partition(data, low, high, key_func, stats, pivot_mode, pivot_rng)
            _sort(low, p - 1, depth + 1)
            _sort(p + 1, high, depth + 1)

    if data:
        _sort(0, len(data) - 1, 1)
    return stats


def quick_sort_iterative(data, key_func, pivot_mode="last", pivot_rng=None):
    """Quick Sort iteratif dengan stack eksplisit (strategi push larger-first)."""
    if pivot_rng is None:
        pivot_rng = random.Random(42)
    stats = SortStats()
    if len(data) <= 1:
        return stats

    stack = [(0, len(data) - 1)]
    while stack:
        if len(stack) > stats.max_stack:
            stats.max_stack = len(stack)

        low, high = stack.pop()
        if low >= high:
            continue

        p = partition(data, low, high, key_func, stats, pivot_mode, pivot_rng)
        left = (low, p - 1)
        right = (p + 1, high)

        # Rentang besar di-push dulu agar rentang kecil diproses dulu (LIFO -> stack O(log n))
        if (right[1] - right[0]) >= (left[1] - left[0]):
            if right[0] < right[1]:
                stack.append(right)
            if left[0] < left[1]:
                stack.append(left)
        else:
            if left[0] < left[1]:
                stack.append(left)
            if right[0] < right[1]:
                stack.append(right)

    return stats


@st.cache_data(show_spinner="Membaca dataset facebook_combined.txt...")
def load_dataset(path):
    relations = []
    adjacency = defaultdict(set)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            u, v = int(parts[0]), int(parts[1])
            relations.append((u, v))
            adjacency[u].add(v)
            adjacency[v].add(u)

    accounts = [
        {"id": node, "followers": len(adjacency[node])}
        for node in sorted(adjacency)
    ]
    follower_map = {acc["id"]: acc["followers"] for acc in accounts}
    return accounts, relations, follower_map


def clone_items(items):
    if not items:
        return []
    if isinstance(items[0], dict):
        return [item.copy() for item in items]
    return list(items)


def build_scenario(base, key_func, scenario, rng):
    data = clone_items(base)
    if scenario == "sorted":
        data.sort(key=key_func)
    elif scenario == "reverse":
        data.sort(key=key_func, reverse=True)
    elif scenario == "nearly_sorted":
        data.sort(key=key_func)
        if len(data) > 1:
            for _ in range(max(1, len(data) // 50)):
                i = rng.randrange(len(data) - 1)
                data[i], data[i + 1] = data[i + 1], data[i]
    elif scenario == "random":
        rng.shuffle(data)
    return data


def validate_sorted(original, result, key_func, identity):
    nondecreasing = all(
        key_func(result[i]) <= key_func(result[i + 1])
        for i in range(len(result) - 1)
    )
    same_items = Counter(identity(x) for x in original) == Counter(
        identity(x) for x in result
    )
    return nondecreasing and same_items


def parse_sizes(raw_text, max_n):
    sizes = []
    warnings = []
    for token in raw_text.replace(";", ",").split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        if not cleaned.isdigit():
            warnings.append(f"'{cleaned}' diabaikan (bukan angka bulat positif).")
            continue
        val = int(cleaned)
        if val <= 0:
            warnings.append(f"{val} diabaikan (harus > 0).")
        elif val > max_n:
            warnings.append(
                f"{val:,} melebihi jumlah data ({max_n:,}), otomatis disesuaikan ke {max_n:,}."
            )
            sizes.append(max_n)
        else:
            sizes.append(val)
    return sorted(set(sizes)), warnings


def fig_to_png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def make_line_chart(x_vals, series, title, y_label):
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    for label, y_vals, marker, color in series:
        pts_x = [x for x, y in zip(x_vals, y_vals) if y is not None]
        pts_y = [y for y in y_vals if y is not None]
        if pts_x:
            ax.plot(
                pts_x,
                pts_y,
                marker=marker,
                linewidth=2,
                color=color,
                label=label,
            )
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Ukuran Input (n)")
    ax.set_ylabel(y_label)
    ax.grid(True, linestyle="--", alpha=0.45)
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend()
    fig.tight_layout()
    return fig


def format_preview(items, data_kind, follower_map):
    if data_kind == "accounts":
        return pd.DataFrame(
            [{"ID Akun": a["id"], "Jumlah Follower": a["followers"]} for a in items]
        )
    return pd.DataFrame(
        [
            {
                "ID Sumber": e[0],
                "ID Tujuan": e[1],
                "Follower Sumber": follower_map.get(e[0], 0),
            }
            for e in items
        ]
    )


def build_growth_summary(records):
    """Membuat ringkasan otomatis untuk membantu analisis laporan."""
    lines = []
    valid_rec = [r for r in records if r["rec_time"] is not None]
    valid_iter = [r for r in records if r["iter_time"] is not None]

    if len(valid_iter) >= 2:
        first, last = valid_iter[0], valid_iter[-1]
        n_ratio = last["n"] / first["n"]
        comp_ratio = (last["iter_comp"] / first["iter_comp"]) if first["iter_comp"] else 0
        time_ratio = (last["iter_time"] / first["iter_time"]) if first["iter_time"] > 0 else 0
        lines.append(
            f"- **Pertumbuhan Iteratif** dari $n = {first['n']:,}$ ke $n = {last['n']:,}$ "
            f"(ukuran data naik **{n_ratio:.1f}x**): jumlah perbandingan naik **{comp_ratio:.1f}x** "
            f"({first['iter_comp']:,} → {last['iter_comp']:,}), waktu eksekusi naik **{time_ratio:.1f}x**."
        )

    if len(valid_rec) >= 2:
        first, last = valid_rec[0], valid_rec[-1]
        n_ratio = last["n"] / first["n"]
        comp_ratio = (last["rec_comp"] / first["rec_comp"]) if first["rec_comp"] else 0
        time_ratio = (last["rec_time"] / first["rec_time"]) if first["rec_time"] > 0 else 0
        lines.append(
            f"- **Pertumbuhan Rekursif** dari $n = {first['n']:,}$ ke $n = {last['n']:,}$ "
            f"(ukuran data naik **{n_ratio:.1f}x**): jumlah perbandingan naik **{comp_ratio:.1f}x** "
            f"({first['rec_comp']:,} → {last['rec_comp']:,}), waktu eksekusi naik **{time_ratio:.1f}x**."
        )

    both = [r for r in records if r["rec_time"] is not None and r["iter_time"] is not None]
    if both:
        last = both[-1]
        lines.append(
            f"- **Perbandingan Memori di $n = {last['n']:,}$:** "
            f"kedalaman *call stack* Rekursif mencapai **{last['rec_depth']:,}**, "
            f"sedangkan ukuran maksimal *stack* eksplisit Iteratif hanya **{last['iter_stack']:,}**."
        )

    return lines


def main():
    st.set_page_config(
        page_title="Benchmark Quick Sort — Tubes AKA",
        layout="wide",
    )

    st.title("Quick Sort Rekursif vs Iteratif pada Graf Sosial Facebook")
    st.caption(
        "Tugas Besar Analisis Kompleksitas Algoritma • Topik 162 • "
        "Dataset: Stanford SNAP Social Circles (Facebook)"
    )

    dataset_path = resolve_dataset_path()
    if dataset_path is None:
        st.error(
            "File 'facebook_combined.txt' tidak ditemukan. Pastikan file dataset "
            "berada di folder yang sama dengan 'app.py' atau di dalam "
            "'facebook_combined.txt/facebook_combined.txt'."
        )
        st.stop()

    accounts_full, relations_full, follower_map = load_dataset(dataset_path)
    followers_list = [acc["followers"] for acc in accounts_full]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah Akun (Node)", f"{len(accounts_full):,}")
    m2.metric("Jumlah Relasi (Edge)", f"{len(relations_full):,}")
    m3.metric("Follower Maksimum", f"{max(followers_list):,}")
    m4.metric("Rata-rata Follower", f"{sum(followers_list)/len(followers_list):.2f}")

    st.info(
        f"Dataset dimuat dari `{dataset_path}`. Karena graf Facebook bersifat tidak berarah "
        "(pertemanan dua arah), **jumlah follower** didekati dengan derajat node (banyaknya teman)."
    )

    # Sidebar: kontrol utama (Fitur 2 & 3)
    with st.sidebar:
        st.header("Pengaturan Pengujian")

        algo_choice = st.radio(
            "1. Pilih Algoritma",
            ALGO_OPTIONS,
            index=0,
        )

        dataset_label = st.selectbox(
            "2. Data & Kriteria Pengurutan",
            list(DATASET_OPTIONS.keys()),
            index=0,
        )
        data_kind, key_kind = DATASET_OPTIONS[dataset_label]
        max_n = len(accounts_full) if data_kind == "accounts" else len(relations_full)

        scenario_label = st.selectbox(
            "3. Skenario Data",
            list(SCENARIO_OPTIONS.keys()),
            index=0,
        )
        scenario = SCENARIO_OPTIONS[scenario_label]

        pivot_label = st.selectbox(
            "4. Strategi Pivot",
            list(PIVOT_OPTIONS.keys()),
            index=0,
        )
        pivot_mode = PIVOT_OPTIONS[pivot_label]

        default_sizes = (
            "10, 50, 100, 250, 500, 1000, 1500, 2000"
            if data_kind == "accounts"
            else "100, 500, 1000, 2000, 5000, 10000"
        )
        raw_sizes = st.text_input(
            f"5. Ukuran Input n (pisahkan koma, maks {max_n:,})",
            value=default_sizes,
        )

        repeats = st.number_input(
            "Pengulangan rata-rata per nilai n",
            min_value=1,
            max_value=5,
            value=1,
            help="Isi 3–5 agar kurva waktu eksekusi lebih halus.",
        )

        safe_guard = st.checkbox(
            "Aktifkan pengaman stack (lewati rekursif bila n > 2.000 pada worst case)",
            value=True,
        )

        run_btn = st.button("Jalankan Pengujian", type="primary")

    if run_btn:
        sizes, parse_warnings = parse_sizes(raw_sizes, max_n)
        for msg in parse_warnings:
            st.warning(msg)

        if not sizes:
            st.error("Masukkan minimal satu ukuran input n yang valid.")
            st.stop()

        if data_kind == "accounts":
            source_pool = list(accounts_full)
            key_func = (
                (lambda a: a["followers"])
                if key_kind == "followers"
                else (lambda a: a["id"])
            )
            identity_func = lambda a: a["id"]
        else:
            source_pool = list(relations_full)
            key_func = (
                (lambda e: e[0])
                if key_kind == "source"
                else (lambda e: follower_map.get(e[0], 0))
            )
            identity_func = lambda e: e

        # Urutan pool deterministik agar sampel kecil merupakan bagian dari sampel besar
        pool_rng = random.Random(2024)
        pool_rng.shuffle(source_pool)

        run_rec = algo_choice in ("Bandingkan Keduanya", "Rekursif saja")
        run_iter = algo_choice in ("Bandingkan Keduanya", "Iteratif saja")
        is_worst_pivot = pivot_mode in ("last", "first") and scenario in (
            "sorted",
            "nearly_sorted",
            "reverse",
        )

        records = []
        preview_before = None
        preview_after = None
        notes = []

        progress = st.progress(0, text="Menjalankan pengujian...")
        for idx, n in enumerate(sizes):
            base = source_pool[:n]
            scenario_data = build_scenario(base, key_func, scenario, random.Random(42))

            if idx == len(sizes) - 1:
                preview_before = format_preview(scenario_data[:10], data_kind, follower_map)

            rec_time = None
            rec_comp = None
            rec_swap = None
            rec_depth = None
            rec_valid = "-"

            iter_time = None
            iter_comp = None
            iter_swap = None
            iter_stack = None
            iter_valid = "-"

            # --- Rekursif ---
            if run_rec:
                if safe_guard and is_worst_pivot and n > 2000:
                    rec_valid = "Dilewati (risiko stack overflow)"
                    notes.append(
                        f"n = {n:,} (Rekursif) dilewati karena kombinasi '{pivot_label}' "
                        f"dan '{scenario_label}' berisiko menabrak C-stack."
                    )
                else:
                    try:
                        total_t = 0.0
                        last_stats = None
                        last_out = None
                        for r in range(int(repeats)):
                            work = clone_items(scenario_data)
                            t0 = time.perf_counter()
                            st_rec = quick_sort_recursive(
                                work, key_func, pivot_mode, random.Random(100 + r)
                            )
                            total_t += time.perf_counter() - t0
                            last_stats = st_rec
                            last_out = work

                        rec_time = total_t / int(repeats)
                        rec_comp = last_stats.comparisons
                        rec_swap = last_stats.swaps
                        rec_depth = last_stats.max_depth
                        ok = validate_sorted(scenario_data, last_out, key_func, identity_func)
                        rec_valid = "OK" if ok else "GAGAL"
                        if idx == len(sizes) - 1:
                            preview_after = format_preview(
                                last_out[:10], data_kind, follower_map
                            )
                    except RecursionError:
                        rec_valid = "RecursionError"
                        notes.append(f"n = {n:,} (Rekursif) mengalami RecursionError.")

            # --- Iteratif ---
            if run_iter:
                total_t = 0.0
                last_stats = None
                last_out = None
                for r in range(int(repeats)):
                    work = clone_items(scenario_data)
                    t0 = time.perf_counter()
                    st_iter = quick_sort_iterative(
                        work, key_func, pivot_mode, random.Random(100 + r)
                    )
                    total_t += time.perf_counter() - t0
                    last_stats = st_iter
                    last_out = work

                iter_time = total_t / int(repeats)
                iter_comp = last_stats.comparisons
                iter_swap = last_stats.swaps
                iter_stack = last_stats.max_stack
                ok = validate_sorted(scenario_data, last_out, key_func, identity_func)
                iter_valid = "OK" if ok else "GAGAL"
                if idx == len(sizes) - 1 and preview_after is None:
                    preview_after = format_preview(last_out[:10], data_kind, follower_map)

            records.append(
                {
                    "n": n,
                    "rec_time": rec_time,
                    "iter_time": iter_time,
                    "rec_comp": rec_comp,
                    "iter_comp": iter_comp,
                    "rec_swap": rec_swap,
                    "iter_swap": iter_swap,
                    "rec_depth": rec_depth,
                    "iter_stack": iter_stack,
                    "rec_valid": rec_valid,
                    "iter_valid": iter_valid,
                }
            )
            progress.progress(
                (idx + 1) / len(sizes),
                text=f"Selesai menguji n = {n:,} ({idx + 1}/{len(sizes)})",
            )

        progress.empty()

        # Buat grafik PNG bytes untuk ditampilkan & diunduh ke laporan
        x_vals = [r["n"] for r in records]

        time_series = []
        if run_rec:
            time_series.append(
                (
                    "Rekursif",
                    [r["rec_time"] * 1000 if r["rec_time"] is not None else None for r in records],
                    "o",
                    "#1f77b4",
                )
            )
        if run_iter:
            time_series.append(
                (
                    "Iteratif (Stack Eksplisit)",
                    [r["iter_time"] * 1000 if r["iter_time"] is not None else None for r in records],
                    "s",
                    "#d62728",
                )
            )
        fig_time = make_line_chart(
            x_vals,
            time_series,
            f"Running Time Quick Sort ({scenario_label} | Pivot: {pivot_label})",
            "Waktu Eksekusi (milidetik)",
        )
        time_png = fig_to_png_bytes(fig_time)
        plt.close(fig_time)

        comp_series = []
        if run_rec:
            comp_series.append(("Rekursif", [r["rec_comp"] for r in records], "o", "#1f77b4"))
        if run_iter:
            comp_series.append(
                ("Iteratif (Stack Eksplisit)", [r["iter_comp"] for r in records], "s", "#d62728")
            )
        fig_comp = make_line_chart(
            x_vals,
            comp_series,
            f"Jumlah Perbandingan Key ({scenario_label} | Pivot: {pivot_label})",
            "Jumlah Perbandingan",
        )
        comp_png = fig_to_png_bytes(fig_comp)
        plt.close(fig_comp)

        mem_series = []
        if run_rec:
            mem_series.append(
                ("Depth Maks Rekursif (Call Stack)", [r["rec_depth"] for r in records], "o", "#1f77b4")
            )
        if run_iter:
            mem_series.append(
                ("Ukuran Maks Stack Iteratif", [r["iter_stack"] for r in records], "s", "#2ca02c")
            )
        fig_mem = make_line_chart(
            x_vals,
            mem_series,
            f"Perbandingan Kedalaman Memori Stack ({scenario_label} | Pivot: {pivot_label})",
            "Kedalaman / Jumlah Rentang di Stack",
        )
        mem_png = fig_to_png_bytes(fig_mem)
        plt.close(fig_mem)

        # Bangun DataFrame tampilan & ekspor CSV
        table_rows = []
        for r in records:
            table_rows.append(
                {
                    "Ukuran Input (n)": r["n"],
                    "Waktu Rekursif (s)": round(r["rec_time"], 6) if r["rec_time"] is not None else None,
                    "Waktu Iteratif (s)": round(r["iter_time"], 6) if r["iter_time"] is not None else None,
                    "Waktu Rekursif (ms)": round(r["rec_time"] * 1000, 3) if r["rec_time"] is not None else None,
                    "Waktu Iteratif (ms)": round(r["iter_time"] * 1000, 3) if r["iter_time"] is not None else None,
                    "Perbandingan Rekursif": r["rec_comp"],
                    "Perbandingan Iteratif": r["iter_comp"],
                    "Swap Rekursif": r["rec_swap"],
                    "Swap Iteratif": r["iter_swap"],
                    "Depth Rekursif": r["rec_depth"],
                    "Max Stack Iteratif": r["iter_stack"],
                    "Valid Rekursif": r["rec_valid"],
                    "Valid Iteratif": r["iter_valid"],
                }
            )
        df = pd.DataFrame(table_rows)

        st.session_state["bench"] = {
            "df": df,
            "time_png": time_png,
            "comp_png": comp_png,
            "mem_png": mem_png,
            "notes": notes,
            "growth_lines": build_growth_summary(records),
            "preview_before": preview_before,
            "preview_after": preview_after,
            "meta": {
                "algo": algo_choice,
                "dataset": dataset_label,
                "scenario": scenario_label,
                "pivot": pivot_label,
                "repeats": int(repeats),
                "max_tested": max(sizes),
            },
        }

    # Tampilkan hasil (tersimpan di session_state agar tidak hilang saat unduh file)
    if "bench" not in st.session_state:
        st.markdown(
            "### Cara Menggunakan\n"
            "1. Atur **algoritma**, **data**, **skenario**, **strategi pivot**, dan **ukuran input n** di panel kiri.\n"
            "2. Klik tombol **Jalankan Pengujian**.\n"
            "3. Unduh **tabel CSV** dan **grafik PNG** untuk langsung dimasukkan ke laporan Tubes."
        )
        return

    res = st.session_state["bench"]
    meta = res["meta"]
    st.subheader(
        f"Hasil Pengujian — {meta['dataset']} | {meta['scenario']} | Pivot: {meta['pivot']}"
    )

    for note in res["notes"]:
        st.warning(note)

    # Fitur 4: Tabel Perbandingan
    st.markdown("#### Tabel Perbandingan Running Time & Metrik")
    st.dataframe(res["df"], hide_index=True)

    st.download_button(
        label="Unduh Tabel (CSV)",
        data=res["df"].to_csv(index=False).encode("utf-8"),
        file_name="hasil_benchmark_quicksort.csv",
        mime="text/csv",
    )

    if res["growth_lines"]:
        st.markdown("#### Ringkasan Analisis Otomatis")
        st.markdown("\n".join(res["growth_lines"]))

    # Fitur 5: Visualisasi Grafik
    st.markdown("#### Visualisasi Grafik")
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Running Time (ms)",
            "Jumlah Perbandingan",
            "Memori Stack vs Depth",
            "Contoh Data Sebelum & Sesudah",
        ]
    )

    with tab1:
        st.image(res["time_png"])
        st.download_button(
            label="Unduh Grafik Running Time (PNG)",
            data=res["time_png"],
            file_name="grafik_running_time.png",
            mime="image/png",
        )

    with tab2:
        st.image(res["comp_png"])
        st.download_button(
            label="Unduh Grafik Perbandingan (PNG)",
            data=res["comp_png"],
            file_name="grafik_perbandingan.png",
            mime="image/png",
        )

    with tab3:
        st.image(res["mem_png"])
        st.download_button(
            label="Unduh Grafik Memori Stack (PNG)",
            data=res["mem_png"],
            file_name="grafik_memori_stack.png",
            mime="image/png",
        )

    with tab4:
        st.caption(f"10 baris pertama dari pengujian ukuran terbesar (n = {meta['max_tested']:,}).")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Sebelum Diurutkan**")
            if res["preview_before"] is not None:
                st.dataframe(res["preview_before"], hide_index=True)
        with c2:
            st.markdown("**Sesudah Diurutkan (Quick Sort)**")
            if res["preview_after"] is not None:
                st.dataframe(res["preview_after"], hide_index=True)


if __name__ == "__main__":
    main()