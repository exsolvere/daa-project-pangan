import math
import sys
import time
import heapq
from dataclasses import dataclass
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


@dataclass
class FoodItem:
    id: int
    name: str
    category: str
    calories: float
    proteins: float
    fat: float
    carbohydrate: float
    price: int          # Harga per 100 gram (Rupiah)
    weight_unit: int    # Harga dalam kelipatan Rp100 untuk skala DP


@dataclass
class SolverResult:
    algorithm: str
    total_protein: float
    total_calories: float
    total_cost: int
    selected_items: List[FoodItem]
    runtime_ms: float
    nodes_visited: int
    status: str = "OK"


# PREPROCESSING & KURASI DATA

# Kurasi 34 bahan pangan nyata anak kos & pencegahan stunting dari nutrition.csv
# Format: id_di_csv: (kategori, harga_per_100g_rp)
CURATED_PRICES: Dict[int, Tuple[str, int]] = {
    921:  ("Karbohidrat", 2000),   # Nasi (100g matang)
    107:  ("Karbohidrat", 1600),   # Beras Giling
    713:  ("Karbohidrat", 2000),   # Kentang
    1051: ("Karbohidrat", 3000),   # Roti Putih
    893:  ("Karbohidrat", 4500),   # Mie ayam
    528:  ("Karbohidrat", 1800),   # Jagung grontol
    1215: ("Protein Hewani", 3000),  # Telur Ayam
    1218: ("Protein Hewani", 4500),  # Telur Ayam ceplok
    1228: ("Protein Hewani", 4000),  # Telur burung puyuh segar
    30:   ("Protein Hewani", 4200),  # Ayam
    46:   ("Protein Hewani", 2500),  # Ayam hati segar
    462:  ("Protein Hewani", 4000),  # Ikan Kembung
    468:  ("Protein Hewani", 4500),  # Ikan Lele goreng
    524:  ("Protein Hewani", 3800),  # Ikan tongkol segar
    422:  ("Protein Hewani", 4000),  # Ikan Bandeng
    518:  ("Protein Hewani", 6000),  # Ikan Teri kering
    232:  ("Protein Hewani", 13000), # Daging Sapi
    1177: ("Protein Hewani", 2500),  # Susu Sapi
    1239: ("Protein Nabati", 1800),  # Tempe kedelai murni mentah
    1234: ("Protein Nabati", 2800),  # Tempe Goreng
    1186: ("Protein Nabati", 1500),  # Tahu
    1187: ("Protein Nabati", 2500),  # Tahu goreng
    609:  ("Protein Nabati", 2200),  # Kacang hijau rebus
    645:  ("Protein Nabati", 3500),  # Kacang tanah goreng
    84:   ("Sayur", 1500),           # Bayam segar
    673:  ("Sayur", 1500),           # Kangkung
    1342: ("Sayur", 1800),           # Wortel Segar
    181:  ("Sayur", 1800),           # Buncis
    1105: ("Sayur", 1500),           # Sawi
    298:  ("Sayur", 1200),           # Daun Singkong
    998:  ("Buah", 2200),            # Pisang Ambon
    982:  ("Buah", 1800),            # Pepaya segar
    579:  ("Buah", 2500),            # Jeruk Manis
    1305: ("Buah", 1500),            # Tomat merah segar
}


def load_and_clean_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df_clean = df[
        (df["proteins"] <= 100.0)
        & (df["fat"] <= 100.0)
        & (df["carbohydrate"] <= 100.0)
        & (df["calories"] > 0.0)
        & (df["proteins"] > 0.0)
    ].copy()
    return df_clean


def build_curated_items(df_clean: pd.DataFrame) -> List[FoodItem]:
    items: List[FoodItem] = []
    sub = df_clean[df_clean["id"].isin(CURATED_PRICES.keys())]
    for _, row in sub.iterrows():
        fid = int(row["id"])
        cat, price = CURATED_PRICES[fid]
        items.append(
            FoodItem(
                id=fid,
                name=str(row["name"]).strip(),
                category=cat,
                calories=float(row["calories"]),
                proteins=float(row["proteins"]),
                fat=float(row["fat"]),
                carbohydrate=float(row["carbohydrate"]),
                price=price,
                weight_unit=price // 100,
            )
        )
    return items


def build_benchmark_items(df_clean: pd.DataFrame, n: int, seed: int = 42) -> List[FoodItem]:
    rng = np.random.default_rng(seed)
    sample = df_clean.sample(n=min(n, len(df_clean)), random_state=seed)
    items: List[FoodItem] = []
    for _, row in sample.iterrows():
        raw_price = 1200 + row["proteins"] * 180 + row["calories"] * 4 + int(rng.integers(0, 6)) * 200
        price = int(round(min(max(raw_price, 1000), 15000) / 500.0) * 500)
        items.append(
            FoodItem(
                id=int(row["id"]),
                name=str(row["name"]).strip(),
                category="Umum",
                calories=float(row["calories"]),
                proteins=float(row["proteins"]),
                fat=float(row["fat"]),
                carbohydrate=float(row["carbohydrate"]),
                price=price,
                weight_unit=price // 100,
            )
        )
    return items


# DIVIDE AND CONQUER & DECREASE AND CONQUER (PRA-PEMROSESAN)

def merge_sort_items(items: List[FoodItem], key_fn, reverse: bool = False) -> List[FoodItem]:
    """Divide and Conquer: Merge Sort O(n log n)."""
    if len(items) <= 1:
        return items[:]
    mid = len(items) // 2
    left = merge_sort_items(items[:mid], key_fn, reverse)
    right = merge_sort_items(items[mid:], key_fn, reverse)
    return _merge(left, right, key_fn, reverse)


def _merge(left: List[FoodItem], right: List[FoodItem], key_fn, reverse: bool) -> List[FoodItem]:
    merged: List[FoodItem] = []
    i = j = 0
    while i < len(left) and j < len(right):
        kl, kr = key_fn(left[i]), key_fn(right[j])
        take_left = (kl >= kr) if reverse else (kl <= kr)
        if take_left:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


def binary_search_max_price(sorted_by_price: List[FoodItem], max_price: int) -> int:
    low, high = 0, len(sorted_by_price) - 1
    ans = -1
    while low <= high:
        mid = (low + high) // 2
        if sorted_by_price[mid].price <= max_price:
            ans = mid
            low = mid + 1
        else:
            high = mid - 1
    return ans + 1


# ALGORITMA OPTIMASI 0/1 KNAPSACK

def solve_brute_force(items: List[FoodItem], budget: int, timeout_sec: float = 8.0) -> SolverResult:
    t0 = time.perf_counter()
    n = len(items)
    if n > 22:
        return SolverResult("Brute Force", 0.0, 0.0, 0, [], float("nan"), 0, "SKIPPED (n > 22)")

    prices = [it.price for it in items]
    prots = [it.proteins for it in items]
    cals = [it.calories for it in items]

    best_protein = -1.0
    best_cal = 0.0
    best_cost = 0
    best_mask = 0
    nodes = 0
    timed_out = False

    def explore(idx: int, curr_cost: int, curr_prot: float, curr_cal: float, mask: int):
        nonlocal best_protein, best_cal, best_cost, best_mask, nodes, timed_out
        if timed_out:
            return
        nodes += 1
        if nodes % 100000 == 0 and (time.perf_counter() - t0) > timeout_sec:
            timed_out = True
            return
        if idx == n:
            if curr_cost <= budget and (curr_prot > best_protein or (math.isclose(curr_prot, best_protein) and curr_cost < best_cost)):
                best_protein = curr_prot
                best_cal = curr_cal
                best_cost = curr_cost
                best_mask = mask
            return
        explore(idx + 1, curr_cost + prices[idx], curr_prot + prots[idx], curr_cal + cals[idx], mask | (1 << idx))
        explore(idx + 1, curr_cost, curr_prot, curr_cal, mask)

    explore(0, 0, 0.0, 0.0, 0)
    chosen = [items[i] for i in range(n) if (best_mask >> i) & 1]
    dt = (time.perf_counter() - t0) * 1000.0
    status = "TIMEOUT" if timed_out else "OK"
    return SolverResult("Brute Force", round(best_protein, 2), round(best_cal, 2), best_cost, chosen, dt, nodes, status)


def solve_greedy(items: List[FoodItem], budget: int) -> SolverResult:
    t0 = time.perf_counter()
    sorted_items = merge_sort_items(items, key_fn=lambda x: x.proteins / x.price, reverse=True)

    chosen: List[FoodItem] = []
    total_cost = 0
    total_prot = 0.0
    total_cal = 0.0
    nodes = 0

    for it in sorted_items:
        nodes += 1
        if total_cost + it.price <= budget:
            chosen.append(it)
            total_cost += it.price
            total_prot += it.proteins
            total_cal += it.calories

    dt = (time.perf_counter() - t0) * 1000.0
    return SolverResult("Greedy (Ratio)", round(total_prot, 2), round(total_cal, 2), total_cost, chosen, dt, nodes)


def solve_backtracking(items: List[FoodItem], budget: int, timeout_sec: float = 5.0) -> SolverResult:
    t0 = time.perf_counter()
    n = len(items)
    if n > 300:
        return SolverResult("Backtracking", 0.0, 0.0, 0, [], float("nan"), 0, "SKIPPED (n > 300)")

    ordered = merge_sort_items(items, key_fn=lambda x: x.proteins / x.price, reverse=True)
    suffix_prot = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix_prot[i] = suffix_prot[i + 1] + ordered[i].proteins

    best_protein = 0.0
    best_cal = 0.0
    best_cost = 0
    best_taken: List[int] = []
    current_taken: List[int] = []
    nodes = 0
    timed_out = False

    def dfs(idx: int, curr_cost: int, curr_prot: float, curr_cal: float):
        nonlocal best_protein, best_cal, best_cost, best_taken, nodes, timed_out
        if timed_out:
            return
        nodes += 1
        if nodes % 50000 == 0 and (time.perf_counter() - t0) > timeout_sec:
            timed_out = True
            return

        if curr_prot > best_protein or (math.isclose(curr_prot, best_protein) and curr_cost < best_cost):
            best_protein = curr_prot
            best_cal = curr_cal
            best_cost = curr_cost
            best_taken = current_taken[:]

        if idx == n:
            return

        if curr_prot + suffix_prot[idx] <= best_protein:
            return

        if curr_cost + ordered[idx].price <= budget:
            current_taken.append(idx)
            dfs(idx + 1, curr_cost + ordered[idx].price, curr_prot + ordered[idx].proteins, curr_cal + ordered[idx].calories)
            current_taken.pop()

        dfs(idx + 1, curr_cost, curr_prot, curr_cal)

    old_limit = sys.getrecursionlimit()
    if old_limit < n + 100:
        sys.setrecursionlimit(n + 200)

    dfs(0, 0, 0.0, 0.0)
    dt = (time.perf_counter() - t0) * 1000.0
    chosen = [ordered[i] for i in best_taken]
    status = "TIMEOUT" if timed_out else "OK"
    return SolverResult("Backtracking", round(best_protein, 2), round(best_cal, 2), best_cost, chosen, dt, nodes, status)


def solve_branch_and_bound(items: List[FoodItem], budget: int, timeout_sec: float = 5.0) -> SolverResult:
    t0 = time.perf_counter()
    ordered = merge_sort_items(items, key_fn=lambda x: x.proteins / x.price, reverse=True)
    n = len(ordered)

    def calc_upper_bound(level: int, curr_cost: int, curr_prot: float) -> float:
        if curr_cost >= budget:
            return curr_prot
        ub = curr_prot
        rem_budget = budget - curr_cost
        j = level
        while j < n and ordered[j].price <= rem_budget:
            rem_budget -= ordered[j].price
            ub += ordered[j].proteins
            j += 1
        if j < n and rem_budget > 0:
            ub += (ordered[j].proteins / ordered[j].price) * rem_budget
        return ub

    best_prot = 0.0
    best_cal = 0.0
    best_cost = 0
    best_mask = 0
    nodes = 0

    root_ub = calc_upper_bound(0, 0, 0.0)
    pq = [(-root_ub, 0, 0, 0.0, 0.0, 0)]

    while pq:
        neg_ub, level, cost, prot, cal, mask = heapq.heappop(pq)
        ub = -neg_ub
        nodes += 1

        if nodes % 20000 == 0 and (time.perf_counter() - t0) > timeout_sec:
            dt = (time.perf_counter() - t0) * 1000.0
            chosen = [ordered[i] for i in range(n) if (best_mask >> i) & 1]
            return SolverResult("Branch & Bound", round(best_prot, 2), round(best_cal, 2), best_cost, chosen, dt, nodes, "TIMEOUT")

        if ub <= best_prot + 1e-9 or level == n:
            continue

        item = ordered[level]

        new_cost = cost + item.price
        if new_cost <= budget:
            new_prot = prot + item.proteins
            new_cal = cal + item.calories
            new_mask = mask | (1 << level)
            if new_prot > best_prot or (math.isclose(new_prot, best_prot) and new_cost < best_cost):
                best_prot = new_prot
                best_cal = new_cal
                best_cost = new_cost
                best_mask = new_mask
            ub_take = calc_upper_bound(level + 1, new_cost, new_prot)
            if ub_take > best_prot + 1e-9:
                heapq.heappush(pq, (-ub_take, level + 1, new_cost, new_prot, new_cal, new_mask))

        ub_skip = calc_upper_bound(level + 1, cost, prot)
        if ub_skip > best_prot + 1e-9:
            heapq.heappush(pq, (-ub_skip, level + 1, cost, prot, cal, mask))

    chosen = [ordered[i] for i in range(n) if (best_mask >> i) & 1]
    dt = (time.perf_counter() - t0) * 1000.0
    return SolverResult("Branch & Bound", round(best_prot, 2), round(best_cal, 2), best_cost, chosen, dt, nodes)


def solve_dynamic_programming(items: List[FoodItem], budget: int) -> SolverResult:
    t0 = time.perf_counter()
    n = len(items)
    W = budget // 100

    dp_prot = [[0.0] * (W + 1) for _ in range(n + 1)]
    keep = [[False] * (W + 1) for _ in range(n + 1)]
    states = n * (W + 1)

    for i in range(1, n + 1):
        it = items[i - 1]
        wt = it.weight_unit
        val = it.proteins
        row_prev = dp_prot[i - 1]
        row_curr = dp_prot[i]
        keep_row = keep[i]
        for w in range(W + 1):
            best_val = row_prev[w]
            if wt <= w:
                cand = row_prev[w - wt] + val
                if cand > best_val + 1e-9:
                    best_val = cand
                    keep_row[w] = True
            row_curr[w] = best_val

    chosen: List[FoodItem] = []
    w = W
    for i in range(n, 0, -1):
        if keep[i][w]:
            it = items[i - 1]
            chosen.append(it)
            w -= it.weight_unit

    chosen.reverse()
    total_prot = sum(x.proteins for x in chosen)
    total_cal = sum(x.calories for x in chosen)
    total_cost = sum(x.price for x in chosen)
    dt = (time.perf_counter() - t0) * 1000.0
    return SolverResult("Dynamic Programming", round(total_prot, 2), round(total_cal, 2), total_cost, chosen, dt, states)


# EKSPERIMEN UTAMA & VISUALISASI

def run_experiments(csv_path: str = "nutrition.csv"):
    df_raw = pd.read_csv(csv_path)
    df_clean = load_and_clean_dataset(csv_path)
    print(f"[Preprocessing] Data awal: {len(df_raw)} baris -> Data bersih: {len(df_clean)} baris "
          f"(membuang {len(df_raw) - len(df_clean)} baris anomali/0-protein).")

    curated_items = build_curated_items(df_clean)
    sorted_price = merge_sort_items(curated_items, key_fn=lambda x: x.price, reverse=False)
    affordable_count = binary_search_max_price(sorted_price, 3000)
    print(f"[Divide & Decrease] Dari {len(curated_items)} bahan kurasi, {affordable_count} bahan berharga <= Rp3.000/100g.")

    curated_df = pd.DataFrame([
        {
            "ID": it.id, "Nama_Bahan": it.name, "Kategori": it.category,
            "Harga_Rp_100g": it.price, "Kalori_kkal": it.calories,
            "Protein_g": it.proteins, "Lemak_g": it.fat, "Karbo_g": it.carbohydrate,
            "Rasio_Prot_Per_1000Rp": round(it.proteins / (it.price / 1000.0), 2)
        }
        for it in curated_items
    ])
    curated_df.to_csv("menu_kurasi_anak_kos.csv", index=False)

    budgets = [15000, 20000, 25000]
    exp1_rows = []
    subset_20 = curated_items[:20]

    print("\n=== EKSPERIMEN 1A: Head-to-Head 5 Algoritma (n=20 Bahan Populer) ===")
    for b in budgets:
        res_dp = solve_dynamic_programming(subset_20, b)
        res_bb = solve_branch_and_bound(subset_20, b)
        res_bt = solve_backtracking(subset_20, b)
        res_gr = solve_greedy(subset_20, b)
        res_bf = solve_brute_force(subset_20, b)

        opt_prot = res_dp.total_protein
        for r in [res_bf, res_gr, res_bt, res_bb, res_dp]:
            gap = ((opt_prot - r.total_protein) / opt_prot * 100.0) if opt_prot > 0 else 0.0
            exp1_rows.append({
                "Skenario": f"n=20, Budget Rp{b:,}",
                "Budget_Rp": b,
                "Algoritma": r.algorithm,
                "Protein_Total_g": r.total_protein,
                "Kalori_Total_kkal": r.total_calories,
                "Biaya_Total_Rp": r.total_cost,
                "Optimality_Gap_%": round(gap, 2),
                "Runtime_ms": round(r.runtime_ms, 4),
                "Nodes_or_States": r.nodes_visited,
                "Status": r.status,
                "Menu_Terpilih": ", ".join(x.name for x in r.selected_items),
            })

    exp1_df = pd.DataFrame(exp1_rows)
    exp1_df.to_csv("hasil_perbandingan_menu.csv", index=False)
    print(exp1_df[["Skenario", "Algoritma", "Protein_Total_g", "Biaya_Total_Rp", "Optimality_Gap_%", "Runtime_ms", "Nodes_or_States", "Status"]].to_string(index=False))

    print("\n=== EKSPERIMEN 1B: Menu Optimal Lengkap (Seluruh 34 Bahan Kurasi, Budget Rp20.000) ===")
    full_dp = solve_dynamic_programming(curated_items, 20000)
    full_gr = solve_greedy(curated_items, 20000)
    print(f"Dynamic Programming -> Protein: {full_dp.total_protein}g | Kalori: {full_dp.total_calories} kkal | Biaya: Rp{full_dp.total_cost:,}")
    for it in full_dp.selected_items:
        print(f"  - {it.name} ({it.category}): Rp{it.price:,} | {it.proteins}g prot | {it.calories} kkal")
    print(f"Greedy Ratio        -> Protein: {full_gr.total_protein}g | Kalori: {full_gr.total_calories} kkal | Biaya: Rp{full_gr.total_cost:,}")

    print("\n=== EKSPERIMEN 2: Benchmark Skalabilitas Kompleksitas (N = 10 s.d. 1000) ===")
    n_sizes = [10, 14, 16, 18, 20, 30, 50, 100, 250, 500, 1000]
    bench_budget = 25000
    bench_rows = []

    for n in n_sizes:
        b_items = build_benchmark_items(df_clean, n=n, seed=42)
        r_dp = solve_dynamic_programming(b_items, bench_budget)
        r_gr = solve_greedy(b_items, bench_budget)
        r_bb = solve_branch_and_bound(b_items, bench_budget, timeout_sec=5.0)
        r_bt = solve_backtracking(b_items, bench_budget, timeout_sec=5.0) if n <= 50 else SolverResult("Backtracking", 0, 0, 0, [], float("nan"), 0, "SKIPPED (Eksponensial)")
        r_bf = solve_brute_force(b_items, bench_budget, timeout_sec=8.0) if n <= 20 else SolverResult("Brute Force", 0, 0, 0, [], float("nan"), 0, "SKIPPED (Eksponensial)")

        opt_p = r_dp.total_protein
        for r in [r_bf, r_bt, r_bb, r_gr, r_dp]:
            gap = ((opt_p - r.total_protein) / opt_p * 100.0) if (r.status == "OK" and opt_p > 0) else float("nan")
            bench_rows.append({
                "N": n,
                "Algoritma": r.algorithm,
                "Runtime_ms": round(r.runtime_ms, 4) if not math.isnan(r.runtime_ms) else np.nan,
                "Nodes_or_States": r.nodes_visited,
                "Protein_g": r.total_protein if r.status == "OK" else np.nan,
                "Optimality_Gap_%": round(gap, 2) if not math.isnan(gap) else np.nan,
                "Status": r.status,
            })

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv("hasil_benchmark_skalabilitas.csv", index=False)
    print(bench_df.pivot(index="N", columns="Algoritma", values="Runtime_ms").to_string())
    print("\nNodes Visited (N <= 20):")
    print(bench_df[bench_df["N"] <= 20].pivot(index="N", columns="Algoritma", values="Nodes_or_States").to_string())

    # GRAFIK 1: Runtime Comparison
    plt.figure(figsize=(8.5, 5.0), dpi=300)
    styles = {
        "Brute Force": ("#d62728", "o", "-"),
        "Backtracking": ("#ff7f0e", "s", "--"),
        "Branch & Bound": ("#2ca02c", "^", "-."),
        "Dynamic Programming": ("#1f77b4", "D", "-"),
        "Greedy (Ratio)": ("#9467bd", "v", ":"),
    }
    for alg, (color, marker, ls) in styles.items():
        sub = bench_df[(bench_df["Algoritma"] == alg) & (bench_df["Status"] == "OK")]
        if not sub.empty:
            plt.plot(sub["N"], sub["Runtime_ms"], label=alg, color=color, marker=marker, linestyle=ls, linewidth=2, markersize=6)

    plt.yscale("log")
    plt.xscale("log")
    plt.xlabel("Ukuran Input / Jumlah Bahan Pangan (N) [Skala Log]", fontsize=10, fontweight="bold")
    plt.ylabel("Waktu Eksekusi (ms) [Skala Log]", fontsize=10, fontweight="bold")
    plt.title("Perbandingan Kompleksitas Waktu Empiris 5 Algoritma (Budget Rp25.000)", fontsize=11, fontweight="bold")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig("grafik_runtime_kompleksitas.png", dpi=300)
    plt.close()

    # GRAFIK 2: Efisiensi Pruning (Nodes Visited) pada N=10..20
    sub_nodes = bench_df[(bench_df["N"] <= 20) & (bench_df["Algoritma"].isin(["Brute Force", "Backtracking", "Branch & Bound"])) & (bench_df["Status"] == "OK")]
    pivot_nodes = sub_nodes.pivot(index="N", columns="Algoritma", values="Nodes_or_States")
    pivot_nodes[["Brute Force", "Backtracking", "Branch & Bound"]].plot(
        kind="bar", figsize=(8.5, 4.8), color=["#d62728", "#ff7f0e", "#2ca02c"], edgecolor="black", linewidth=0.6
    )
    plt.yscale("log")
    plt.xlabel("Jumlah Bahan Pangan (N)", fontsize=10, fontweight="bold")
    plt.ylabel("Jumlah Node / Ruang Status Dievaluasi [Log]", fontsize=10, fontweight="bold")
    plt.title("Efektivitas Pemangkasan Ruang Pencarian (Pruning)", fontsize=11, fontweight="bold")
    plt.xticks(rotation=0)
    plt.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig("grafik_nodes_pruning.png", dpi=300)
    plt.close()
    print("\nSemua file CSV dan grafik PNG (300 DPI) berhasil disimpan.")


if __name__ == "__main__":
    run_experiments("nutrition.csv")
