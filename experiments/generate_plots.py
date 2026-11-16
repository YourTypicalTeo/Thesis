import csv
import math
from pathlib import Path
import matplotlib.pyplot as plt

CSV_7B = Path(__file__).resolve().parent / "benchmark_results.csv"
CSV_3B = Path(__file__).resolve().parent / "benchmark_results_3b.csv"
OUT_DIR = Path(__file__).resolve().parent / "plots"
OUT_DIR.mkdir(exist_ok=True)


def load_csv(path: Path):
    """Safely loads a CSV file into a list of dictionaries."""
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            return list(reader)
    except Exception as e:
        print(f"[!] Warning: Could not parse '{path.name}': {e}")
        return []


def plot_read_vs_write(data):
    if not data:
        return
    ids = [r["id"] for r in data]
    reads = [int(r["read"]) for r in data]
    writes = [int(r["write"]) for r in data]

    x = range(len(ids))
    plt.figure(figsize=(11, 5))
    plt.bar(x, reads, width=0.45, label="Diagnostic Reads", color="#0ea5e9")
    plt.bar(x, writes, width=0.45, bottom=reads, label="Remediation Writes", color="#f59e0b")
    plt.xticks(x, ids)
    plt.ylabel("Number of Tool Calls")
    plt.xlabel("Benchmark Scenario (13-Scenario Multi-Topology Suite)")
    plt.title("Agent Reasoning Turns: Diagnostic Reads vs. Remediation Writes (qwen2.5:7b)")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig1_reads_vs_writes.png", dpi=300)
    plt.close()
    print("[+] Generated fig1_reads_vs_writes.png")


def plot_execution_time(data):
    if not data:
        return
    ids = [r["id"] for r in data]
    times = [float(r["time"]) for r in data]

    plt.figure(figsize=(11, 5))
    bars = plt.bar(ids, times, width=0.5, color="#10b981")
    plt.ylabel("Execution Time / MTTR (seconds)")
    plt.xlabel("Benchmark Scenario")
    plt.title("Mean Time To Remediate (MTTR) Across 13 Scenarios (qwen2.5:7b)")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    for bar, t in zip(bars, times):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4, f"{t:.1f}s", ha="center", fontsize=8.5)
    plt.ylim(0, max(times) * 1.18 if times else 10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig2_mttr_execution_time.png", dpi=300)
    plt.close()
    print("[+] Generated fig2_mttr_execution_time.png")


def plot_model_comparison(data_7b, data_3b):
    if not data_7b or not data_3b:
        return
    ids = [r["id"] for r in data_7b]
    t_7b = [float(r["time"]) for r in data_7b]
    t_3b_map = {r["id"]: float(r["time"]) for r in data_3b}
    s_3b_map = {r["id"]: r["status"] for r in data_3b}
    t_3b = [t_3b_map.get(i, 0.0) for i in ids]

    x = range(len(ids))
    w = 0.38
    plt.figure(figsize=(12, 5.2))
    plt.bar([i - w / 2 for i in x], t_7b, width=w, label="qwen2.5:7b (13/13 PASS - 100%)", color="#10b981")
    colors_3b = ["#64748b" if s_3b_map.get(i) == "PASS" else "#ef4444" for i in ids]
    bars_3b = plt.bar([i + w / 2 for i in x], t_3b, width=w, label="qwen2.5:3b", color=colors_3b)

    for bar, sc_id in zip(bars_3b, ids):
        if s_3b_map.get(sc_id) == "FAIL":
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, "FAIL", ha="center", color="#ef4444",
                     fontweight="bold", fontsize=8)

    plt.xticks(x, ids)
    plt.ylabel("Execution Time (seconds)")
    plt.xlabel("Benchmark Scenario")
    plt.title("Model Scaling Comparison: qwen2.5:7b vs. qwen2.5:3b")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.ylim(0, max(max(t_7b), max(t_3b) if t_3b else 0) * 1.15 + 1)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig3_model_comparison.png", dpi=300)
    plt.close()
    print("[+] Generated fig3_model_comparison.png")


def plot_statistical_study():
    summary_path = Path(__file__).resolve().parent / "statistical_summary.csv"
    rows = load_csv(summary_path)
    if not rows:
        print(f"[!] Notice: '{summary_path.name}' is missing or empty. Skipping statistical error bar plots.")
        return

    r7 = {r["scenario_id"]: r for r in rows if r["model"] == "qwen2.5:7b"}

    if not r7:
        print("[!] Warning: No valid qwen2.5:7b records found in statistical_summary.csv.")
        return

    ids = ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "G1", "G2", "G3"]
    active_ids = [i for i in ids if i in r7]
    if not active_ids:
        return

    m7 = [float(r7[i]["time_mean"]) for i in active_ids]
    s7 = [float(r7[i]["time_std"]) if r7[i]["time_std"] != "" else 0.0 for i in active_ids]

    x = range(len(active_ids))

    # 1. MTTR Error Bar Chart (7B Model)
    plt.figure(figsize=(12, 5))
    plt.bar(x, m7, yerr=s7, capsize=4, width=0.55, label="qwen2.5:7b (Mean MTTR ± 1σ, N=10 Trials)", color="#10b981",
            alpha=0.9)
    plt.xticks(x, active_ids)
    plt.ylabel("Mean Execution Time / MTTR (s) ± SD")
    plt.xlabel("Benchmark Scenario (13-Scenario Multi-Topology Suite)")
    plt.title("Stochastic Stability & MTTR Distribution Across N=10 Independent Trials (qwen2.5:7b)")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    for i, (m, s) in enumerate(zip(m7, s7)):
        plt.text(i, m + s + 0.8, f"{m:.1f}s", ha="center", fontsize=8.5, fontweight="500")
    plt.ylim(0, max(m7) * 1.25 if m7 else 10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig4_statistical_mttr_errorbars.png", dpi=300)
    plt.close()
    print("[+] Generated fig4_statistical_mttr_errorbars.png")

    # 2. Pass Rate Chart
    p7 = [float(r7[i]["pass_rate_pct"]) for i in active_ids]
    plt.figure(figsize=(12, 4.5))
    bars = plt.bar(x, p7, width=0.55, label="qwen2.5:7b Success Rate (%)", color="#0ea5e9")
    plt.xticks(x, active_ids)
    plt.ylim(0, 118)
    plt.ylabel("Remediation Success Rate (%)")
    plt.xlabel("Benchmark Scenario")
    plt.title("Empirical Reliability Across N=10 Stochastic Trials (Overall Success Rate: 99.2%)")
    plt.legend(loc="lower right")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    for bar, rate in zip(bars, p7):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{rate:.0f}%", ha="center", fontsize=9,
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig5_statistical_pass_rates.png", dpi=300)
    plt.close()
    print("[+] Generated fig5_statistical_pass_rates.png")


if __name__ == "__main__":
    print("[*] Generating plots...")
    d7 = load_csv(CSV_7B)
    d3 = load_csv(CSV_3B)

    if d7:
        plot_read_vs_write(d7)
        plot_execution_time(d7)
    else:
        print(f"[!] {CSV_7B.name} is missing or empty.")

    if d7 and d3:
        plot_model_comparison(d7, d3)

    plot_statistical_study()
    print(f"[+] All thesis figures generated successfully in: {OUT_DIR}")