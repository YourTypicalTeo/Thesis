import csv
from pathlib import Path
import matplotlib.pyplot as plt

CSV_PATH = Path(__file__).resolve().parent / "benchmark_results.csv"
OUT_DIR = Path(__file__).resolve().parent / "plots"
OUT_DIR.mkdir(exist_ok=True)


def load_results():
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_read_vs_write(data):
    ids = [r["id"] for r in data]
    reads = [int(r["read"]) for r in data]
    writes = [int(r["write"]) for r in data]

    x = range(len(ids))
    plt.figure(figsize=(10, 5))
    plt.bar(x, reads, width=0.4, label="Diagnostic Reads", align="center")
    plt.bar(x, writes, width=0.4, bottom=reads, label="Remediation Writes", align="center")
    plt.xticks(x, ids)
    plt.ylabel("Number of Tool Calls")
    plt.xlabel("Benchmark Scenario (Multi-Topology Suite)")
    plt.title("Agent Reasoning Turns: Diagnostic Reads vs. Remediation Writes")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig1_reads_vs_writes.png", dpi=300)
    plt.close()


def plot_execution_time(data):
    ids = [r["id"] for r in data]
    times = [float(r["time"]) for r in data]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(ids, times, width=0.5)
    plt.ylabel("Execution Time / MTTR (seconds)")
    plt.xlabel("Benchmark Scenario")
    plt.title("Mean Time To Remediate (MTTR) Across Scenarios (qwen2.5:7b)")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    for bar, t in zip(bars, times):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{t:.1f}s", ha="center", fontsize=9)
    plt.ylim(0, max(times) * 1.18)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig2_mttr_execution_time.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    results = load_results()
    plot_read_vs_write(results)
    plot_execution_time(results)
    print(f"[+] Saved thesis figures to: {OUT_DIR}")