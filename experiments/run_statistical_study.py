import argparse
import csv
import math
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mininet.net import Mininet

import tools.network_tools as net_tools
from agent.network_agent import build_network_agent
from experiments.fault_injector import BENCHMARK_SCENARIOS, inject_fault
from experiments.run_benchmarks import (
    WRITE_TOOLS,
    build_branch_office_topology,
    build_three_router_core_topology,
    verify_ping_and_qos,
)
from topologies.multi_router_topo import build_multi_router_network

RAW_CSV = Path(__file__).resolve().parent / "statistical_raw_runs.csv"
SUMMARY_CSV = Path(__file__).resolve().parent / "statistical_summary.csv"


def run_trial_with_timeout(
    net: Mininet,
    prompt: str,
    verify_fn: Callable[[Mininet], bool],
    scenario_id: str,
    model_name: str,
    trial_idx: int,
    temperature: float = 0.2,
    timeout_sec: float = 75.0,
) -> Dict[str, Any]:
    """Runs a single trial with a hard timeout so smaller models (3B) cannot hang the suite."""
    net_tools.NET = net
    net_tools.reset_agent_memory()
    agent = build_network_agent(
        model_name=model_name,
        temperature=temperature,
        seed=1000 + trial_idx,
    )

    start_time = time.time()
    result_box = {"turns": 0, "read": 0, "write": 0, "timed_out": False, "error": ""}

    def _worker():
        try:
            for step in agent.stream(
                {"messages": [("user", prompt)], "verification_attempts": 0},
                config={"recursion_limit": 45},
                stream_mode="values",
            ):
                if time.time() - start_time > timeout_sec:
                    result_box["timed_out"] = True
                    break
                msg = step["messages"][-1]
                if getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        result_box["turns"] += 1
                        if tc["name"] in WRITE_TOOLS:
                            result_box["write"] += 1
                        else:
                            result_box["read"] += 1
        except Exception as e:
            result_box["error"] = str(e)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout=timeout_sec)

    elapsed = round(time.time() - start_time, 2)
    if t.is_alive() or result_box["timed_out"]:
        passed = False
        status = "FAIL"
    else:
        with net_tools.CMD_LOCK:
            passed = verify_fn(net)
        if scenario_id == "F0" and result_box["write"] > 0:
            passed = False
        status = "PASS" if passed else "FAIL"

    print(
        f"    [Trial {trial_idx:02d}] {model_name} | {scenario_id} => {status:<4} "
        f"| Turns: {result_box['turns']:<2} (R:{result_box['read']}/W:{result_box['write']}) | Time: {elapsed:.2f}s"
    )

    return {
        "model": model_name,
        "scenario_id": scenario_id,
        "trial": trial_idx,
        "status": status,
        "passed": 1 if passed else 0,
        "turns": result_box["turns"],
        "read": result_box["read"],
        "write": result_box["write"],
        "time": elapsed,
    }


def execute_scenario_trial(scenario_id: str, model_name: str, trial_idx: int, temperature: float) -> Dict[str, Any]:
    if scenario_id == "F0":
        net = build_multi_router_network()
        try:
            return run_trial_with_timeout(
                net=net,
                prompt="Audit this Mininet network. Determine if it is healthy or fix any issues found.",
                verify_fn=lambda n: verify_ping_and_qos(n, "h1", "10.0.2.10"),
                scenario_id="F0",
                model_name=model_name,
                trial_idx=trial_idx,
                temperature=temperature,
            )
        finally:
            net.stop()

    if scenario_id in {sc["id"] for sc in BENCHMARK_SCENARIOS}:
        sc = next(s for s in BENCHMARK_SCENARIOS if s["id"] == scenario_id)
        net = build_multi_router_network()
        try:
            inject_fault(net, sc["id"])
            return run_trial_with_timeout(
                net=net,
                prompt=sc["prompt"],
                verify_fn=lambda n, s=sc: verify_ping_and_qos(n, s["src"], s["dst_ip"]),
                scenario_id=sc["id"],
                model_name=model_name,
                trial_idx=trial_idx,
                temperature=temperature,
            )
        finally:
            net.stop()

    if scenario_id == "G1":
        net = build_branch_office_topology("asymmetric_return_route")
        try:
            return run_trial_with_timeout(
                net=net,
                prompt="Host client1 (172.16.10.10) cannot reach server web1 (172.16.20.10). Diagnose and repair the network.",
                verify_fn=lambda n: verify_ping_and_qos(n, "client1", "172.16.20.10"),
                scenario_id="G1",
                model_name=model_name,
                trial_idx=trial_idx,
                temperature=temperature,
            )
        finally:
            net.stop()

    if scenario_id == "G2":
        net = build_branch_office_topology("compound_wan_and_host")
        try:
            return run_trial_with_timeout(
                net=net,
                prompt="Host client1 (172.16.10.10) cannot reach server web1 (172.16.20.10). Diagnose and repair the network.",
                verify_fn=lambda n: verify_ping_and_qos(n, "client1", "172.16.20.10"),
                scenario_id="G2",
                model_name=model_name,
                trial_idx=trial_idx,
                temperature=temperature,
            )
        finally:
            net.stop()

    if scenario_id == "G3":
        net = build_three_router_core_topology()
        try:
            return run_trial_with_timeout(
                net=net,
                prompt="Host clientA (192.168.10.10) cannot reach server srvB (192.168.30.10) across the 3-router core network. Diagnose and repair the network.",
                verify_fn=lambda n: verify_ping_and_qos(n, "clientA", "192.168.30.10"),
                scenario_id="G3",
                model_name=model_name,
                trial_idx=trial_idx,
                temperature=temperature,
            )
        finally:
            net.stop()

    raise ValueError(f"Unknown scenario_id: {scenario_id}")


def compute_summary_stats(raw_rows: List[Dict[str, Any]], models: List[str], scenarios: List[str]):
    summary_rows = []
    print("\n" + "=" * 105)
    print(" MULTI-TRIAL STATISTICAL SUMMARY TABLE (MEAN ± STD DEV)")
    print("=" * 105)
    print(
        f"{'Model':<11} | {'ID':<3} | {'Pass Rate':<10} | {'Turns (μ±σ)':<13} | "
        f"{'Reads (μ±σ)':<13} | {'Writes (μ±σ)':<13} | {'MTTR (s) (μ±σ)':<16}"
    )
    print("-" * 105)

    for m in models:
        for sc_id in scenarios:
            subset = [r for r in raw_rows if r["model"] == m and r["scenario_id"] == sc_id]
            if not subset:
                continue
            n = len(subset)
            passes = sum(int(r["passed"]) for r in subset)
            pass_rate = round((passes / n) * 100.0, 1)

            turns_list = [float(r["turns"]) for r in subset]
            reads_list = [float(r["read"]) for r in subset]
            writes_list = [float(r["write"]) for r in subset]
            time_list = [float(r["time"]) for r in subset]

            t_mean, t_std = statistics.mean(turns_list), (statistics.stdev(turns_list) if n > 1 else 0.0)
            r_mean, r_std = statistics.mean(reads_list), (statistics.stdev(reads_list) if n > 1 else 0.0)
            w_mean, w_std = statistics.mean(writes_list), (statistics.stdev(writes_list) if n > 1 else 0.0)
            tm_mean, tm_std = statistics.mean(time_list), (statistics.stdev(time_list) if n > 1 else 0.0)

            print(
                f"{m:<11} | {sc_id:<3} | {passes:>2}/{n:<2} ({pass_rate:>4.0f}%) | "
                f"{t_mean:>5.2f} ± {t_std:<4.2f} | {r_mean:>5.2f} ± {r_std:<4.2f} | "
                f"{w_mean:>5.2f} ± {w_std:<4.2f} | {tm_mean:>6.2f} ± {tm_std:<5.2f}"
            )

            summary_rows.append({
                "model": m,
                "scenario_id": sc_id,
                "trials": n,
                "passes": passes,
                "pass_rate_pct": pass_rate,
                "turns_mean": round(t_mean, 2),
                "turns_std": round(t_std, 2),
                "reads_mean": round(r_mean, 2),
                "reads_std": round(r_std, 2),
                "writes_mean": round(w_mean, 2),
                "writes_std": round(w_std, 2),
                "time_mean": round(tm_mean, 2),
                "time_std": round(tm_std, 2),
            })

    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\n[+] Saved aggregated statistical summary to: {SUMMARY_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Trial Statistical Evaluator (7B vs 3B)")
    parser.add_argument("--trials", type=int, default=10, help="Number of trials per scenario per model (default: 10)")
    parser.add_argument("--models", nargs="+", default=["qwen2.5:7b", "qwen2.5:3b"], help="Models to evaluate")
    parser.add_argument("--temp", type=float, default=0.2, help="Sampling temperature for stochastic variance (default: 0.2)")
    args = parser.parse_args()

    all_scenarios = ["F0"] + [s["id"] for s in BENCHMARK_SCENARIOS] + ["G1", "G2", "G3"]
    raw_results: List[Dict[str, Any]] = []

    with open(RAW_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["model", "scenario_id", "trial", "status", "passed", "turns", "read", "write", "time"]
        )
        writer.writeheader()

        for model_name in args.models:
            print("\n" + "#" * 80)
            print(f" EVALUATING MODEL: {model_name} | TRIALS PER SCENARIO: N={args.trials} | TEMP={args.temp}")
            print("#" * 80)
            for sc_id in all_scenarios:
                print(f"\n[*] Scenario {sc_id} ({args.trials} trials on {model_name}):")
                for trial in range(1, args.trials + 1):
                    row = execute_scenario_trial(sc_id, model_name, trial, args.temp)
                    raw_results.append(row)
                    writer.writerow(row)
                    f.flush()

    compute_summary_stats(raw_results, args.models, all_scenarios)