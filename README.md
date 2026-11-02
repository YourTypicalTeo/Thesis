# Autonomous LLM-Based AI Agent for Automated Network Management and Troubleshooting

**Undergraduate Thesis**  
**Author:** Theodoros Skondras  
**Institution:** Harokopio University of Athens — Department of Informatics and Telematics  

---

## Overview
This repository contains the implementation and experimental evaluation suite for an **Autonomous Network Operations Center (NOC) AI Agent**. Built on **LangGraph**, **Ollama (`qwen2.5:7b`)**, and **Mininet**, the system translates high-level natural language intents and incident reports into safe, closed-loop Layer-2 and Layer-3 diagnostic and remediation actions.

### Key Architectural Features
- **100% Topology-Agnostic Introspection:** Dynamically discovers hosts, routers (`ip_forward=1`), unmanaged Open vSwitch bridges, link-layer peers, and subnet topology at runtime without hardcoded hostnames or IP plans.
- **Stateful LangGraph Workflow with Verification Gate:** Prevents premature termination by automatically verifying end-to-end ICMP reachability (`0% packet loss`) before completing a task.
- **Anti-Loop Working Memory & Semantic Guardrails:** Prevents repetitive tool loops, protects directly connected router subnets, shields L2 switches from invalid L3 modifications, and blocks destructive actions during recovery.
- **AION-NOC Web Dashboard (`noc_dashboard.py`):** A FastAPI + Server-Sent Events (SSE) single-page application featuring a live SVG topology map, kernel routing table inspector, one-click fault injection (`F0–F7`, `G1–G2`), dark/light theme switcher, and real-time agent reasoning stream.

---

## Project Structure
```text
llm-network-agent/
├── agent/
│   └── network_agent.py          # Stateful LangGraph agent & Verification Gate
├── tools/
│   └── network_tools.py          # Topology-agnostic diagnostic/remediation tools & Guardrails
├── topologies/
│   └── multi_router_topo.py      # Reference 2-LAN, 2-Router Mininet topology (10.0.x.x)
├── experiments/
│   ├── fault_injector.py         # Fault injection suite (F1-F7)
│   ├── run_benchmarks.py         # Automated multi-topology benchmark runner (F0-F7, G1-G2)
│   ├── generate_plots.py         # Matplotlib chart generator for thesis figures
│   └── benchmark_results.csv     # Experimental evaluation results (10/10 PASS)
├── noc_dashboard.py              # FastAPI + SSE Real-Time Web NOC Interface
├── interactive_noc_chat.py       # Interactive CLI NOC Assistant
└── requirements.txt              # Python dependencies
