import psutil
from prometheus_client import Counter, Histogram, Gauge

REQUEST_COUNT = Counter(
    "request_count_total",
    "Total inference requests"
)

REQUEST_LATENCY = Histogram(
    "request_latency_seconds",
    "Inference request latency"
)

THROUGHPUT = Counter(
    "throughput_total",
    "Inference throughput"
)

CPU_USAGE = Gauge(
    "cpu_usage_percent",
    "CPU usage percent"
)

MEMORY_USAGE = Gauge(
    "memory_usage_percent",
    "Memory usage percent"
)


def update_system_metrics():
    CPU_USAGE.set(psutil.cpu_percent())
    MEMORY_USAGE.set(psutil.virtual_memory().percent)
