"""Median single-query latency with warm-up and GPU synchronisation."""
import statistics
import time

import torch


def median_ms(fn, inputs, warmup=20):
    for item in inputs[:warmup]:
        fn(item)
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    times = []
    for item in inputs:
        sync()
        start = time.perf_counter()
        fn(item)
        sync()
        times.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(times)
