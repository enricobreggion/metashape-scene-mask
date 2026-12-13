"""Bound the number of resident view buffers on both live and cached paths."""

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor


def view_workers(config):
    if not config.preprocess_workers or config.gpu_batch_size == 1:
        return 1
    cores = os.cpu_count() or 1
    return min(4, max(1, (cores - 1) // 2))


def ordered_map(function, items, workers):
    if workers == 1:
        yield from map(function, items)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        try:
            for item in items:
                pending.append(pool.submit(function, item))
                if len(pending) >= workers:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()
