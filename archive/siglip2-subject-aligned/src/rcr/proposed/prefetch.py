"""Bounded CPU batch preparation."""

from concurrent.futures import ThreadPoolExecutor


class OrderedPrefetch:
    """Prepare at most one future batch; propagate errors and join on every exit."""

    def __init__(self, inputs, prepare, *, enabled):
        self.inputs = inputs
        self.prepare = prepare
        self.pool = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="rcr-prefetch")
            if enabled
            else None
        )

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None

    def __iter__(self):
        if self.pool is None:
            for row in self.inputs:
                yield self.prepare(row)
            return
        iterator = iter(self.inputs)
        try:
            row = next(iterator)
        except StopIteration:
            self.close()
            return
        pending = self.pool.submit(self.prepare, row)
        try:
            while pending is not None:
                result = pending.result()
                try:
                    row = next(iterator)
                except StopIteration:
                    pending = None
                else:
                    pending = self.pool.submit(self.prepare, row)
                yield result
        finally:
            self.close()
