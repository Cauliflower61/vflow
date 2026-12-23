"""CPU preparation threads feeding a shared queue of persistent GPU workers."""

import logging
import os
from abc import ABC, abstractmethod
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice
from queue import Empty, Full

import torch
import torch.multiprocessing as mp

logger = logging.getLogger(__name__)


class CPUGPUTask(ABC):
    def __init__(self, *, num_gpus: int, cpu_workers: int, queue_size: int):
        self.num_gpus = num_gpus
        self.cpu_workers = cpu_workers
        self.queue_size = queue_size

    @abstractmethod
    def iter_jobs(self):
        """Return jobs to process; filter already completed jobs here."""

    @abstractmethod
    def prepare(self, job):
        """Run in CPU threads. Return a CPU payload, or None to skip the job."""

    @abstractmethod
    def setup_gpu(self, gpu_id):
        """Load worker-local models once. self.device is already set."""

    @abstractmethod
    def process(self, item):
        """Process and save one prepared job in its GPU worker."""

    def _check_workers(self, workers):
        failed = [
            (worker.pid, worker.exitcode)
            for worker in workers
            if worker.exitcode not in (None, 0)
        ]
        if failed:
            raise RuntimeError(f"GPU worker failed (pid, exitcode): {failed}")

    def _put(self, queue, item, stop, workers):
        while not stop.is_set():
            self._check_workers(workers)
            try:
                queue.put(item, timeout=0.1)
                return True
            except Full:
                pass
        return False

    def _produce(self, jobs, queue, stop, workers):
        skipped = 0
        with ThreadPoolExecutor(max_workers=self.cpu_workers) as pool:
            pending = {
                pool.submit(self.prepare, job)
                for job in islice(jobs, self.cpu_workers * 2)
            }
            while pending and not stop.is_set():
                self._check_workers(workers)
                done, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                for future in done:
                    item = future.result()
                    if item is None:
                        skipped += 1
                    elif not self._put(queue, item, stop, workers):
                        break
                    job = next(jobs, None)
                    if job is not None:
                        pending.add(pool.submit(self.prepare, job))
            for future in pending:
                future.cancel()
        return skipped

    def _consume(self, gpu_id, queue, stop, processed):
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
        )
        torch.set_num_threads(1)
        try:
            self.device = torch.device(f"cuda:{gpu_id}")
            torch.cuda.set_device(self.device)
            self.setup_gpu(gpu_id)
            count = 0
            while not stop.is_set():
                try:
                    item = queue.get(timeout=0.2)
                except Empty:
                    continue
                if item is None:
                    break
                self.process(item)
                with processed.get_lock():
                    processed.value += 1
                count += 1
                del item
            logger.info("GPU %s: processed %s jobs", gpu_id, count)
        except BaseException:
            stop.set()
            raise

    def run(self):
        if int(os.environ.get("WORLD_SIZE", "1")) > 1 and "LOCAL_RANK" in os.environ:
            raise ValueError(
                "Use a single python process; this task creates its own GPU workers."
            )
        jobs = iter(self.iter_jobs())
        context = mp.get_context("spawn")
        queue, stop, processed = (
            context.Queue(maxsize=self.queue_size),
            context.Event(),
            context.Value("q", 0),
        )
        workers = [
            context.Process(
                target=self._consume, args=(gpu_id, queue, stop, processed), daemon=True
            )
            for gpu_id in range(self.num_gpus)
        ]
        try:
            for worker in workers:
                worker.start()
            skipped = self._produce(jobs, queue, stop, workers)
            for _ in workers:
                if not self._put(queue, None, stop, workers):
                    break
            for worker in workers:
                while worker.is_alive():
                    worker.join(timeout=0.2)
                    self._check_workers(workers)
                    if stop.is_set():
                        raise RuntimeError(
                            "GPU worker failed; see its traceback above."
                        )
            self._check_workers(workers)
        finally:
            stop.set()
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
            for worker in workers:
                if worker.pid is not None:
                    worker.join()
            queue.cancel_join_thread()
            queue.close()
        return {"processed": processed.value, "skipped": skipped}
