import os
import platform
import asyncio
import logging
import psutil
import pynvml

logger = logging.getLogger(__name__)


class DynamicHardwareSemaphore:
    """
    Адаптивный семафор, который пересчитывает допустимое число параллельных
    агентов перед запуском каждой новой задачи из очереди.

    Исправления:
      - __aexit__ принимает (exc_type, exc_val, exc_tb) — иначе deadlock;
      - _active_workers гарантированно уменьшается даже при исключении;
      - pynvml корректно инициализируется/освобождается через try/finally;
      - пересчёт лимита не выполняется на каждого проснувшегося (кэш + throttling);
      - мягче пороги по памяти, чтобы не скатываться в лимит 1 на нормальной машине;
      - добавлен таймаут ожидания, чтобы задача не висела вечно;
      - поддержка отмены (CancelledError) без утечки счётчика.
    """

    def __init__(
        self,
        initial_limit: int = 1,
        min_limit: int = 1,
        max_cap: int = 6,
        wait_timeout: float | None = 300.0,
        recompute_interval: float = 1.0,
    ):
        self._current_limit = initial_limit
        self._min_limit = min_limit
        self._max_cap = max_cap
        self._active_workers = 0
        self._condition = asyncio.Condition()

        # Таймаут ожидания слота (сек). None — ждать бесконечно.
        self._wait_timeout = wait_timeout
        # Как часто пересчитывать лимит, если память могла измениться.
        self._recompute_interval = recompute_interval
        self._last_recompute_ts = 0.0

    # ------------------------------------------------------------------ #
    #  Определение безопасного лимита
    # ------------------------------------------------------------------ #

    def _compute_safe_limit(self) -> int:
        system = platform.system()
        machine = platform.machine().lower()
        mem = psutil.virtual_memory()
        available_gb = mem.available / (1024 ** 3)
        total_gb = mem.total / (1024 ** 3)

        # 1. Apple Silicon (MacBook Air/Pro M1–M5)
        if system == "Darwin" and ("arm" in machine or "aarch64" in machine):
            # На macOS percent часто высокий из-за кэша — ориентируемся
            # в первую очередь на available_gb.
            if available_gb < 2.0 or mem.percent > 92.0:
                return 1

            if total_gb <= 16:
                if available_gb < 4.0 or mem.percent > 88.0:
                    return 2
                # 16 GB: обычно 2–3 воркера
                return max(1, min(int(available_gb // 2.0), 3, self._max_cap))

            # >16 GB: оставляем запас ~4.5 GB системе
            usable = max(0.0, available_gb - 4.5)
            return max(1, min(int(usable // 1.5), 4, self._max_cap))

        # 2. Дискретная NVIDIA GPU (Linux / Windows)
        try:
            pynvml.nvmlInit()
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                free_vram_gb = (
                    pynvml.nvmlDeviceGetMemoryInfo(handle).free / (1024 ** 3)
                )
            finally:
                pynvml.nvmlShutdown()

            if free_vram_gb < 1.5:
                return 1
            usable_vram = free_vram_gb - 1.0
            return max(1, min(int(usable_vram // 1.5), self._max_cap))
        except Exception as e:
            # Нет NVIDIA / NVML недоступен — идём в CPU-ветку
            logger.debug("NVML недоступен, fallback на CPU: %s", e)

        # 3. CPU-only ПК
        cpu_cores = os.cpu_count() or 2
        if available_gb < 2.0 or mem.percent > 92.0:
            return 1

        cpu_slots = max(1, cpu_cores // 2)
        ram_slots = max(1, int((available_gb - 2.0) // 1.5))
        return max(1, min(cpu_slots, ram_slots, 4, self._max_cap))

    async def _refresh_limit(self, force: bool = False) -> None:
        """Пересчитывает лимит с throttling, чтобы не дёргать NVML постоянно."""
        now = asyncio.get_running_loop().time()
        if not force and (now - self._last_recompute_ts) < self._recompute_interval:
            return
        self._last_recompute_ts = now
        new_limit = self._compute_safe_limit()
        new_limit = max(self._min_limit, min(new_limit, self._max_cap))
        if new_limit != self._current_limit:
            logger.debug(
                "DynamicHardwareSemaphore: limit %s -> %s",
                self._current_limit,
                new_limit,
            )
        self._current_limit = new_limit

    # ------------------------------------------------------------------ #
    #  Контекстный менеджер
    # ------------------------------------------------------------------ #

    async def __aenter__(self):
        async with self._condition:
            await self._refresh_limit(force=True)

            if self._wait_timeout is None:
                while self._active_workers >= self._current_limit:
                    await self._condition.wait()
                    await self._refresh_limit()
            else:
                deadline = (
                    asyncio.get_running_loop().time() + self._wait_timeout
                )
                while self._active_workers >= self._current_limit:
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"DynamicHardwareSemaphore: не удалось получить слот "
                            f"за {self._wait_timeout}s "
                            f"(active={self._active_workers}, "
                            f"limit={self._current_limit})"
                        )
                    try:
                        await asyncio.wait_for(
                            self._condition.wait(), timeout=remaining
                        )
                    except asyncio.TimeoutError:
                        # Проверим ещё раз — вдруг слот освободился
                        await self._refresh_limit()
                        if self._active_workers < self._current_limit:
                            break
                        raise TimeoutError(
                            f"DynamicHardwareSemaphore: таймаут ожидания слота "
                            f"({self._wait_timeout}s)"
                        )
                    await self._refresh_limit()

            self._active_workers += 1
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        # ВАЖНО: принимаем три аргумента, иначе TypeError и deadlock.
        async with self._condition:
            self._active_workers -= 1
            # Будим всех ожидающих — они перепроверят лимит и слот.
            self._condition.notify_all()
        # Не подавляем исключение, если оно было.
        return False

    # ------------------------------------------------------------------ #
    #  Наблюдаемость
    # ------------------------------------------------------------------ #

    @property
    def active_workers(self) -> int:
        return self._active_workers

    @property
    def current_limit(self) -> int:
        return self._current_limit

    def stats(self) -> dict:
        return {
            "active_workers": self._active_workers,
            "current_limit": self._current_limit,
            "min_limit": self._min_limit,
            "max_cap": self._max_cap,
        }