import os
import platform
import asyncio
import psutil
import pynvml

class DynamicHardwareSemaphore:
    """
    Адаптивный семафор, который пересчитывает допустимое число параллельных
    агентов перед запуском каждой новой задачи из очереди.
    """
    def __init__(self, initial_limit: int = 1, min_limit: int = 1, max_cap: int = 6):
        self._current_limit = initial_limit
        self._min_limit = min_limit
        self._max_cap = max_cap
        self._active_workers = 0
        self._condition = asyncio.Condition()

    def _compute_safe_limit(self) -> int:
        system = platform.system()
        machine = platform.machine().lower()
        mem = psutil.virtual_memory()
        available_gb = mem.available / (1024 ** 3)
        total_gb = mem.total / (1024 ** 3)

        # 1. Apple Silicon (MacBook Air/Pro M1–M5)
        if system == "Darwin" and ("arm" in machine or "aarch64" in machine):

            if total_gb <= 16:
                if available_gb < 3.0 or mem.percent > 82.0:
                    return 1
                return 2
            
            if available_gb < 4.0 or mem.percent > 85.0:
                return 1
            usable = max(0.0, available_gb - 4.5)

            return max(1, min(int(usable // 1.2), 4, self._max_cap))

        # 2. Дискретная NVIDIA GPU (Linux / Windows)
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            free_vram_gb = pynvml.nvmlDeviceGetMemoryInfo(handle).free / (1024 ** 3)
            pynvml.nvmlShutdown()

            if free_vram_gb < 2.0:
                return 1
            usable_vram = free_vram_gb - 1.5
            return max(1, min(int(usable_vram // 1.2), self._max_cap))
        except Exception:
            pass

        # 3. CPU-only ПК
        cpu_cores = os.cpu_count() or 2
        if available_gb < 3.5 or mem.percent > 85.0:
            return 1
        cpu_slots = max(1, cpu_cores // 4)
        ram_slots = max(1, int((available_gb - 3.0) // 1.5))
        return max(1, min(cpu_slots, ram_slots, 4, self._max_cap))

    async def __aenter__(self):
        async with self._condition:
            # Пересчитываем доступные мощности ПК перед каждым входом новой задачи
            self._current_limit = max(self._min_limit, self._compute_safe_limit())
            
            # Ждем, пока число активных агентов не станет меньше текущего лимита
            while self._active_workers >= self._current_limit:
                await self._condition.wait()
                # После пробуждения снова проверяем актуальную память ПК
                self._current_limit = max(self._min_limit, self._compute_safe_limit())
                
            self._active_workers += 1
        return self

    async def __aexit__(self):
        async with self._condition:
            self._active_workers -= 1
            # Будим ожидающие задачи, чтобы они проверили новый лимит и свободный слот
            self._condition.notify_all()