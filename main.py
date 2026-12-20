"""Прогон всех методов умножения на всех данных из data.py и замеры времени.

Числа детерминированы (фиксированный seed в data.py), поэтому состав пар
и проверка корректности одинаковы при каждом запуске. Время — результат
замеров и немного плавает между запусками; чтобы уменьшить шум, каждое
умножение выполняется REPEATS раз и берётся лучшее время.

Таблица бенчмарка сохраняется в benchmark.csv (bits,school,karatsuba,toom-3,fft).
"""

import sys
import time

sys.set_int_max_str_digits(0)

from data import (BENCH_PAIRS, BENCH_PAIRS_PER_SIZE, BENCH_SIZES_BITS,
                  DIFFERENT_LENGTH_PAIRS, EDGE_PAIRS, SEED, SIZED_PAIRS,
                  SIZES_BITS)
from karatsuba import karatsuba_multiply
from ntt_multiplication import fft_multiply
from school_multiplication import school_multiply
from toom_cook import toom_multiply

METHODS = (
    ("school", school_multiply),
    ("karatsuba", karatsuba_multiply),
    ("toom-3", toom_multiply),
    ("fft", fft_multiply),
)

REPEATS = 3
LIMIT_S = 0.05
LIMIT_BITS = 2048
RESULTS_FILE = "benchmark.csv"

FAILURES: list[str] = []
LIMIT_VIOLATIONS: list[str] = []


def header(title: str) -> None:
    print()
    print("=" * 78)
    print(f"  {title}")
    print("=" * 78)


def measure(func, a: str, b: str) -> tuple[float, str]:
    """Лучшее время из REPEATS запусков и полученное произведение."""
    best = float("inf")
    got = ""
    for _ in range(REPEATS):
        start = time.perf_counter()
        got = func(a, b)
        best = min(best, time.perf_counter() - start)
    return best, got


def run_pairs(pairs, expected) -> dict[str, tuple[float, float]]:
    """Для каждого метода: (среднее время, худшее время) на операцию."""
    stats = {}
    for name, func in METHODS:
        times = []
        for (a, b), exp in zip(pairs, expected):
            dt, got = measure(func, a, b)
            times.append(dt)
            if got != exp:
                FAILURES.append(f"{name}: {a[:12]}… * {b[:12]}… -> {got[:12]}…")
        stats[name] = (sum(times) / len(times), max(times))
    return stats


def section_all_data() -> None:
    header("1. Все данные из data.py: среднее время на умножение, мс")
    groups = (("нули/знаки", EDGE_PAIRS),
              ("разная длина", DIFFERENT_LENGTH_PAIRS),
              *((f"{bits} бит", SIZED_PAIRS[bits]) for bits in SIZES_BITS))
    print(f"  {'группа (пар)':<18}" + "".join(f"{name:>12}" for name, _ in METHODS))
    for label, pairs in groups:
        expected = [str(int(a) * int(b)) for a, b in pairs]
        stats = run_pairs(pairs, expected)
        row = f"{label} ({len(pairs)})"
        print(f"  {row:<18}"
              + "".join(f"{stats[name][0] * 1000:>12.3f}" for name, _ in METHODS))


def section_benchmark() -> tuple[float, list[tuple[int, list[float]]]]:
    """Таблица по размерам; возвращает худшее время <= LIMIT_BITS и строки для CSV."""
    header(f"2. Бенчмарк: по {BENCH_PAIRS_PER_SIZE} пар на размер, среднее мс на операцию")
    print(f"  {'бит':>7}" + "".join(f"{name:>12}" for name, _ in METHODS))
    worst_under_limit = 0.0
    rows = []
    for bits in BENCH_SIZES_BITS:
        pairs = BENCH_PAIRS[bits]
        expected = [str(int(a) * int(b)) for a, b in pairs]
        stats = run_pairs(pairs, expected)
        if bits <= LIMIT_BITS:
            worst = max(w for _, w in stats.values())
            worst_under_limit = max(worst_under_limit, worst)
            for name, (_, w) in stats.items():
                if w > LIMIT_S:
                    LIMIT_VIOLATIONS.append(f"{name}, {bits} бит: {w * 1000:.1f} мс")
        means = [stats[name][0] * 1000 for name, _ in METHODS]
        rows.append((bits, means))
        print(f"  {bits:>7}" + "".join(f"{v:>12.3f}" for v in means))
    return worst_under_limit, rows


def write_results(rows: list[tuple[int, list[float]]]) -> None:
    with open(RESULTS_FILE, "w", encoding="utf-8", newline="") as f:
        f.write("bits," + ",".join(name for name, _ in METHODS) + "\n")
        for bits, means in rows:
            f.write(f"{bits}," + ",".join(f"{v:.6f}" for v in means) + "\n")


def main() -> int:
    print("main.py: все методы на всех данных + сравнение времени (пункт 6)")
    print(f"Данные детерминированы (seed={SEED}); повторов на пару: {REPEATS}, "
          f"берётся лучшее время")
    section_all_data()
    worst, rows = section_benchmark()
    write_results(rows)
    header("Итог")
    print(f"  Таблица бенчмарка сохранена: {RESULTS_FILE}")
    if FAILURES:
        print(f"  Ошибки корректности: {len(FAILURES)}")
        for item in FAILURES[:10]:
            print("   -", item)
        return 1
    if LIMIT_VIOLATIONS:
        print("  Норматив 0.05 с до 2048 бит нарушен:")
        for item in LIMIT_VIOLATIONS:
            print("   -", item)
        return 1
    print("  Все произведения точны.")
    print(f"  Худшее время на операцию до {LIMIT_BITS} бит: {worst * 1000:.2f} мс "
          f"(норматив {LIMIT_S * 1000:.0f} мс).")
    return 0


if __name__ == "__main__":
    sys.exit(main())