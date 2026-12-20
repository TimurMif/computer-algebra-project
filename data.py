"""Заготовленные входные данные для тестов и бенчмарков.

Группы — виды входных данных, а не алгоритмов: каждая пара прогоняется
через все четыре метода умножения. CONVOLUTION_PAIRS — пары
последовательностей для оракула свёртки, это не числа.
Генерация детерминированная: seed фиксирован, прогоны воспроизводимы.
"""

import random
import sys

sys.set_int_max_str_digits(0)

SEED = 2026
SIZES_BITS = (256, 2048, 8192, 32768)
PAIRS_PER_SIZE = 2

BENCH_SIZES_BITS = (10, 50, 500, 1000, 2000, 2048, 3000, 4000, 5000,
                    10000, 20000, 30000, 40000, 50000, 100000, 200000, 400000)
BENCH_PAIRS_PER_SIZE = 10

EDGE_PAIRS = [
    ("0", "0"),
    ("0", "-987654321987654321"),
    ("-0", "7"),
    ("1", "-1"),
    ("999", "999"),
    ("000123", "0456"),
    ("250", "2503"),
    ("123456789", "987654321"),
    ("7856321992", "1349738561"),
    ("279315708", "787233204"),
    ("1" + "0" * 3000, "1" + "0" * 3000),
    ("7" + "0" * 99 + "3", "5" + "0" * 199 + "1"),
]

DIFFERENT_LENGTH_PAIRS = [
    ("9" * 617, "7"),
    ("5", "9" * 1000),
    ("123", "0" * 300 + "456"),
    ("-" + "8" * 900, "42"),
]


def _pair(rng: random.Random, bits: int, negate: bool) -> tuple[str, str]:
    a = str(rng.getrandbits(bits) | 1 << (bits - 1))
    b = str(rng.getrandbits(bits) | 1 << (bits - 1))
    return ('-' + a if negate else a), b


def _sized_pairs() -> dict[int, list[tuple[str, str]]]:
    rng = random.Random(SEED)
    return {bits: [_pair(rng, bits, i % 2 == 1) for i in range(PAIRS_PER_SIZE)]
            for bits in SIZES_BITS}


def _bench_pairs() -> dict[int, list[tuple[str, str]]]:
    rng = random.Random(SEED + 2)
    return {bits: [_pair(rng, bits, i % 2 == 1) for i in range(BENCH_PAIRS_PER_SIZE)]
            for bits in BENCH_SIZES_BITS}


def _convolution_pairs() -> list[tuple[list[int], list[int]]]:
    rng = random.Random(SEED + 1)
    pairs = [([1, 2, 3], [4, 5]),
             ([5, 7, 9, 11, 13], [2, 4, 6, 8, 10]),
             ([0], [0, 0, 1]),
             ([999], [999, 999])]
    pairs += [([rng.randrange(1000) for _ in range(rng.randint(1, 40))],
               [rng.randrange(1000) for _ in range(rng.randint(1, 40))])
              for _ in range(30)]
    return pairs


def _sparse_number(rng: random.Random, digits: int) -> str:
    """Число с длинными блоками нулей: целые нулевые разряды внутри числа."""
    s: list[str] = []
    while len(s) < digits:
        if rng.random() < 0.5:
            s += ['0'] * rng.randint(1, 120)
        else:
            s += [rng.choice('123456789') for _ in range(rng.randint(1, 30))]
    s = s[:digits]
    s[0] = rng.choice('123456789')
    return ''.join(s)


def _sparse_pairs() -> list[tuple[str, str]]:
    rng = random.Random(SEED + 3)
    return [(_sparse_number(rng, rng.randint(200, 1500)),
             _sparse_number(rng, rng.randint(200, 1500))) for _ in range(50)]


SIZED_PAIRS = _sized_pairs()
BENCH_PAIRS = _bench_pairs()
CONVOLUTION_PAIRS = _convolution_pairs()
SPARSE_PAIRS = _sparse_pairs()
ALL_PAIRS = (EDGE_PAIRS + DIFFERENT_LENGTH_PAIRS
             + [pair for bits in SIZES_BITS for pair in SIZED_PAIRS[bits]])