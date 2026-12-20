"""Метод Карацубы: a*b = r0 + r1*B^m + r2*B^(2m), три умножения вместо четырёх.
Сложность O(n^log2(3)) ≈ O(n^1.585)."""
import random

from limbs import add, parse, shift, sub, to_string
from school_multiplication import mul_limbs

SCHOOL_LIMIT = 32


def _mul(x: list[int], y: list[int], depth: int = 0, stats: dict | None = None) -> list[int]:
    if not x or not y:
        return []
    if max(len(x), len(y)) <= SCHOOL_LIMIT:
        return mul_limbs(x, y)

    if stats is not None:
        stats['depth'] = max(stats.get('depth', 0), depth)
        stats['calls'] = stats.get('calls', 0) + 1

    half = (max(len(x), len(y)) + 1) // 2
    x0, x1 = x[:half], x[half:]
    y0, y1 = y[:half], y[half:]

    r0 = _mul(x0, y0, depth + 1, stats)
    r2 = _mul(x1, y1, depth + 1, stats)
    r1 = sub(sub(_mul(add(x0, x1), add(y0, y1), depth + 1, stats), r0), r2)

    return add(add(r0, shift(r1, half)), shift(r2, 2 * half))


def karatsuba_multiply(a: str, b: str, stats: dict | None = None) -> str:
    sign_a, x = parse(a)
    sign_b, y = parse(b)
    return to_string(_mul(x, y, stats=stats), sign_a * sign_b)


if __name__ == "__main__":
    tests = [
        ("7856321992", "1349738561", "10603980740234733512"),
        ("0", "123", "0"),
        ("-123", "456", "-56088"),
        ("999", "999", "998001"),
        ("123456789", "987654321", "121932631112635269"),
        ("250", "2503", "625750")
    ]

    rng = random.Random(2026)
    for _ in range(20):
        long = ''.join(rng.choice('0123456789') for _ in range(rng.randint(500, 1000)))
        short = str(rng.randint(1, 9999))
        if rng.random() < 0.5: long = '-' + long
        if rng.random() < 0.5: short = '-' + short
        assert karatsuba_multiply(long, short) == str(int(long) * int(short))
        assert karatsuba_multiply(short, long) == str(int(short) * int(long))
    print("Числа существенно разной длины: ок")

    for a, b, expected in tests:
        got = karatsuba_multiply(a, b)
        print(f"{a:>15} * {b:>15} = {got:>30}")
        assert got == expected, f"FAIL: {a}*{b} -> {got}, ожидалось {expected}"
    print("Тесты пройдены.")