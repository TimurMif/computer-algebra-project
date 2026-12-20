"""Метод Тоома-Кука, вариант Тоом-3: 5 умножений размера n/3 вместо 9,
O(n^log3(5)) ≈ O(n^1.465).

a(x) = a0 + a1*x + a2*x^2 вычисляется в точках 0, 1, -1, 2, -2,
пять произведений интерполируются в коэффициенты C0..C4,
результат собирается степенями BASE**m.
"""
import random
import sys

from limbs import (add, div_small, parse, shift, signed_add, signed_sub,
                   to_string)
from school_multiplication import mul_limbs

TOOM_LIMIT = 32


def _add_s(u, v):
    return signed_add(u[0], u[1], v[0], v[1])


def _sub_s(u, v):
    return signed_sub(u[0], u[1], v[0], v[1])


def _dbl(u):
    return u[0], add(u[1], u[1])


def _trim(limbs):
    end = len(limbs)
    while end and limbs[end - 1] == 0:
        end -= 1
    return limbs[:end]


def _mul(x: list[int], y: list[int], depth: int = 0, stats: dict | None = None) -> list[int]:
    if not x or not y:
        return []
    if max(len(x), len(y)) <= TOOM_LIMIT:
        return mul_limbs(x, y)

    if stats is not None:
        stats['depth'] = max(stats.get('depth', 0), depth)
        stats['calls'] = stats.get('calls', 0) + 1

    m = (max(len(x), len(y)) + 2) // 3
    x0, x1, x2 = (_trim(p) for p in (x[:m], x[m:2 * m], x[2 * m:]))
    y0, y1, y2 = (_trim(p) for p in (y[:m], y[m:2 * m], y[2 * m:]))

    x_sum, y_sum = add(x0, x2), add(y0, y2)
    two_x1, four_x2 = add(x1, x1), add(add(x2, x2), add(x2, x2))
    two_y1, four_y2 = add(y1, y1), add(add(y2, y2), add(y2, y2))

    points_a = [
        (1, x0),
        (1, add(x_sum, x1)),
        signed_sub(1, x_sum, 1, x1),
        (1, add(add(x0, two_x1), four_x2)),
        signed_sub(1, add(x0, four_x2), 1, two_x1),
    ]
    points_b = [
        (1, y0),
        (1, add(y_sum, y1)),
        signed_sub(1, y_sum, 1, y1),
        (1, add(add(y0, two_y1), four_y2)),
        signed_sub(1, add(y0, four_y2), 1, two_y1),
    ]

    products = [
        (sa * sb, _mul(va, vb, depth + 1, stats))
        for (sa, va), (sb, vb) in zip(points_a, points_b)
    ]
    p0, p1, pm1, p2, pm2 = products

    s1 = _sub_s(p1, pm1)
    t1 = _sub_s(p2, pm2)
    s2 = _add_s(p1, pm1)
    t2 = _add_s(p2, pm2)

    c0 = p0
    c3 = div_small(*_sub_s(t1, _dbl(s1)), 12)
    c1 = _sub_s(div_small(*s1, 2), c3)
    six_c0 = _add_s(_dbl(c0), _dbl(_dbl(c0)))
    c4 = div_small(*_add_s(_sub_s(t2, _dbl(_dbl(s2))), six_c0), 24)
    c2 = _sub_s(_sub_s(div_small(*s2, 2), c0), c4)

    result = c0
    for coef, power in ((c1, m), (c2, 2 * m), (c3, 3 * m), (c4, 4 * m)):
        result = _add_s(result, (coef[0], shift(coef[1], power)))
    return result[1]


def toom_multiply(a: str, b: str, stats: dict | None = None) -> str:
    sign_a, x = parse(a)
    sign_b, y = parse(b)
    return to_string(_mul(x, y, stats=stats), sign_a * sign_b)


if __name__ == "__main__":
    sys.set_int_max_str_digits(100000)
    tests = [
        ("279315708", "787233204"),
        ("0", "12345"),
        ("-123", "456"),
        ("-123", "-456"),
        ("999", "999"),
        ("000123", "0456"),
        ("250", "2503"),
    ]

    for a, b in tests:
        expected = str(int(a) * int(b))
        got = toom_multiply(a, b)
        print(f"{a:>15} * {b:>15} = {got:>30}")
        assert got == expected, f"FAIL: {a}*{b} -> {got}, ожидалось {expected}"

    a, b = "9" * 1000, "7" * 900
    stats = {}
    got = toom_multiply(a, b, stats)
    assert got == str(int(a) * int(b))
    print(f"Длинная пара 1000x900 знаков: ok, {stats}")

    rng = random.Random(2026)
    for _ in range(20):
        long = ''.join(
            rng.choice('0123456789') for _ in range(rng.randint(500, 1000)))
        short = str(rng.randint(1, 9999))
        if rng.random() < 0.5: long = '-' + long
        if rng.random() < 0.5: short = '-' + short
        assert toom_multiply(long, short) == str(int(long) * int(short))
        assert toom_multiply(short, long) == str(int(short) * int(long))
    print("Числа существенно разной длины: ок")

    sparse = [("1" + "0" * 3000, "1" + "0" * 3000),
              ("1" + "0" * 3000, "9" * 500),
              ("7" + "0" * 99 + "3", "5" + "0" * 199 + "1")]
    for a, b in sparse:
        assert toom_multiply(a, b) == str(int(a) * int(b)), (a, b)
    print("Разреженные числа с нулевыми блоками: ок")
    print("Тесты пройдены.")