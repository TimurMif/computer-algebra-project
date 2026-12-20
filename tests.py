"""Тесты корректности всех методов умножения и аппарата NTT.

Замеров времени здесь нет — только проверки: против библиотечного
умножения, против прямого вычисления свёртки, а также отдельные проверки
корня из единицы, обратного преобразования и переходов оценки коэффициентов
через очередное подходящее простое.
"""
from ntt_multiplication import (NTT_WIDTH)
import random
import sys
from math import isqrt

sys.set_int_max_str_digits(0)

from data import (CONVOLUTION_PAIRS, DIFFERENT_LENGTH_PAIRS, EDGE_PAIRS,
                   SIZED_PAIRS, SIZES_BITS)
from convolution import cyclic_convolution, linear_convolution
from karatsuba import karatsuba_multiply
from limbs import parse
from ntt_multiplication import (NTT_BASE, choose_field, fft_multiply, intt,
                                ntt, plan_transform, pointwise_mul,
                                validate_plan)
from school_multiplication import school_multiply
from toom_cook import toom_multiply

METHODS = (
    ("school", school_multiply),
    ("karatsuba", karatsuba_multiply),
    ("toom-3", toom_multiply),
    ("fft", fft_multiply),
)

GROUPS = (("нули/знаки", EDGE_PAIRS),
          ("разн. дл.", DIFFERENT_LENGTH_PAIRS),
          *((f"{bits} бит", SIZED_PAIRS[bits]) for bits in SIZES_BITS))

FAILURES: list[str] = []


def header(title: str) -> None:
    print()
    print("=" * 78)
    print(f"  {title}")
    print("=" * 78)


def oracle(a: str, b: str) -> str:
    return str(int(a) * int(b))


def section_multiplication() -> None:
    header("1. Умножение заготовленных пар против библиотечного оракула")
    print(f"  {'метод':<10}" + "".join(f"{label:>10}" for label, _ in GROUPS) + f"{'итог':>10}")
    for name, func in METHODS:
        cells, ok_all, n_all = [], 0, 0
        for _, pairs in GROUPS:
            ok = 0
            for a, b in pairs:
                got = func(a, b)
                if got == oracle(a, b):
                    ok += 1
                else:
                    FAILURES.append(f"{name}: {a[:12]}… * {b[:12]}… -> {got[:12]}…")
            cells.append(f"{ok}/{len(pairs)}")
            ok_all += ok
            n_all += len(pairs)
        print(f"  {name:<10}" + "".join(f"{c:>10}" for c in cells) + f"{ok_all}/{n_all}".rjust(10))


def section_convolution() -> None:
    header("2. NTT против прямого вычисления свёртки")
    linear_ok = linear_n = cyclic_ok = cyclic_n = 0
    for x, y in CONVOLUTION_PAIRS:
        conv = linear_convolution(x, y)
        n, bound = plan_transform(x, y)
        plan = choose_field(n, bound)
        got = intt(pointwise_mul(ntt(x + [0] * (n - len(x)), plan),
                                 ntt(y + [0] * (n - len(y)), plan), plan.p), plan)
        linear_n += 1
        linear_ok += got[:len(conv)] == conv
        if got[:len(conv)] != conv:
            FAILURES.append(f"линейная свёртка: x={x}, y={y}")

        m = 1
        while m < max(len(x), len(y)):
            m <<= 1
        while m <= len(conv):
            t = choose_field(m, min(len(x), len(y)) * (NTT_BASE - 1) ** 2)
            fx, fy = x + [0] * (m - len(x)), y + [0] * (m - len(y))
            wrapped = intt(pointwise_mul(ntt(fx, t), ntt(fy, t), t.p), t)
            cyclic_n += 1
            cyclic_ok += wrapped == cyclic_convolution(x, y, m)
            if wrapped != cyclic_convolution(x, y, m):
                FAILURES.append(f"циклическая свёртка: x={x}, y={y}, n={m}")
            m <<= 1

    empty_ok = linear_convolution([], [1, 2]) == [] and linear_convolution([], []) == []
    if not empty_ok:
        FAILURES.append("пустые входы линейной свёртки")
    print(f"  линейная свёртка (N >= len(x)+len(y)-1): {linear_ok}/{linear_n}")
    print(f"  циклическая свёртка (N с заворотом):     {cyclic_ok}/{cyclic_n}")
    print(f"  пустые входы дают []:                    {'да' if empty_ok else 'НЕТ'}")


def section_root_and_field() -> None:
    header("3. Корень из единицы: простота p, порядок, обратные")
    for bits in SIZES_BITS:
        a, b = SIZED_PAIRS[bits][0]
        _, x = parse(a, NTT_WIDTH)
        _, y = parse(b, NTT_WIDTH)
        plan = choose_field(*plan_transform(x, y))
        try:
            validate_plan(plan)
        except ValueError as e:
            FAILURES.append(f"validate_plan на {bits} бит: {e}")
            continue
        prime = all(plan.p % d for d in range(2, isqrt(plan.p) + 1))
        order_ok = pow(plan.omega, plan.n, plan.p) == 1
        degree = 1
        while degree < plan.n and order_ok:
            order_ok = pow(plan.omega, degree, plan.p) != 1
            degree *= 2
        inv_ok = (plan.omega * plan.omega_inv % plan.p == 1
                  and plan.n * plan.n_inv % plan.p == 1)
        if not (prime and order_ok and inv_ok and plan.p > plan.bound and plan.p % plan.n == 1):
            FAILURES.append(f"план на {bits} бит: prime={prime}, order={order_ok}, inv={inv_ok}")
        print(f"  {bits:>6} бит: N={plan.n:<6} p={plan.p:<11} ({plan.p.bit_length():>2} бит)  "
              f"простое: {'да' if prime else 'НЕТ'}, порядок omega=N: {'да' if order_ok else 'НЕТ'}, "
              f"обратные: {'да' if inv_ok else 'НЕТ'}")


def section_inverse() -> None:
    header("4. Обратное преобразование")
    rng = random.Random(2026)
    for k in range(13):  # N = 1 .. 4096
        n = 1 << k
        plan = choose_field(n, 10 ** 6 + n)
        v = [rng.randrange(plan.p) for _ in range(n)]
        if intt(ntt(v, plan), plan) != v:
            FAILURES.append(f"intt(ntt(v)) != v при N={n}")
    print("  intt(ntt(v)) = v для случайных спектров, N = 1..4096: "
          + ("OK" if not any("intt" in f for f in FAILURES) else "ОШИБКИ"))


def section_transitions() -> None:
    header("5. Переходы оценки через очередное подходящее простое")
    for n in (64, 512):
        bound = 10 ** 6
        for _ in range(3):
            t = choose_field(n, bound)
            same = choose_field(n, t.p - n).p == t.p
            nxt = choose_field(n, t.p).p
            if not same or nxt <= t.p or nxt % n != 1:
                FAILURES.append(f"переход n={n}, bound={bound}")
            print(f"  n={n:<4} bound={bound:>10} -> p={t.p:<10} "
                  f"bound=p-{n}: то же p={str(same):<5} bound=p: p_next={nxt}")
            bound = t.p


def section_intermediates() -> None:
    header("6. Промежуточные результаты (первая пара 2048 бит)")
    a, b = SIZED_PAIRS[2048][0]
    for name, func in (("karatsuba", karatsuba_multiply), ("toom-3", toom_multiply)):
        stats = {}
        func(a, b, stats)
        print(f"  {name:<10} глубина рекурсии={stats['depth']}, узлов={stats['calls']}")
    stats = {}
    fft_multiply(a, b, stats)
    plan = stats['plan']
    print(f"  {'fft':<10} N={plan.n}, p={plan.p}, omega={plan.omega}, оценка={plan.bound}")


def main() -> int:
    print("Тесты корректности: школьный, Карацуба, Тоом-3, NTT")
    print("Оракул умножения: str(int(a) * int(b)); оракул NTT: прямая свёртка")
    section_multiplication()
    section_convolution()
    section_root_and_field()
    section_inverse()
    section_transitions()
    section_intermediates()
    header("Итог")
    if FAILURES:
        print(f"  Ошибки: {len(FAILURES)}")
        for item in FAILURES[:10]:
            print("   -", item)
        return 1
    print("  Все тесты пройдены.")
    return 0


if __name__ == "__main__":
    sys.exit(main())