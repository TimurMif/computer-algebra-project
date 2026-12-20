"""Умножение целых через быстрое преобразование Фурье в конечном поле (NTT).

Число a = sum x_i * B^i, B = NTT_BASE = 10^3, 0 <= x_i < B. Произведение —
линейная свёртка c_k = sum_{i+j=k} x_i*y_j с последующим разносом переносов.

1. Длина преобразования и оценка коэффициентов.
   В c_k не более min(len x, len y) слагаемых, каждое <= (B-1)^2, поэтому
       0 <= c_k <= bound = min(len x, len y) * (B-1)^2.
   N — наименьшая степень двойки, N >= len x + len y - 1. Индексы i+j не
   превосходят len x + len y - 2 < N, поэтому «заворота» нет: циклическая
   свёртка длины N дополненных нулями последовательностей совпадает с линейной.

2. Достаточность p. Выбирается наименьшее простое p = c*N + 1 > bound.
   Все вычисления идут в Z_p, поэтому преобразование даёт c_k mod p. Так как
   0 <= c_k <= bound < p, имеем c_k mod p = c_k: коэффициенты восстанавливаются
   точно. Простых вида c*N + 1 бесконечно много (теорема Дирихле), поиск
   конечен; простота проверяется детерминированным тестом Миллера–Рабина
   (набор баз верен для p < 2^64, поэтому bound < 2^64).

3. Порядок корня. Мультипликативная группа Z_p^* циклична порядка p-1, а
   N | p-1, значит, в ней есть элемент порядка N. Берётся omega = g^((p-1)/N)
   (g = 2, 3, ...). По малой теореме Ферма omega^N = 1, т.е. порядок omega
   делит N = 2^k и равен 2^j. Порядок меньше N тогда и только тогда, когда он
   делит N/2, т.е. omega^(N/2) = 1. Поэтому условие omega^(N/2) != 1
   равносильно тому, что порядок omega равен ровно N (и тогда omega^(N/2) = -1,
   так как это корень уравнения x^2 = 1, отличный от 1). Следствие: для k, не
   кратного N, omega^k != 1 и (omega^k - 1) * sum_{j<N} omega^(jk) =
   omega^(kN) - 1 = 0; в поле нет делителей нуля, значит sum_{j<N} omega^(jk) = 0.

4. Обратимость преобразования. Прямое: A_k = sum_j a_j * omega^(jk). Обратное:
   a'_m = N^(-1) * sum_k A_k * omega^(-km) = N^(-1) * sum_j a_j * sum_k
   omega^(k(j-m)). Внутренняя сумма равна N при j = m и 0 при j != m (п. 3),
   поэтому a'_m = a_m. Обратные элементы существуют: omega^(-1) = omega^(N-1),
   а N обратимо по модулю p, потому что p простое и p = c*N + 1 > N.

5. Свёртка. Поточечное произведение спектров равно спектру циклической свёртки
   (omega^N = 1 свёртывает индексы по модулю N), поэтому intt(ntt(x) * ntt(y))
   даёт c_k, а переносы разносятся по основанию B.

6. Реализация: бит-реверсная перестановка и бабочки Кули–Тьюки radix-2,
   O(N log N) операций по модулю p. Параметры (N, p, omega, omega^-1, N^-1,
   bound) хранятся в NTTPlan. validate_plan проверяет п. 2–4 (N — степень
   двойки, p простое, p = 1 mod N, p > bound, порядок omega равен N, обратные
   верны) и вызывается в ntt/intt, поэтому ошибочные параметры дают ValueError.
"""

from dataclasses import dataclass
from itertools import count

from limbs import parse, to_string

NTT_WIDTH = 3
NTT_BASE = 10 ** NTT_WIDTH


@dataclass(frozen=True)
class NTTPlan:
    """Параметры преобразования (N, p, omega), обратные и оценка коэффициентов."""
    n: int
    p: int
    omega: int
    omega_inv: int
    n_inv: int
    bound: int


def _is_prime(p: int) -> bool:
    """Миллер–Рабин; набор баз детерминирован для p < 2^64."""
    if p < 2:
        return False
    for small in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if p % small == 0:
            return p == small
    d, s = p - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        a %= p
        if a == 0:
            continue
        x = pow(a, d, p)
        if x in (1, p - 1):
            continue
        for _ in range(s - 1):
            x = x * x % p
            if x == p - 1:
                break
        else:
            return False
    return True


def _find_prime(n: int, bound: int) -> int:
    """Минимальное простое p = c*n + 1 > bound."""
    for c in count(-(-bound // n)):
        p = c * n + 1
        if _is_prime(p):
            return p


def _find_root(p: int, n: int) -> int:
    """omega = g^((p-1)/n); тест omega^(n/2) != 1 даёт порядок ровно n,
    поскольку n — степень двойки и все меньшие порядки делят n/2."""
    if n == 1:
        return 1
    step = (p - 1) // n
    for g in count(2):
        omega = pow(g, step, p)
        if pow(omega, n // 2, p) != 1:
            return omega


def choose_field(n: int, bound: int) -> NTTPlan:
    if n < 1 or n & (n - 1):
        raise ValueError("N должно быть степенью двойки")
    if bound >= 2 ** 64:
        raise ValueError("оценка вне диапазона детерминированного теста простоты")
    p = _find_prime(n, bound)
    omega = _find_root(p, n)
    return NTTPlan(n, p, omega, pow(omega, -1, p), pow(n, -1, p), bound)


def plan_transform(x: list[int], y: list[int]) -> tuple[int, int]:
    """(N, bound): длина преобразования и верхняя оценка коэффициентов свёртки.
    N — минимальная степень двойки >= len(x)+len(y)-1, чтобы циклическая
    свёртка дополненных нулями последовательностей совпала с линейной.
    bound = min(len(x), len(y)) * (NTT_BASE-1)^2; при p > bound вычеты
    коэффициентов восстанавливают их точно.
    """
    if not x or not y:
        return 1, 0
    conv_len = len(x) + len(y) - 1
    n = 1
    while n < conv_len:
        n <<= 1
    return n, min(len(x), len(y)) * (NTT_BASE - 1) ** 2


def _bit_reverse(a: list[int], n: int) -> list[int]:
    result = [0] * n
    bits = n.bit_length() - 1
    for i in range(n):
        rev = 0
        for j in range(bits):
            if i & (1 << j):
                rev |= 1 << (bits - 1 - j)
        result[rev] = a[i]
    return result


def _transform(a: list[int], plan: NTTPlan, root: int) -> list[int]:
    """Бабочки Кули–Тьюки radix-2 после бит-реверса; root — omega или omega_inv."""
    n, p = plan.n, plan.p
    a = _bit_reverse(a, n)
    length = 2
    while length <= n:
        w = pow(root, n // length, p)
        half = length // 2
        for i in range(0, n, length):
            wn = 1
            for j in range(half):
                u = a[i + j]
                v = a[i + j + half] * wn % p
                a[i + j] = (u + v) % p
                a[i + j + half] = (u - v) % p
                wn = wn * w % p
        length *= 2
    return a


def validate_plan(plan: NTTPlan) -> None:
    """Бросает ValueError, если любой параметр преобразования несогласован (пункт 5)."""
    n, p = plan.n, plan.p
    if n < 1 or n & (n - 1):
        raise ValueError(f"N={n} не степень двойки")
    if not _is_prime(p):
        raise ValueError(f"p={p} не простое")
    if n != 1 and p % n != 1:
        raise ValueError(f"p - 1 не кратно N: p={p}, N={n}")
    if p <= plan.bound:
        raise ValueError(f"p={p} не превышает оценку {plan.bound}")
    if pow(plan.omega, n, p) != 1 or (n > 1 and pow(plan.omega, n // 2, p) == 1):
        raise ValueError(f"порядок omega={plan.omega} не равен N={n}")
    if plan.omega * plan.omega_inv % p != 1:
        raise ValueError("omega_inv не обратен omega")
    if n * plan.n_inv % p != 1:
        raise ValueError("n_inv не обратен N")


def ntt(a: list[int], plan: NTTPlan) -> list[int]:
    """Прямое преобразование: значения полинома в точках omega^0..omega^(n-1)."""
    if len(a) != plan.n:
        raise ValueError(f"длина входа {len(a)} != N={plan.n}")
    validate_plan(plan)
    return _transform(a, plan, plan.omega)


def intt(a: list[int], plan: NTTPlan) -> list[int]:
    """Обратное преобразование: интерполяция с множителем 1/N."""
    if len(a) != plan.n:
        raise ValueError(f"длина входа {len(a)} != N={plan.n}")
    validate_plan(plan)
    return [v * plan.n_inv % plan.p for v in _transform(a, plan, plan.omega_inv)]


def pointwise_mul(a: list[int], b: list[int], p: int) -> list[int]:
    """Поточечное умножение спектров."""
    return [u * v % p for u, v in zip(a, b)]


def _renormalize(coeffs: list[int]) -> list[int]:
    """Разнос переносов свёртки в разряды основания NTT_BASE."""
    digits = []
    carry = 0
    for value in coeffs:
        carry, digit = divmod(value + carry, NTT_BASE)
        digits.append(digit)
    while carry:
        carry, digit = divmod(carry, NTT_BASE)
        digits.append(digit)
    return digits


def fft_multiply(a: str, b: str, stats: dict | None = None) -> str:
    """Точное произведение двух целых, заданных десятичными строками."""
    sign_a, x = parse(a, NTT_WIDTH)
    sign_b, y = parse(b, NTT_WIDTH)
    if not x or not y:
        return '0'

    plan = choose_field(*plan_transform(x, y))
    if stats is not None:
        stats['plan'] = plan

    n, p = plan.n, plan.p
    spectrum_a = ntt(x + [0] * (n - len(x)), plan)
    spectrum_b = ntt(y + [0] * (n - len(y)), plan)
    coeffs = intt(pointwise_mul(spectrum_a, spectrum_b, p), plan)

    return to_string(_renormalize(coeffs[:len(x) + len(y) - 1]), sign_a * sign_b, NTT_WIDTH)


if __name__ == "__main__":
    import random
    from dataclasses import replace
    from math import isqrt

    from convolution import cyclic_convolution, linear_convolution

    rng = random.Random(2026)

    _, x = parse("123456789", NTT_WIDTH)
    _, y = parse("987654321", NTT_WIDTH)
    plan = choose_field(*plan_transform(x, y))
    print(plan)

    assert plan.p > plan.bound and plan.p % plan.n == 1
    assert all(plan.p % d for d in range(2, isqrt(plan.p) + 1))
    assert pow(plan.omega, plan.n, plan.p) == 1
    degree = 1
    while degree < plan.n:
        assert pow(plan.omega, degree, plan.p) != 1
        degree *= 2
    assert plan.omega * plan.omega_inv % plan.p == 1
    assert plan.n * plan.n_inv % plan.p == 1
    print("Простота p, порядок корня и обратные подтверждены.")

    sample = list(range(1, plan.n + 1))
    assert intt(ntt(sample, plan), plan) == sample
    print("Прямое и обратное преобразования взаимно обратны.")

    n, p = plan.n, plan.p
    coeffs = intt(pointwise_mul(ntt(x + [0] * (n - len(x)), plan),
                                ntt(y + [0] * (n - len(y)), plan), p), plan)
    assert coeffs[:len(x) + len(y) - 1] == linear_convolution(x, y)
    print("Линейная свёртка совпадает с прямым вычислением.")

    checked = 0
    for _ in range(50):
        x = [rng.randrange(NTT_BASE) for _ in range(rng.randint(1, 12))]
        y = [rng.randrange(NTT_BASE) for _ in range(rng.randint(1, 12))]
        conv_len = len(x) + len(y) - 1
        n = 1
        while n < max(len(x), len(y)):
            n <<= 1
        while n <= conv_len:
            t = choose_field(n, min(len(x), len(y)) * (NTT_BASE - 1) ** 2)
            fx, fy = x + [0] * (n - len(x)), y + [0] * (n - len(y))
            got = intt(pointwise_mul(ntt(fx, t), ntt(fy, t), t.p), t)
            assert got == cyclic_convolution(x, y, n), (x, y, n)
            checked += 1
            n <<= 1
    print(f"Циклическая свёртка совпадает с прямым вычислением ({checked} проверок).")

    cases = [("0", "0"), ("0", "-123"), ("-0", "7"), ("000123", "0456"),
             ("1", "9" * 300), ("-1", "-1"), ("7", "9" * 617)]
    for _ in range(100):
        a = ''.join(rng.choice('0123456789') for _ in range(rng.randint(1, 300)))
        b = ''.join(rng.choice('0123456789') for _ in range(rng.randint(1, 300)))
        if rng.random() < 0.5:
            a = '-' + a
        if rng.random() < 0.5:
            b = '-' + b
        cases.append((a, b))
    for a, b in cases:
        assert fft_multiply(a, b) == str(int(a) * int(b)), (a, b)
    print(f"{len(cases)} пар умножены точно.")

    for long, short in [("9" * 617, "7"), ("123", "0" * 300 + "456"), ("5", "9" * 1000)]:
        assert fft_multiply(long, short) == str(int(long) * int(short))
        assert fft_multiply(short, long) == str(int(short) * int(long))
    print("Числа существенно разной длины: ок")

    good = choose_field(8, 10 ** 6)
    broken_plans = [
        replace(good, n=6),
        replace(good, n=0),
        replace(good, p=100),
        NTTPlan(8, 101, 1, 1, good.n_inv, 100),
        replace(good, omega=1),
        replace(good, omega_inv=7),
        replace(good, n_inv=7),
        replace(good, bound=good.p),
    ]
    for broken in broken_plans:
        try:
            validate_plan(broken)
            assert False, f"validate_plan пропустил {broken}"
        except ValueError:
            pass
    for bad_len in (good.n - 1, good.n + 1):
        try:
            ntt([0] * bad_len, good)
            assert False, f"длина {bad_len} должна быть отклонена"
        except ValueError:
            pass
    print("Ошибочные параметры преобразования отлавливаются.")

    print("Переходы оценки через очередное простое, n = 64:")
    bound = 10 ** 6
    for _ in range(3):
        t = choose_field(64, bound)
        assert choose_field(64, t.p - 64).p == t.p
        assert choose_field(64, t.p).p > t.p
        print(f"  bound = {bound:>9} -> p = {t.p}")
        bound = t.p

    print(f"{'знаков':>8} {'N':>7} {'p':>12} {'бит p':>6}")
    for digits in (617, 2466, 9865):
        _, t_x = parse("9" * digits, NTT_WIDTH)
        t = choose_field(*plan_transform(t_x, t_x))
        print(f"{digits:>8} {t.n:>7} {t.p:>12} {t.p.bit_length():>6}")
    print("Тесты пройдены.")