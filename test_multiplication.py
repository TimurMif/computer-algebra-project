"""Unit-тесты курсовой «Быстрое умножение больших чисел».

Запуск:  python -m unittest -v test_multiplication
         (в PyCharm: правая кнопка по файлу -> Run 'Python tests in ...')

Оракулы — независимы от проверяемого кода:
  * умножение: библиотечное int * int;
  * свёртка NTT: прямое вычисление convolution.py и наивное ДПФ O(N^2);
  * простота p: перебор делителей; порядок omega: omega^(N/2) = -1 (mod p).
Замеров производительности здесь нет, кроме проверки норматива 0,05 с.
"""

import random
import sys
import time
import unittest
from dataclasses import replace
from math import isqrt

sys.set_int_max_str_digits(0)

import limbs
from convolution import cyclic_convolution, linear_convolution
from data import (CONVOLUTION_PAIRS, DIFFERENT_LENGTH_PAIRS, EDGE_PAIRS, SEED,
                  SIZED_PAIRS, SIZES_BITS, SPARSE_PAIRS)
from karatsuba import karatsuba_multiply
from ntt_multiplication import (NTT_BASE, NTT_WIDTH, NTTPlan, choose_field,
                                fft_multiply, intt, ntt, plan_transform,
                                pointwise_mul, validate_plan)
from school_multiplication import school_multiply
from toom_cook import toom_multiply

METHODS = (
    ("school", school_multiply),
    ("karatsuba", karatsuba_multiply),
    ("toom-3", toom_multiply),
    ("fft", fft_multiply),
)


def oracle(a: str, b: str) -> str:
    return str(int(a) * int(b))


def is_prime_by_division(p: int) -> bool:
    """Независимый от Миллера–Рабина перебор делителей."""
    if p < 2:
        return False
    if p % 2 == 0:
        return p == 2
    return all(p % d for d in range(3, isqrt(p) + 1, 2))


def naive_dft(a: list[int], omega: int, p: int) -> list[int]:
    """Определение ДПФ: A[k] = sum a[j] * omega^(j*k) mod p, O(N^2)."""
    n = len(a)
    return [sum(a[j] * pow(omega, j * k, p) for j in range(n)) % p for k in range(n)]


def to_int(sign: int, digits: list[int]) -> int:
    return sign * int(limbs.to_string(digits)) if digits else 0


def ntt_convolution(x: list[int], y: list[int], plan: NTTPlan) -> list[int]:
    """Свёртка через спектры: ntt -> поточечное произведение -> intt."""
    n = plan.n
    fx, fy = x + [0] * (n - len(x)), y + [0] * (n - len(y))
    return intt(pointwise_mul(ntt(fx, plan), ntt(fy, plan), plan.p), plan)


# ----------------------------------------------------------------------------
# 1. Умножение: все методы против библиотечного оракула
# ----------------------------------------------------------------------------

class MultiplicationTests(unittest.TestCase):

    def check_pairs(self, pairs):
        for name, func in METHODS:
            for a, b in pairs:
                with self.subTest(method=name, a=a[:25], b=b[:25]):
                    self.assertEqual(func(a, b), oracle(a, b))
                with self.subTest(method=name, swapped=True, a=a[:25], b=b[:25]):
                    self.assertEqual(func(b, a), oracle(b, a))

    def test_edge_pairs_zero_signs_leading_zeros(self):
        self.check_pairs(EDGE_PAIRS)

    def test_very_different_lengths(self):
        self.check_pairs(DIFFERENT_LENGTH_PAIRS)

    def test_sized_pairs_256_to_32768_bits(self):
        self.check_pairs([pair for bits in SIZES_BITS for pair in SIZED_PAIRS[bits]])

    def test_sparse_numbers_with_zero_limbs(self):
        """Регрессия Тоом-3: срезы с нулевыми старшими разрядами."""
        self.check_pairs(SPARSE_PAIRS)
        negated = [("-" + a, b) for a, b in SPARSE_PAIRS[:10]]
        self.check_pairs(negated)

    def test_random_pairs_all_signs(self):
        rng = random.Random(SEED)
        pairs = []
        for _ in range(60):
            a = ''.join(rng.choice('0123456789') for _ in range(rng.randint(1, 700)))
            b = ''.join(rng.choice('0123456789') for _ in range(rng.randint(1, 700)))
            pairs.append((rng.choice(['', '-']) + a, rng.choice(['', '-', '+']) + b))
        self.check_pairs(pairs)

    def test_carries_across_limb_boundaries(self):
        """Переносы на границах разряда 10^9 (школа/Карацуба/Тоом) и 10^3 (NTT)."""
        base = 10 ** 9
        pairs = [(str(base - 1), str(base - 1)), (str(base), str(base)),
                 (str(base ** 2 - 1), str(base - 1)), (str(base ** 3), str(base ** 3 - 1)),
                 ("999", "999"), ("1000", "1000"), ("999999", "1000001")]
        self.check_pairs(pairs)

    def test_recursion_threshold_neighbourhood(self):
        """Длины около порога базы рекурсии (32 разряда = 288 знаков)."""
        pairs = []
        for digits in range(280, 305):
            pairs.append(("9" * digits, "9" * digits))
            pairs.append(("1" + "0" * (digits - 1), "9" * (digits - 7)))
            pairs.append(("9" * digits, "9" * 5))
        self.check_pairs(pairs)

    def test_transform_length_power_of_two_neighbourhood(self):
        """len(x)+len(y)-1 ровно степень двойки и на единицу больше (границы N)."""
        pairs = []
        for k in range(1, 9):
            for extra in (-1, 0, 1):
                len_y = 3
                len_x = 2 ** k - len_y + 1 + extra
                if len_x >= 1:
                    pairs.append(("9" * (NTT_WIDTH * len_x), "9" * (NTT_WIDTH * len_y)))
        self.check_pairs(pairs)

    def test_all_methods_agree_with_each_other(self):
        for a, b in SPARSE_PAIRS[:10] + DIFFERENT_LENGTH_PAIRS:
            results = {name: func(a, b) for name, func in METHODS}
            self.assertEqual(len(set(results.values())), 1, results.keys())

    def test_zero_is_returned_without_sign(self):
        for name, func in METHODS:
            for a, b in (("0", "5"), ("-0", "5"), ("-5", "0"), ("-0", "-0"), ("000", "-7")):
                with self.subTest(method=name, a=a, b=b):
                    self.assertEqual(func(a, b), "0")

    def test_plus_sign_and_whitespace_accepted(self):
        for name, func in METHODS:
            with self.subTest(method=name):
                self.assertEqual(func("+12", "-3"), "-36")
                self.assertEqual(func(" 12 ", "3"), "36")

    def test_invalid_input_rejected(self):
        for name, func in METHODS:
            for bad in ("", "-", "+", "abc", "12a", "1.5", "--1", "1 2"):
                with self.subTest(method=name, bad=bad):
                    with self.assertRaises(ValueError):
                        func(bad, "5")
                    with self.assertRaises(ValueError):
                        func("5", bad)


# ----------------------------------------------------------------------------
# 2. Длинная арифметика над разрядами (limbs.py)
# ----------------------------------------------------------------------------

class LimbsTests(unittest.TestCase):

    def test_parse_order_and_normalization(self):
        self.assertEqual(limbs.parse("1234567890123"), (1, [567890123, 1234]))
        self.assertEqual(limbs.parse("-000"), (-1, []))
        self.assertEqual(limbs.parse("0000123", 3), (1, [123]))
        self.assertEqual(limbs.parse("1000000000"), (1, [0, 1]))

    def test_to_string_round_trip(self):
        rng = random.Random(SEED)
        for width in (3, 9):
            for _ in range(300):
                number = rng.getrandbits(rng.randint(1, 200))
                sign, digits = limbs.parse(str(number), width)
                self.assertEqual(limbs.to_string(digits, sign, width), str(number))
                self.assertEqual(limbs.to_string(digits, -1, width),
                                 str(-number) if number else "0")

    def test_zero_representation(self):
        self.assertEqual(limbs.to_string([]), "0")
        self.assertEqual(limbs.to_string([0, 0], -1), "0")

    def test_add_sub_cmp_shift_against_int(self):
        rng = random.Random(SEED)
        for _ in range(400):
            a = rng.getrandbits(rng.randint(1, 300)) * rng.choice([1, 10 ** 18, 10 ** 27])
            b = rng.getrandbits(rng.randint(1, 300))
            _, x = limbs.parse(str(a))
            _, y = limbs.parse(str(b))
            self.assertEqual(to_int(1, limbs.add(x, y)), a + b)
            self.assertEqual(limbs.cmp(x, y), (a > b) - (a < b))
            if a >= b:
                self.assertEqual(to_int(1, limbs.sub(x, y)), a - b)
            k = rng.randint(0, 5)
            self.assertEqual(to_int(1, limbs.shift(x, k)), a * 10 ** (9 * k))

    def test_signed_operations_against_int(self):
        rng = random.Random(SEED + 1)
        for _ in range(400):
            a = rng.randint(-10 ** 40, 10 ** 40)
            b = rng.randint(-10 ** 40, 10 ** 40)
            sa, x = limbs.parse(str(a))
            sb, y = limbs.parse(str(b))
            self.assertEqual(to_int(*limbs.signed_add(sa, x, sb, y)), a + b)
            self.assertEqual(to_int(*limbs.signed_sub(sa, x, sb, y)), a - b)

    def test_div_small_exact_and_inexact(self):
        for divisor in (2, 12, 24):
            for q in (0, 1, 10 ** 9 - 1, 10 ** 30 + 7):
                sign, x = limbs.parse(str(q * divisor))
                got_sign, got = limbs.div_small(sign, x, divisor)
                self.assertEqual(to_int(got_sign, got), q)
        sign, x = limbs.parse("25")
        with self.assertRaises(ArithmeticError):
            limbs.div_small(sign, x, 12)


# ----------------------------------------------------------------------------
# 3. Прямая линейная и циклическая свёртка
# ----------------------------------------------------------------------------

class ConvolutionTests(unittest.TestCase):

    def test_known_values(self):
        a, b = [1, 2, 3], [4, 5]
        self.assertEqual(linear_convolution(a, b), [4, 13, 22, 15])
        self.assertEqual(cyclic_convolution(a, b, 4), [4, 13, 22, 15])
        self.assertEqual(cyclic_convolution(a, b, 3), [19, 13, 22])
        self.assertEqual(cyclic_convolution(a, b, 6), [4, 13, 22, 15, 0, 0])

    def test_empty_inputs(self):
        self.assertEqual(linear_convolution([], [1, 2]), [])
        self.assertEqual(linear_convolution([1], []), [])
        self.assertEqual(linear_convolution([], []), [])

    def test_commutative_and_length(self):
        rng = random.Random(SEED)
        for _ in range(100):
            x = [rng.randint(-50, 50) for _ in range(rng.randint(1, 30))]
            y = [rng.randint(-50, 50) for _ in range(rng.randint(1, 30))]
            line = linear_convolution(x, y)
            self.assertEqual(len(line), len(x) + len(y) - 1)
            self.assertEqual(line, linear_convolution(y, x))

    def test_cyclic_equals_folded_linear(self):
        rng = random.Random(SEED + 1)
        for _ in range(100):
            x = [rng.randint(-50, 50) for _ in range(rng.randint(1, 30))]
            y = [rng.randint(-50, 50) for _ in range(rng.randint(1, 30))]
            line = linear_convolution(x, y)
            for period in range(max(len(x), len(y)), len(line) + 3):
                folded = [0] * period
                for k, value in enumerate(line):
                    folded[k % period] += value
                self.assertEqual(cyclic_convolution(x, y, period), folded)

    def test_convolution_plus_carries_is_integer_product(self):
        rng = random.Random(SEED + 2)
        for _ in range(100):
            a, b = rng.getrandbits(80), rng.getrandbits(60)
            x = [int(c) for c in reversed(str(a))]
            y = [int(c) for c in reversed(str(b))]
            digits, carry = linear_convolution(x, y), 0
            for i, value in enumerate(digits):
                carry, digits[i] = divmod(value + carry, 10)
            while carry:
                carry, d = divmod(carry, 10)
                digits.append(d)
            self.assertEqual(int(''.join(map(str, reversed(digits)))), a * b)

    def test_invalid_period_rejected(self):
        for bad_n in (0, -1):
            with self.assertRaises(ValueError):
                cyclic_convolution([1], [1], bad_n)
        with self.assertRaises(ValueError):
            cyclic_convolution([1, 2, 3], [1], 2)
        with self.assertRaises(ValueError):
            cyclic_convolution([1], [1, 2, 3], 2)


# ----------------------------------------------------------------------------
# 4. NTT: выбор поля, корень из единицы, обратные элементы
# ----------------------------------------------------------------------------

class PlanTransformTests(unittest.TestCase):

    def test_length_and_bound(self):
        n, bound = plan_transform([1] * 5, [1] * 3)
        self.assertEqual((n, bound), (8, 3 * (NTT_BASE - 1) ** 2))   # 5+3-1 = 7 -> 8
        n, bound = plan_transform([1] * 4, [1] * 5)
        self.assertEqual((n, bound), (8, 4 * (NTT_BASE - 1) ** 2))   # 8 уже степень двойки
        n, _ = plan_transform([1] * 5, [1] * 5)
        self.assertEqual(n, 16)                                      # 9 -> 16
        self.assertEqual(plan_transform([7], [9])[0], 1)

    def test_empty_operand(self):
        self.assertEqual(plan_transform([], [1, 2]), (1, 0))
        self.assertEqual(plan_transform([1], []), (1, 0))

    def test_length_is_minimal_power_of_two_covering_linear_convolution(self):
        for lx in range(1, 40):
            for ly in range(1, 40):
                n, _ = plan_transform([1] * lx, [1] * ly)
                self.assertEqual(n & (n - 1), 0)
                self.assertGreaterEqual(n, lx + ly - 1)
                self.assertLess(n // 2, lx + ly - 1 if n > 1 else 1)


class FieldSelectionTests(unittest.TestCase):

    CASES = [(n, bound) for n in (1, 2, 4, 8, 64, 512, 4096)
             for bound in (1, 1000, 10 ** 6, 10 ** 9, 2 ** 40)]

    def test_prime_root_order_and_inverses(self):
        for n, bound in self.CASES:
            with self.subTest(n=n, bound=bound):
                plan = choose_field(n, bound)
                p = plan.p
                self.assertEqual((plan.n, plan.bound), (n, bound))
                self.assertGreater(p, bound)                       # вычеты коэффициентов однозначны
                self.assertEqual((p - 1) % n, 0)                   # корень порядка N существует
                self.assertTrue(is_prime_by_division(p))
                self.assertEqual(pow(plan.omega, n, p), 1)
                if n > 1:
                    self.assertEqual(pow(plan.omega, n // 2, p), p - 1)   # порядок ровно N
                self.assertEqual(plan.omega * plan.omega_inv % p, 1)
                self.assertEqual(n * plan.n_inv % p, 1)
                validate_plan(plan)

    def test_root_has_exact_order_for_small_n(self):
        for n in (2, 4, 8, 16, 32, 64):
            plan = choose_field(n, 10 ** 6)
            powers = [pow(plan.omega, k, plan.p) for k in range(n)]
            self.assertEqual(len(set(powers)), n)                  # omega^0..omega^(N-1) различны
            self.assertEqual(powers[0], 1)
            self.assertTrue(all(v != 1 for v in powers[1:]))

    def test_prime_is_the_smallest_suitable(self):
        for n in (4, 8, 64):
            for bound in (10, 1000, 10 ** 5):
                p = choose_field(n, bound).p
                for candidate in range(bound + 1, p):
                    if (candidate - 1) % n == 0:
                        self.assertFalse(is_prime_by_division(candidate), (n, bound, candidate))

    def test_bound_multiple_of_n_does_not_skip_prime(self):
        """bound = c*n, а c*n + 1 простое: p = bound + 1 допустимо и минимально."""
        self.assertEqual(choose_field(4, 4).p, 5)
        self.assertEqual(choose_field(2, 4).p, 5)
        self.assertEqual(choose_field(8, 16).p, 17)

    def test_transitions_through_next_prime(self):
        """Оценка на границе: bound = p-1 оставляет p, bound = p переходит к следующему."""
        for n in (1, 2, 64, 512):
            bound = 10 ** 6
            for _ in range(4):
                p = choose_field(n, bound).p
                self.assertEqual(choose_field(n, p - 1).p, p)
                self.assertEqual(choose_field(n, p - n).p, p)
                nxt = choose_field(n, p).p
                self.assertGreater(nxt, p)
                self.assertEqual((nxt - 1) % n, 0)
                self.assertTrue(is_prime_by_division(nxt))
                for candidate in range(p + 1, nxt):                # между ними подходящих простых нет
                    if (candidate - 1) % n == 0:
                        self.assertFalse(is_prime_by_division(candidate))
                bound = p

    def test_invalid_arguments(self):
        for bad_n in (0, -4, 3, 6, 12, 100):
            with self.assertRaises(ValueError):
                choose_field(bad_n, 1000)
        with self.assertRaises(ValueError):
            choose_field(8, 2 ** 64)


# ----------------------------------------------------------------------------
# 5. NTT: преобразования и свёртка
# ----------------------------------------------------------------------------

class TransformTests(unittest.TestCase):

    def test_matches_definition_of_dft(self):
        rng = random.Random(SEED)
        for k in range(0, 7):
            n = 1 << k
            plan = choose_field(n, 10 ** 6)
            a = [rng.randrange(plan.p) for _ in range(n)]
            self.assertEqual(ntt(a, plan), naive_dft(a, plan.omega, plan.p), n)
            # обратное преобразование — ДПФ по omega^-1, делённое на N
            expected = [v * plan.n_inv % plan.p for v in naive_dft(a, plan.omega_inv, plan.p)]
            self.assertEqual(intt(a, plan), expected, n)

    def test_inverse_both_directions_up_to_4096(self):
        rng = random.Random(SEED)
        for k in range(13):
            n = 1 << k
            plan = choose_field(n, 10 ** 6 + n)
            v = [rng.randrange(plan.p) for _ in range(n)]
            with self.subTest(n=n):
                self.assertEqual(intt(ntt(v, plan), plan), v)
                self.assertEqual(ntt(intt(v, plan), plan), v)

    def test_unit_impulse_and_constant(self):
        plan = choose_field(16, 1000)
        impulse = [1] + [0] * 15
        self.assertEqual(ntt(impulse, plan), [1] * 16)
        self.assertEqual(ntt([1] * 16, plan), [16 % plan.p] + [0] * 15)

    def test_linearity(self):
        rng = random.Random(SEED)
        plan = choose_field(32, 10 ** 6)
        a = [rng.randrange(plan.p) for _ in range(32)]
        b = [rng.randrange(plan.p) for _ in range(32)]
        c = 12345
        lhs = ntt([(c * u + v) % plan.p for u, v in zip(a, b)], plan)
        fa, fb = ntt(a, plan), ntt(b, plan)
        self.assertEqual(lhs, [(c * u + v) % plan.p for u, v in zip(fa, fb)])

    def test_input_is_not_modified(self):
        plan = choose_field(8, 1000)
        a = [1, 2, 3, 4, 5, 6, 7, 8]
        snapshot = list(a)
        ntt(a, plan)
        intt(a, plan)
        self.assertEqual(a, snapshot)


class ConvolutionViaNTTTests(unittest.TestCase):

    def test_linear_convolution_against_direct(self):
        for x, y in CONVOLUTION_PAIRS:
            n, bound = plan_transform(x, y)
            plan = choose_field(n, bound)
            with self.subTest(len_x=len(x), len_y=len(y), n=n):
                self.assertEqual(ntt_convolution(x, y, plan)[:len(x) + len(y) - 1],
                                 linear_convolution(x, y))

    def test_longer_transform_than_necessary(self):
        for x, y in CONVOLUTION_PAIRS[:15]:
            n, bound = plan_transform(x, y)
            plan = choose_field(4 * n, bound)
            conv = linear_convolution(x, y)
            got = ntt_convolution(x, y, plan)
            self.assertEqual(got[:len(conv)], conv)
            self.assertTrue(all(v == 0 for v in got[len(conv):]))

    def test_cyclic_convolution_with_wraparound_against_direct(self):
        rng = random.Random(SEED)
        checked = 0
        for _ in range(60):
            x = [rng.randrange(NTT_BASE) for _ in range(rng.randint(1, 20))]
            y = [rng.randrange(NTT_BASE) for _ in range(rng.randint(1, 20))]
            bound = min(len(x), len(y)) * (NTT_BASE - 1) ** 2
            n = 1
            while n < max(len(x), len(y)):
                n <<= 1
            while n <= len(x) + len(y) - 1:                        # N не больше длины линейной свёртки
                plan = choose_field(n, bound)
                self.assertEqual(ntt_convolution(x, y, plan), cyclic_convolution(x, y, n))
                checked += 1
                n <<= 1
        self.assertGreater(checked, 30)

    def test_maximal_coefficients_are_recovered_exactly(self):
        """Все разряды 999: центральный коэффициент равен оценке bound — худший случай."""
        for k in (1, 2, 5, 16, 33, 100):
            x = y = [NTT_BASE - 1] * k
            n, bound = plan_transform(x, y)
            plan = choose_field(n, bound)
            got = ntt_convolution(x, y, plan)[:2 * k - 1]
            self.assertEqual(got, linear_convolution(x, y))
            self.assertEqual(max(got), bound)
            self.assertLess(bound, plan.p)

    def test_too_small_modulus_would_corrupt_result(self):
        """Обоснование p > bound: при p <= bound вычеты коэффициентов искажаются."""
        k = 8
        x = y = [NTT_BASE - 1] * k
        n, bound = plan_transform(x, y)
        good = choose_field(n, bound)
        small_p = choose_field(n, 1000).p                          # p ≡ 1 (mod N), но p << bound
        self.assertLess(small_p, bound)
        small = NTTPlan(n, small_p, choose_field(n, 1000).omega, choose_field(n, 1000).omega_inv,
                        pow(n, -1, small_p), 1000)
        fx, fy = x + [0] * (n - k), y + [0] * (n - k)
        wrong = intt(pointwise_mul(ntt(fx, small), ntt(fy, small), small_p), small)
        self.assertNotEqual(wrong[:2 * k - 1], linear_convolution(x, y))
        self.assertEqual(ntt_convolution(x, y, good)[:2 * k - 1], linear_convolution(x, y))


# ----------------------------------------------------------------------------
# 6. Ошибочные внутренние параметры преобразования
# ----------------------------------------------------------------------------

class PlanValidationTests(unittest.TestCase):

    def setUp(self):
        self.good = choose_field(8, 10 ** 6)

    def test_good_plan_accepted(self):
        validate_plan(self.good)
        validate_plan(choose_field(1, 100))

    def test_broken_plans_rejected(self):
        good = self.good
        broken = {
            "N не степень двойки": replace(good, n=6),
            "N = 0": replace(good, n=0),
            "N < 0": replace(good, n=-8),
            "p составное": replace(good, p=100),
            "p = 1": replace(good, p=1),
            "p-1 не кратно N": NTTPlan(8, 101, 1, 1, pow(8, -1, 101), 100),
            "omega = 1 (порядок 1)": replace(good, omega=1),
            "omega порядка N/2": replace(good, omega=pow(good.omega, 2, good.p)),
            "omega = 0": replace(good, omega=0),
            "omega_inv неверен": replace(good, omega_inv=7),
            "n_inv неверен": replace(good, n_inv=7),
            "p не больше оценки": replace(good, bound=good.p),
            "оценка выше p": replace(good, bound=good.p + 5),
        }
        for label, plan in broken.items():
            with self.subTest(label):
                with self.assertRaises(ValueError):
                    validate_plan(plan)

    def test_transforms_reject_broken_plan(self):
        broken = replace(self.good, omega=1)
        for func in (ntt, intt):
            with self.assertRaises(ValueError):
                func([0] * 8, broken)

    def test_transforms_reject_wrong_input_length(self):
        for func in (ntt, intt):
            for bad_len in (0, 1, 7, 9, 16):
                with self.subTest(func=func.__name__, length=bad_len):
                    with self.assertRaises(ValueError):
                        func([0] * bad_len, self.good)

    def test_unsafe_prime_search_inputs_rejected(self):
        with self.assertRaises(ValueError):
            choose_field(6, 100)
        with self.assertRaises(ValueError):
            choose_field(8, 2 ** 70)


# ----------------------------------------------------------------------------
# 7. Сохранение промежуточных результатов
# ----------------------------------------------------------------------------

class IntermediateResultsTests(unittest.TestCase):

    def test_recursion_depth_and_calls_recorded(self):
        small_a, small_b = SIZED_PAIRS[2048][0]
        big_a, big_b = SIZED_PAIRS[32768][0]
        for name, func in (("karatsuba", karatsuba_multiply), ("toom-3", toom_multiply)):
            small, big = {}, {}
            func(small_a, small_b, small)
            func(big_a, big_b, big)
            with self.subTest(method=name):
                self.assertGreaterEqual(small['depth'], 0)
                self.assertGreaterEqual(small['calls'], 1)
                self.assertGreater(big['depth'], small['depth'])
                self.assertGreater(big['calls'], small['calls'])

    def test_no_recursion_below_threshold(self):
        for func in (karatsuba_multiply, toom_multiply):
            stats = {}
            func("123456789", "987654321", stats)
            self.assertEqual(stats, {})

    def test_stats_do_not_change_result(self):
        a, b = SIZED_PAIRS[8192][0]
        for func in (karatsuba_multiply, toom_multiply, fft_multiply):
            self.assertEqual(func(a, b, {}), func(a, b))

    def test_fft_saves_transform_parameters(self):
        a, b = SIZED_PAIRS[2048][0]
        stats = {}
        fft_multiply(a, b, stats)
        plan = stats['plan']
        _, x = limbs.parse(a, NTT_WIDTH)
        _, y = limbs.parse(b, NTT_WIDTH)
        self.assertEqual((plan.n, plan.bound), plan_transform(x, y))
        self.assertEqual(plan, choose_field(plan.n, plan.bound))
        self.assertGreaterEqual(plan.n, len(x) + len(y) - 1)
        self.assertGreater(plan.p, plan.bound)
        validate_plan(plan)

    def test_fft_zero_operand_needs_no_plan(self):
        stats = {}
        self.assertEqual(fft_multiply("0", "123", stats), "0")
        self.assertNotIn('plan', stats)


# ----------------------------------------------------------------------------
# 8. Норматив по времени (не более 0,05 с на операцию до 2048 бит)
# ----------------------------------------------------------------------------

class TimeLimitTests(unittest.TestCase):

    LIMIT_S = 0.05

    def test_up_to_2048_bits_within_limit(self):
        pairs = SIZED_PAIRS[256] + SIZED_PAIRS[2048]
        for name, func in METHODS:
            for a, b in pairs:
                best = float("inf")
                for _ in range(3):
                    start = time.perf_counter()
                    func(a, b)
                    best = min(best, time.perf_counter() - start)
                with self.subTest(method=name, bits=len(bin(int(a.lstrip('-')))) - 2):
                    self.assertLessEqual(best, self.LIMIT_S)


if __name__ == "__main__":
    unittest.main(verbosity=2)