"""Прямое вычисление линейной и циклической свёрток конечных последовательностей."""

import random


def linear_convolution(a: list[int], b: list[int]) -> list[int]:
    """c[k] = sum(a[i] * b[j]) по i + j == k; длина len(a) + len(b) - 1."""
    if not a or not b:
        return []
    result = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            result[i + j] += ai * bj
    return result


def cyclic_convolution(a: list[int], b: list[int], n: int) -> list[int]:
    """c[k] = sum(a[i] * b[j]) по (i + j) % n == k; длины не больше n."""
    if n < 1 or n < max(len(a), len(b)):
        raise ValueError(f"период {n} меньше длины последовательности или меньше 1")
    result = [0] * n
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            result[(i + j) % n] += ai * bj
    return result


if __name__ == "__main__":
    a, b = [1, 2, 3], [4, 5]
    print("линейная:", linear_convolution(a, b))
    for period in (4, 3):
        print(f"циклическая, n={period}:", cyclic_convolution(a, b, period))

    rng = random.Random(2026)
    for _ in range(200):
        x = [rng.randint(-50, 50) for _ in range(rng.randint(1, 30))]
        y = [rng.randint(-50, 50) for _ in range(rng.randint(1, 30))]
        line = linear_convolution(x, y)
        assert line == linear_convolution(y, x)
        for period in range(max(len(x), len(y)), len(line) + 3):
            folded = [0] * period
            for k, value in enumerate(line):
                folded[k % period] += value
            assert cyclic_convolution(x, y, period) == folded
    print("Свёртки согласованы.")

    digits = linear_convolution([1, 2, 3], [4, 5, 6])
    carry = 0
    for i, value in enumerate(digits):
        carry, digits[i] = divmod(value + carry, 10)
    while carry:
        carry, digit = divmod(carry, 10)
        digits.append(digit)
    number = int(''.join(map(str, reversed(digits))))
    print("свёртка + переносы:", number)
    assert number == 321 * 654

    assert linear_convolution([], [1, 2]) == []
    assert linear_convolution([], []) == []
    for bad_n in (0, -1):
        try:
            cyclic_convolution([1], [1], bad_n)
            assert False, f"период {bad_n} должен быть отклонён"
        except ValueError:
            pass
    try:
        cyclic_convolution([1, 2, 3], [1], 2)
        assert False, "период короче последовательности должен быть отклонён"
    except ValueError:
        pass
    print("Пустые входы и некорректный период: ок")

    print("Тесты пройдены.")