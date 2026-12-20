"""Представление длинных чисел: разряды по 9 десятичных цифр, младший разряд первым."""

BASE = 10 ** 9
WIDTH = 9


def parse(number: str, width: int = WIDTH) -> tuple[int, list[int]]:
    """Знак и разряды от младшего к старшему; ноль — пустой список."""
    text = number.strip()
    sign = 1
    if text[:1] in ('+', '-'):
        sign = -1 if text[0] == '-' else 1
        text = text[1:]
    if not text.isdecimal():
        raise ValueError(f"некорректное число: {number!r}")
    text = text.lstrip('0')
    return sign, [int(text[max(0, end - width):end]) for end in range(len(text), 0, -width)]


def to_string(limbs: list[int], sign: int = 1, width: int = WIDTH) -> str:
    end = len(limbs)
    while end and limbs[end - 1] == 0:
        end -= 1
    if not end:
        return '0'
    text = str(limbs[end - 1]) + ''.join(str(v).zfill(width) for v in reversed(limbs[:end - 1]))
    return text if sign > 0 else '-' + text


def add(a: list[int], b: list[int]) -> list[int]:
    if len(a) < len(b):
        a, b = b, a
    result = []
    carry = 0
    for i, ai in enumerate(a):
        carry, digit = divmod(ai + (b[i] if i < len(b) else 0) + carry, BASE)
        result.append(digit)
    if carry:
        result.append(carry)
    return result


def sub(a: list[int], b: list[int]) -> list[int]:
    """Разность a - b при a >= b >= 0."""
    result = []
    borrow = 0
    for i, ai in enumerate(a):
        digit = ai - (b[i] if i < len(b) else 0) - borrow
        borrow = digit < 0
        result.append(digit + BASE if borrow else digit)
    while result and result[-1] == 0:
        result.pop()
    return result


def shift(x: list[int], k: int) -> list[int]:
    """Умножение на BASE**k."""
    return [0] * k + x if x else []

def cmp(a: list[int], b: list[int]) -> int:
    """Знак разности a - b для нормализованных a, b."""
    if len(a) != len(b):
        return 1 if len(a) > len(b) else -1
    for i in range(len(a) - 1, -1, -1):
        if a[i] != b[i]:
            return 1 if a[i] > b[i] else -1
    return 0


def signed_add(sign_a: int, a: list[int], sign_b: int, b: list[int]) -> tuple[int, list[int]]:
    if sign_a == sign_b:
        return sign_a, add(a, b)
    order = cmp(a, b)
    if order == 0:
        return 1, []
    if order > 0:
        return sign_a, sub(a, b)
    return sign_b, sub(b, a)


def signed_sub(sign_a: int, a: list[int], sign_b: int, b: list[int]) -> tuple[int, list[int]]:
    return signed_add(sign_a, a, -sign_b, b)


def div_small(sign_a: int, a: list[int], c: int) -> tuple[int, list[int]]:
    """Точное деление на малую константу: остаток обязан оказаться нулём."""
    quotient = []
    remainder = 0
    for limb in reversed(a):
        digit, remainder = divmod(remainder * BASE + limb, c)
        quotient.append(digit)
    if remainder:
        raise ArithmeticError(f"{c} не делит число нацело")
    quotient.reverse()
    while quotient and quotient[-1] == 0:
        quotient.pop()
    return sign_a, quotient