"""Школьный метод умножения («в столбик»), O(n*m) по числу разрядов."""

from limbs import BASE, parse, to_string


def mul_limbs(x: list[int], y: list[int]) -> list[int]:
    """Столбик над разрядами; используется и как база рекурсии Карацубы и Тоома."""
    product = [0] * (len(x) + len(y))
    for i, xi in enumerate(x):
        carry = 0
        for j, yj in enumerate(y):
            carry, product[i + j] = divmod(xi * yj + product[i + j] + carry, BASE)
        product[i + len(y)] = carry
    while product and product[-1] == 0:
        product.pop()
    return product


def school_multiply(a: str, b: str) -> str:
    sign_a, x = parse(a)
    sign_b, y = parse(b)
    return to_string(mul_limbs(x, y), sign_a * sign_b)


if __name__ == "__main__":
    tests = [
        ("0", "12345"),
        ("123", "456"),
        ("-123", "456"),
        ("-123", "-456"),
        ("999", "999"),
        ("123456789", "987654321"),
        ("000123", "0456"),
        ("250", "2503"),
    ]

    for a, b in tests:
        expected = str(int(a) * int(b))
        got = school_multiply(a, b)
        print(f"{a:>15} * {b:>15} = {got:>30}")
        assert got == expected, f"FAIL: {a}*{b} -> {got}, ожидалось {expected}"

    a, b = "9" * 400, "7" * 350
    assert school_multiply(a, b) == str(int(a) * int(b))
    print("Длинная пара 400x350 знаков: ok")

    for long, short in [("9" * 1000, "7"), ("123", "0" * 500 + "456"),
                        ("5", "9" * 617)]:
        assert school_multiply(long, short) == str(int(long) * int(short))
        assert school_multiply(short, long) == str(int(short) * int(long))
    print("Числа существенно разной длины: ок")
    print("Тесты пройдены.")