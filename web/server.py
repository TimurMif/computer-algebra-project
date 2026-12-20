"""Веб-калькулятор умножения больших чисел: HTTP-сервер и API.

Только стандартная библиотека Python. Ядро (school_multiplication, karatsuba,
toom_cook, ntt_multiplication) лежит в корне проекта и не знает о сервере.

Запуск из корня проекта:   python -m web.server
Затем откройте:            http://localhost:8000

Маршруты:
  GET  /                  страница калькулятора (web/static/index.html)
  GET  /<файл>            статика из web/static/
  GET  /api/methods       список методов и ограничения (для построения интерфейса)
  POST /api/multiply      {"a": "123", "b": "-456", "method": "karatsuba"}

Настройки через переменные окружения: HOST (0.0.0.0), PORT (8000),
MAX_DIGITS (0 — без ограничения; число > 0 задаёт предельную длину числа в знаках).
"""

import json
import mimetypes
import os
import re
import sys
import threading
import time
import traceback
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

# ядро лежит в корне проекта: работает и `python -m web.server`, и `python web/server.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

sys.set_int_max_str_digits(0)  # оракул str(int(a) * int(b)) для длинных чисел

import karatsuba
import limbs
import toom_cook
from ntt_multiplication import NTT_WIDTH, fft_multiply
from school_multiplication import school_multiply

STATIC_DIR = Path(__file__).resolve().parent / "static"
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))
MAX_DIGITS = int(os.environ.get("MAX_DIGITS", "0"))          # 0 — без ограничения длины
MAX_BODY_BYTES = 2 * MAX_DIGITS + 4096 if MAX_DIGITS else None

NUMBER_RE = re.compile(r"[+-]?[0-9]+")

# быстрые операции повторяем и берём лучшее время: один замер длиной в
# микросекунды — это шум планировщика, а не время алгоритма
FAST_RUN_S = 0.005
EXTRA_RUNS = 9

# замеры идут по одному: иначе одновременные запросы искажают время друг друга
COMPUTE_LOCK = threading.Lock()


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


# id метода -> (название, асимптотика, функция, принимает ли stats)
METHODS = {
    "school": ("Школьный", "O(n²)", school_multiply, False),
    "karatsuba": ("Карацуба", "O(n^1.585)", karatsuba.karatsuba_multiply, True),
    "toom": ("Тоом-3", "O(n^1.465)", toom_cook.toom_multiply, True),
    "fft": ("БПФ (NTT)", "O(n log n)", fft_multiply, True),
}


def methods_info() -> dict:
    return {
        "methods": [{"id": key, "label": label, "complexity": complexity}
                    for key, (label, complexity, _, _) in METHODS.items()],
        "max_digits": MAX_DIGITS or None,   # None — без ограничения
    }


def _clean_number(value, name: str) -> str:
    if not isinstance(value, str):
        raise ApiError(HTTPStatus.BAD_REQUEST, f"{name}: ожидается строка с числом")
    text = value.strip()
    if not text:
        raise ApiError(HTTPStatus.BAD_REQUEST, f"{name}: поле пустое")
    if not NUMBER_RE.fullmatch(text):
        raise ApiError(HTTPStatus.BAD_REQUEST,
                       f"{name}: допустимы только цифры и необязательный знак + или -")
    digits = len(text.lstrip("+-"))
    if MAX_DIGITS and digits > MAX_DIGITS:
        raise ApiError(HTTPStatus.BAD_REQUEST,
                       f"{name}: {digits} знаков, предел — {MAX_DIGITS}")
    return text


def _measure(func, takes_stats: bool, a: str, b: str):
    """(результат, лучшее время в секундах, число запусков, stats первого запуска)."""
    def call(stats):
        return func(a, b, stats) if takes_stats else func(a, b)

    stats: dict = {}
    with COMPUTE_LOCK:
        start = time.perf_counter()
        result = call(stats)
        best = time.perf_counter() - start
        runs = 1
        if best < FAST_RUN_S:
            for _ in range(EXTRA_RUNS):
                start = time.perf_counter()
                call({})  # свежий словарь: stats накапливает счётчики между вызовами
                best = min(best, time.perf_counter() - start)
            runs += EXTRA_RUNS
    return result, best, runs, stats


def _details(method: str, a: str, b: str, stats: dict) -> dict:
    """Параметры метода для показа в интерфейсе. Большие числа — строками:
    JavaScript теряет точность выше 2^53."""
    if method == "school":
        _, x = limbs.parse(a)
        _, y = limbs.parse(b)
        return {"limbs_a": len(x), "limbs_b": len(y), "limb_products": len(x) * len(y)}
    if method in ("karatsuba", "toom"):
        base = karatsuba.SCHOOL_LIMIT if method == "karatsuba" else toom_cook.TOOM_LIMIT
        calls = stats.get("calls", 0)
        return {"recursion_depth": stats.get("depth", 0) if calls else None,
                "recursive_calls": calls, "base_case_limbs": base}
    plan = stats.get("plan")
    if plan is None:  # один из множителей равен нулю: преобразование не нужно
        return {"plan": None}
    return {"limb_width": NTT_WIDTH, "n": plan.n,
            **{key: str(value) for key, value in asdict(plan).items() if key != "n"}}


def run(method: str, a, b) -> dict:
    """Умножение выбранным методом: результат, время и параметры метода."""
    if method not in METHODS:
        raise ApiError(HTTPStatus.BAD_REQUEST, f"неизвестный метод: {method!r}")
    a = _clean_number(a, "Первое число")
    b = _clean_number(b, "Второе число")
    label, complexity, func, takes_stats = METHODS[method]

    result, seconds, runs, stats = _measure(func, takes_stats, a, b)
    matches = result == str(int(a) * int(b))  # независимый оракул, вне замера

    return {
        "method": method,
        "label": label,
        "complexity": complexity,
        "result": result,
        "digits": len(result.lstrip("-")),
        "time_ms": round(seconds * 1000, 6),
        "runs": runs,
        "matches_int": matches,
        "details": _details(method, a, b, stats),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "FastMulCalc/1.0"

    # ---- ответы ----------------------------------------------------------
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if not getattr(self, "_head_only", False):
            self.wfile.write(body)

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json(status, {"error": message})

    # ---- GET -------------------------------------------------------------
    def do_HEAD(self) -> None:  # для curl -I и проверок работоспособности
        self._head_only = True
        self.do_GET()

    def do_GET(self) -> None:
        path = unquote(urlsplit(self.path).path)
        if path == "/api/methods":
            self._send_json(HTTPStatus.OK, methods_info())
        elif path.startswith("/api/"):
            self._send_error_json(HTTPStatus.NOT_FOUND, "нет такого маршрута")
        else:
            self._serve_static(path)

    def _serve_static(self, path: str) -> None:
        relative = path.lstrip("/") or "index.html"
        root = STATIC_DIR.resolve()
        target = (root / relative).resolve()
        try:
            target.relative_to(root)  # защита от выхода из папки (../)
        except ValueError:
            return self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain; charset=utf-8")
        if not target.is_file():
            hint = ("Файл не найден. Создайте web/static/index.html."
                    if relative == "index.html" else "Файл не найден.")
            return self._send(HTTPStatus.NOT_FOUND, hint.encode("utf-8"),
                              "text/plain; charset=utf-8")
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type in (
                "application/javascript", "application/json"):
            content_type += "; charset=utf-8"
        self._send(HTTPStatus.OK, target.read_bytes(), content_type)

    # ---- POST ------------------------------------------------------------
    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/multiply":
            return self._send_error_json(HTTPStatus.NOT_FOUND, "нет такого маршрута")
        try:
            payload = self._read_json()
            reply = run(payload.get("method"), payload.get("a"), payload.get("b"))
        except ApiError as error:
            return self._send_error_json(error.status, error.message)
        except Exception:  # любая непредвиденная ошибка: в журнал, клиенту — общее сообщение
            traceback.print_exc()
            return self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                                         "внутренняя ошибка сервера")
        self._send_json(HTTPStatus.OK, reply)

    def _read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise ApiError(HTTPStatus.LENGTH_REQUIRED, "нужен заголовок Content-Length")
        if length < 0 or (MAX_BODY_BYTES is not None and length > MAX_BODY_BYTES):
            raise ApiError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "слишком большой запрос")
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ApiError(HTTPStatus.BAD_REQUEST, "тело запроса — не корректный JSON")
        if not isinstance(payload, dict):
            raise ApiError(HTTPStatus.BAD_REQUEST, "ожидается JSON-объект")
        return payload

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(f"[{self.log_date_time_string()}] {fmt % args}\n")


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Калькулятор: http://localhost:{PORT}  (Ctrl+C — остановить)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановлено.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
