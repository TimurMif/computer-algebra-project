/* Калькулятор умножения больших чисел: клиентская часть.
   Работает с API из web/server.py: GET /api/methods, POST /api/multiply. */

(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const NUMBER_RE = /^[+-]?\d+$/;
  const MAX_TAPE_GROUPS = 8;      // групп по 3 цифры в одной строке ленты (не больше)
  const MIN_TAPE_GROUPS = 2;
  const BITS_PER_DIGIT = Math.log2(10);   // 3,3219…: перевод десятичных знаков в биты
  const SLOW_SCHOOL_DIGITS = 60000;       // выше этого школьный метод считается десятки секунд
  const RANDOM_CHUNK = 65536;             // предел crypto.getRandomValues за один вызов

  const nf = new Intl.NumberFormat("ru-RU");
  const sig3 = new Intl.NumberFormat("ru-RU", { maximumSignificantDigits: 3 });
  const plurals = new Intl.PluralRules("ru");

  const el = {
    form: $("calc"),
    a: $("a"), b: $("b"),
    aCount: $("a-count"), bCount: $("b-count"),
    aError: $("a-error"), bError: $("b-error"),
    hint: $("numbers-hint"), sizeNote: $("size-note"),
    methodList: $("method-list"),
    run: $("run"), compareBtn: $("compare-btn"),
    randomDigits: $("random-digits"), randomUnit: $("random-unit"), randomBtn: $("random-btn"),
    globalError: $("global-error"), status: $("status"),
    result: $("result"),
    tape: $("tape"), tapeScroll: $("tape-scroll"), tapeText: $("tape-text"),
    readoutEmpty: $("readout-empty"), readoutBody: $("readout-body"),
    timeValue: $("time-value"), timeUnit: $("time-unit"), timeNote: $("time-note"),
    facts: $("facts"), details: $("details"), copy: $("copy"),
    compare: $("compare"), compareNote: $("compare-note"), bars: $("bars"),
  };

  const state = {
    methods: [],
    maxDigits: null,     // null — сервер не ограничивает длину
    last: null,          // последний результат умножения
    perRow: MAX_TAPE_GROUPS,
    busy: false,
  };

  /* ---------- вспомогательное ---------- */

  function plural(n, forms) {
    const rule = plurals.select(n);
    return rule === "one" ? forms[0] : rule === "few" ? forms[1] : forms[2];
  }

  const digitsWord = (n) => plural(n, ["знак", "знака", "знаков"]);
  const bitsWord = (n) => plural(n, ["бит", "бита", "бит"]);

  /** Приблизительный размер в битах по числу десятичных знаков. */
  const bitsOf = (digits) => Math.round(digits * BITS_PER_DIGIT);
  const bitsText = (digits) => `≈ ${nf.format(bitsOf(digits))}`;

  /** Убирает пробелы и подчёркивания, приводит типографский минус к обычному. */
  function normalize(raw) {
    return raw.replace(/[\s_]/g, "").replace(/[\u2212\u2013\u2014]/g, "-");
  }

  const digitsOf = (norm) => norm.replace(/^[+-]/, "").length;

  function formatTime(ms) {
    if (ms < 1) return { value: sig3.format(ms * 1000), unit: "мкс" };
    if (ms < 1000) return { value: sig3.format(ms), unit: "мс" };
    return { value: sig3.format(ms / 1000), unit: "с" };
  }

  const formatBig = (text) => nf.format(BigInt(text));

  function showGlobalError(message) {
    el.globalError.textContent = message;
    el.globalError.hidden = !message;
  }

  function announce(message) {
    el.status.textContent = message;
  }

  /* ---------- поля ввода ---------- */

  function fieldParts(which) {
    return which === "a"
      ? { input: el.a, count: el.aCount, error: el.aError, label: "Первое число" }
      : { input: el.b, count: el.bCount, error: el.bError, label: "Второе число" };
  }

  function check(norm, label) {
    if (!norm) return `${label}: введите число.`;
    if (!NUMBER_RE.test(norm)) return `${label}: допустимы только цифры и знак + или −.`;
    const digits = digitsOf(norm);
    if (state.maxDigits && digits > state.maxDigits) {
      return `${label}: ${nf.format(digits)} ${digitsWord(digits)}, а предел — ${nf.format(state.maxDigits)}.`;
    }
    return "";
  }

  function setFieldError(which, message) {
    const { input, error } = fieldParts(which);
    error.textContent = message;
    input.setAttribute("aria-invalid", message ? "true" : "false");
  }

  function updateCount(which) {
    const { input, count } = fieldParts(which);
    const digits = digitsOf(normalize(input.value));
    count.textContent = digits
      ? `${nf.format(digits)} ${digitsWord(digits)} ≈ ${nf.format(bitsOf(digits))} ${bitsWord(bitsOf(digits))}`
      : `0 знаков`;
    updateSizeNote();
  }

  function updateSizeNote() {
    const longest = Math.max(digitsOf(normalize(el.a.value)), digitsOf(normalize(el.b.value)));
    const slow = longest > SLOW_SCHOOL_DIGITS;
    el.sizeNote.hidden = !slow;
    if (slow) {
      el.sizeNote.textContent = "На числах такой длины школьный метод может считаться минуты, а страница будет ждать ответа. "
        + "Это относится и к кнопке «Сравнить все методы».";
    }
  }

  function validateField(which, { allowEmpty = false } = {}) {
    const { input, label } = fieldParts(which);
    const norm = normalize(input.value);
    const message = allowEmpty && !norm ? "" : check(norm, label);
    setFieldError(which, message);
    return message ? null : norm;
  }

  function bindField(which) {
    const { input } = fieldParts(which);
    input.addEventListener("input", () => {
      updateCount(which);
      if (input.getAttribute("aria-invalid") === "true") validateField(which);
    });
    input.addEventListener("blur", () => validateField(which, { allowEmpty: true }));
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        el.form.requestSubmit();
      }
    });
  }

  /* ---------- случайные числа ---------- */

  function randomNumber(length) {
    const digits = new Array(length);
    const chunk = new Uint8Array(Math.min(length, RANDOM_CHUNK));
    for (let filled = 0; filled < length; filled += chunk.length) {
      crypto.getRandomValues(chunk);
      const take = Math.min(chunk.length, length - filled);
      for (let i = 0; i < take; i++) digits[filled + i] = chunk[i] % 10;
    }
    if (digits[0] === 0) digits[0] = 1 + Math.floor(Math.random() * 9);   // без ведущего нуля
    return digits.join("");
  }

  function fillRandom() {
    let length = parseInt(el.randomDigits.value, 10);
    if (!Number.isFinite(length) || length < 1) length = 1;
    if (state.maxDigits) length = Math.min(length, state.maxDigits);
    el.randomDigits.value = String(length);
    el.a.value = randomNumber(length);
    el.b.value = randomNumber(length);
    for (const which of ["a", "b"]) {
      updateCount(which);
      setFieldError(which, "");
    }
  }

  /* ---------- методы ---------- */

  function selectedMethod() {
    const checked = el.form.querySelector('input[name="method"]:checked');
    return checked ? checked.value : null;
  }

  function renderMethods() {
    const preferred = state.methods.some((m) => m.id === "karatsuba") ? "karatsuba" : state.methods[0]?.id;
    const items = state.methods.map((method) => {
      const label = document.createElement("label");
      label.className = "method";

      const input = document.createElement("input");
      input.type = "radio";
      input.name = "method";
      input.value = method.id;
      input.checked = method.id === preferred;

      const body = document.createElement("span");
      body.className = "method-body";
      const name = document.createElement("span");
      name.className = "method-name";
      name.textContent = method.label;
      const complexity = document.createElement("span");
      complexity.className = "method-cx";
      complexity.textContent = method.complexity;
      body.append(name, complexity);

      label.append(input, body);
      return label;
    });
    el.methodList.replaceChildren(...items);
  }

  /* ---------- API ---------- */

  async function multiply(a, b, method) {
    let response;
    try {
      response = await fetch("/api/multiply", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ a, b, method }),
      });
    } catch {
      throw new Error("Не удалось связаться с сервером. Проверьте, что он запущен.");
    }
    let data = null;
    try {
      data = await response.json();
    } catch { /* тело не JSON — сообщим общим текстом */ }
    if (!response.ok) {
      throw new Error((data && data.error) || `Сервер ответил с ошибкой ${response.status}.`);
    }
    return data;
  }

  /* ---------- лента ---------- */

  function groupDigits(digits) {
    const first = digits.length % 3 || 3;
    const groups = [digits.slice(0, first)];
    for (let i = first; i < digits.length; i += 3) groups.push(digits.slice(i, i + 3));
    return groups;
  }

  /** Строки ленты: группы по 3 цифры, выровнено по правому краю, как на чековой ленте. */
  function tapeRows(result, perRow) {
    const negative = result.startsWith("-");
    const groups = groupDigits(negative ? result.slice(1) : result);
    const width = perRow * 4 - 1;
    const head = groups.length % perRow || perRow;
    const slices = [groups.slice(0, head)];
    for (let i = head; i < groups.length; i += perRow) slices.push(groups.slice(i, i + perRow));
    return { negative, lines: slices.map((slice) => slice.join(" ").padStart(width, " ")) };
  }

  function renderTape(result, { replay = false } = {}) {
    const { negative, lines } = tapeRows(result, state.perRow);
    const sign = document.createElement("span");
    sign.className = "tape-sign";
    sign.textContent = negative ? "\u2212" : " ";

    el.tapeText.replaceChildren(sign, ` ${lines[0]}`);
    if (lines.length > 1) {
      el.tapeText.append(`\n${lines.slice(1).map((line) => `  ${line}`).join("\n")}`);
    }
    el.tape.classList.remove("is-empty");
    el.tapeScroll.setAttribute("aria-label", `Произведение, ${nf.format(result.replace("-", "").length)} ${digitsWord(result.replace("-", "").length)}`);

    if (replay) {
      el.tape.classList.remove("is-printing");
      void el.tape.offsetWidth;            // перезапуск анимации «печати»
      el.tape.classList.add("is-printing");
    }
  }

  /** Сколько групп помещается в строку ленты при текущей ширине. */
  function measurePerRow() {
    const probe = document.createElement("span");
    probe.textContent = "0000000000";
    probe.style.cssText = "position:absolute;visibility:hidden;white-space:pre";
    el.tapeScroll.append(probe);
    const charWidth = probe.getBoundingClientRect().width / 10;
    probe.remove();
    if (!charWidth) return state.perRow;
    const capacity = Math.floor(el.tapeScroll.clientWidth / charWidth);
    const fits = Math.floor((capacity - 1) / 4);       // 2 знака слева, затем группы по 4 символа
    return Math.max(MIN_TAPE_GROUPS, Math.min(MAX_TAPE_GROUPS, fits));
  }

  function refreshTapeWidth() {
    const perRow = measurePerRow();
    if (perRow !== state.perRow) {
      state.perRow = perRow;
      if (state.last) renderTape(state.last.result);
    }
  }

  /* ---------- показания ---------- */

  function appendRow(list, term, value, className) {
    const dt = document.createElement("dt");
    dt.textContent = term;
    const dd = document.createElement("dd");
    dd.textContent = value;
    if (className) dd.className = className;
    list.append(dt, dd);
  }

  function detailRows(data) {
    const d = data.details;
    switch (data.method) {
      case "school":
        return [
          ["Разрядов в первом числе (по 9 цифр)", nf.format(d.limbs_a)],
          ["Разрядов во втором числе", nf.format(d.limbs_b)],
          ["Умножений разрядов", nf.format(d.limb_products)],
        ];
      case "karatsuba":
      case "toom":
        return [
          ["Глубина рекурсии", d.recursion_depth === null ? "рекурсия не понадобилась" : nf.format(d.recursion_depth)],
          ["Рекурсивных вызовов", nf.format(d.recursive_calls)],
          ["Ниже этого размера — школьный метод", `${nf.format(d.base_case_limbs)} разрядов`],
        ];
      default:
        if (d.plan === null) {
          return [["Преобразование", "не понадобилось: один из множителей равен нулю"]];
        }
        return [
          ["Длина преобразования N", nf.format(d.n)],
          ["Простое p", formatBig(d.p)],
          ["Корень ω порядка N", formatBig(d.omega)],
          ["Обратный к ω", formatBig(d.omega_inv)],
          ["Обратный к N", formatBig(d.n_inv)],
          ["Оценка коэффициентов", formatBig(d.bound)],
          ["Ширина разряда", `${d.limb_width} ${plural(d.limb_width, ["цифра", "цифры", "цифр"])}`],
        ];
    }
  }

  function renderReadout(data, sizes) {
    const time = formatTime(data.time_ms);
    el.timeValue.textContent = time.value;
    el.timeUnit.textContent = time.unit;
    el.timeNote.textContent = data.runs > 1
      ? `${data.label}, ${data.complexity}. Лучшее из ${data.runs} запусков.`
      : `${data.label}, ${data.complexity}. Один запуск.`;

    el.facts.replaceChildren();
    appendRow(el.facts, "Размер множителей", `${nf.format(sizes[0])} и ${nf.format(sizes[1])} ${digitsWord(sizes[1])}`);
    appendRow(el.facts, "Размер в битах", `${bitsText(sizes[0])} и ${bitsText(sizes[1])} ${bitsWord(bitsOf(sizes[1]))}`);
    appendRow(el.facts, "Знаков в произведении", `${nf.format(data.digits)} (${bitsText(data.digits)} ${bitsWord(bitsOf(data.digits))})`);
    appendRow(el.facts, "Проверка по int Python",
      data.matches_int ? "✓ совпадает" : "✕ не совпадает",
      data.matches_int ? "is-ok" : "is-bad");

    el.details.replaceChildren();
    for (const [term, value] of detailRows(data)) appendRow(el.details, term, value);

    el.readoutEmpty.hidden = true;
    el.readoutBody.hidden = false;
  }

  /* ---------- сценарии ---------- */

  function readInputs() {
    const a = validateField("a");
    const b = validateField("b");
    if (a === null || b === null) {
      (a === null ? el.a : el.b).focus();
      return null;
    }
    return { a, b, sizes: [digitsOf(a), digitsOf(b)] };
  }

  function setBusy(busy, label) {
    state.busy = busy;
    el.run.disabled = busy;
    el.compareBtn.disabled = busy;
    el.result.setAttribute("aria-busy", String(busy));
    el.run.textContent = busy && label === "run" ? "Считаю…" : "Умножить";
    if (!busy) el.compareBtn.textContent = "Сравнить все методы";
  }

  async function runSingle(event) {
    event.preventDefault();
    if (state.busy) return;
    showGlobalError("");
    const inputs = readInputs();
    if (!inputs) return;

    setBusy(true, "run");
    try {
      const data = await multiply(inputs.a, inputs.b, selectedMethod());
      state.last = data;
      renderTape(data.result, { replay: true });
      renderReadout(data, inputs.sizes);
      const time = formatTime(data.time_ms);
      announce(`Готово: ${nf.format(data.digits)} ${digitsWord(data.digits)}, ${time.value} ${time.unit}.`);
    } catch (error) {
      showGlobalError(error.message);
    } finally {
      setBusy(false);
    }
  }

  async function runCompare() {
    if (state.busy) return;
    showGlobalError("");
    const inputs = readInputs();
    if (!inputs) return;

    setBusy(true, "compare");
    try {
      const results = [];
      for (const method of state.methods) {
        el.compareBtn.textContent = `Считаю: ${method.label}…`;
        results.push(await multiply(inputs.a, inputs.b, method.id));
      }
      renderCompare(results, inputs.sizes);
    } catch (error) {
      showGlobalError(error.message);
    } finally {
      setBusy(false);
    }
  }

  function renderCompare(results, sizes) {
    const times = results.map((r) => r.time_ms);
    const fastest = Math.min(...times);
    const sorted = [...times].sort((x, y) => x - y);
    const clearWinner = sorted.length < 2 || sorted[1] > sorted[0] * 1.05;   // ничью не награждаем
    const slowest = Math.max(...times);
    const logSpan = Math.log(slowest) - Math.log(fastest);

    const allSame = results.every((r) => r.result === results[0].result && r.matches_int);
    const sizeText = `${nf.format(sizes[0])} и ${nf.format(sizes[1])} ${digitsWord(sizes[1])} `
      + `(${bitsText(sizes[0])} и ${bitsText(sizes[1])} ${bitsWord(bitsOf(sizes[1]))})`;
    el.compareNote.textContent = allSame
      ? `Множители: ${sizeText}. Все методы дали одно и то же произведение, оно совпало с int Python.`
      : "Методы дали разные результаты или результат не совпал с int Python. Это ошибка реализации.";

    const rows = results.map((r) => {
      const item = document.createElement("li");
      const wins = clearWinner && r.time_ms === fastest;
      item.className = "bar-row" + (wins ? " is-fastest" : "");

      const name = document.createElement("span");
      name.className = "bar-name";
      name.textContent = r.label;
      if (wins) {
        const badge = document.createElement("small");
        badge.textContent = "быстрее всех";
        name.append(badge);
      }

      const track = document.createElement("span");
      track.className = "bar-track";
      const fill = document.createElement("span");
      fill.className = "bar-fill";
      fill.dataset.width = String(logSpan > 0
        ? 8 + 92 * (Math.log(r.time_ms) - Math.log(fastest)) / logSpan
        : 50);
      track.append(fill);

      const time = formatTime(r.time_ms);
      const value = document.createElement("span");
      value.className = "bar-time";
      value.textContent = `${time.value} ${time.unit}`;

      item.append(name, track, value);
      return item;
    });

    el.bars.replaceChildren(...rows);
    el.compare.hidden = false;
    requestAnimationFrame(() => requestAnimationFrame(() => {
      for (const fill of el.bars.querySelectorAll(".bar-fill")) fill.style.width = `${fill.dataset.width}%`;
    }));

    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    el.compare.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "nearest" });
    announce(allSame ? "Сравнение готово." : "Сравнение готово, но результаты методов расходятся.");
  }

  async function copyResult() {
    if (!state.last) return;
    const text = state.last.result;
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const area = document.createElement("textarea");   // запасной путь для http без localhost
      area.value = text;
      area.style.cssText = "position:fixed;opacity:0";
      document.body.append(area);
      area.select();
      document.execCommand("copy");
      area.remove();
    }
    el.copy.textContent = "Скопировано";
    setTimeout(() => { el.copy.textContent = "Копировать результат"; }, 1500);
  }

  /* ---------- запуск ---------- */

  async function init() {
    for (const which of ["a", "b"]) {
      bindField(which);
      updateCount(which);
    }
    el.form.addEventListener("submit", runSingle);
    el.compareBtn.addEventListener("click", runCompare);
    el.randomBtn.addEventListener("click", fillRandom);
    el.copy.addEventListener("click", copyResult);

    if ("ResizeObserver" in window) new ResizeObserver(refreshTapeWidth).observe(el.tapeScroll);
    else window.addEventListener("resize", refreshTapeWidth);
    refreshTapeWidth();

    try {
      const response = await fetch("/api/methods");
      if (!response.ok) throw new Error();
      const info = await response.json();
      state.methods = info.methods;
      state.maxDigits = info.max_digits;
      renderMethods();
      if (state.maxDigits) {
        el.hint.textContent = `Пробелы и подчёркивания внутри числа игнорируются. До ${nf.format(state.maxDigits)} знаков в каждом числе.`;
        el.randomDigits.max = String(state.maxDigits);
      }
    } catch {
      showGlobalError("Не удалось загрузить список методов. Проверьте, что сервер запущен, и обновите страницу.");
      el.run.disabled = true;
      el.compareBtn.disabled = true;
    }
  }

  init();
})();
