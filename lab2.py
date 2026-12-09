import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def make_counter(f):
    """Кэширует вычисленные значения функции и считает уникальные вычисления."""
    cache = {}
    def evaluate(x):
        x = float(x)
        if x not in cache:
            cache[x] = float(f(x))
        return cache[x]

    return evaluate, lambda: len(cache)


def make_result(a, b, evaluate, count, iterations, history, stop_reason):
    """Формирует общий формат результата для всех методов."""
    x_hat = (a + b) / 2
    return {
        "x_hat": x_hat,
        "f_x_hat": evaluate(x_hat),
        "interval": (a, b),
        "length": b - a,
        "iterations": iterations,
        "Nf": count(),
        "stop_reason": stop_reason,
        "history": history,
    }


def validate_interval(a, b):
    if a >= b:
        raise ValueError("Некорректный интервал: требуется a < b")


def validate_accuracy(eps_x):
    if eps_x <= 0:
        raise ValueError("Точность должна быть положительной")


def make_history_step(a, b, c, d, fc, fd, new_a, new_b, **extra):
    """Записывает одну итерацию в едином формате."""
    step = {
        "a_before": a,
        "b_before": b,
        "c": c,
        "d": d,
        "fc": fc,
        "fd": fd,
        "a_after": new_a,
        "b_after": new_b,
    }
    step.update(extra)
    return step


def grid_search(f, a, b, eps_x=None, max_evals=None):
    validate_interval(a, b)
    if (eps_x is None) == (max_evals is None):
        raise ValueError("Укажите eps_x или max_evals")
    evaluate, count = make_counter(f)
    evaluate(a)
    evaluate(b)
    if eps_x is not None:
        validate_accuracy(eps_x)
        n = int(np.ceil((b - a) / eps_x))
        stop_reason = "достигнута точность"
    else:
        if max_evals < 4:
            raise ValueError("Бюджет слишком мал")
        n = max_evals - 2
        stop_reason = "достигнут бюджет вычислений"
    points = np.linspace(a, b, n + 1)
    values = np.array([evaluate(x) for x in points])
    i_min = int(np.argmin(values))
    left = max(i_min - 1, 0)
    right = min(i_min + 1, n)
    new_a = float(points[left])
    new_b = float(points[right])
    history = [{
        "a_before": a,
        "b_before": b,
        "grid_points": points.copy(),
        "grid_values": values.copy(),
        "best_grid_point": float(points[i_min]),
        "a_after": new_a,
        "b_after": new_b,
    }]
    return make_result(new_a, new_b, evaluate, count, n, history, stop_reason)


def dichotomy(f, a, b, eps_x=None, delta=None, max_evals=None):
    validate_interval(a, b)
    if (eps_x is None) == (max_evals is None):
        raise ValueError("Укажите eps_x или max_evals")
    if eps_x is not None:
        validate_accuracy(eps_x)
        if delta is None:
            delta = eps_x / 2
        if delta <= 0 or delta >= eps_x:
            raise ValueError("Параметр delta должен быть между 0 и eps_x")
        stop_reason = "достигнута точность"
    else:
        if max_evals < 5:
            raise ValueError("Бюджет слишком мал")
        if delta is None:
            delta = 1e-12
        if delta <= 0 or 2 * delta >= b - a:
            raise ValueError("Некорректное значение delta")
        stop_reason = "достигнут бюджет вычислений"
    evaluate, count = make_counter(f)
    evaluate(a)
    evaluate(b)
    history = []
    iterations = 0
    while True:
        if eps_x is not None:
            if b - a <= 2 * eps_x:
                break
        elif count() + 2 > max_evals - 1 or b - a <= 2 * delta:
            break
        a_before, b_before = a, b
        midpoint = (a + b) / 2
        c = midpoint - delta
        d = midpoint + delta
        fc = evaluate(c)
        fd = evaluate(d)
        if fc <= fd:
            b = d
        else:
            a = c
        history.append(make_history_step(
            a_before, b_before, c, d, fc, fd, a, b
        ))
        iterations += 1
    return make_result(a, b, evaluate, count, iterations, history, stop_reason)


def golden_section(f, a, b, eps_x=None, max_evals=None):
    validate_interval(a, b)
    if (eps_x is None) == (max_evals is None):
        raise ValueError("Укажите eps_x или max_evals")
    if eps_x is not None:
        validate_accuracy(eps_x)
        stop_reason = "достигнута точность"
        if b - a <= 2 * eps_x:
            evaluate, count = make_counter(f)
            evaluate(a)
            evaluate(b)
            return make_result(a, b, evaluate, count, 0, [], stop_reason)
    else:
        if max_evals < 6:
            raise ValueError("Бюджет слишком мал")
        stop_reason = "достигнут бюджет вычислений"
    evaluate, count = make_counter(f)
    evaluate(a)
    evaluate(b)
    tau = (np.sqrt(5) - 1) / 2
    c = a + (1 - tau) * (b - a)
    d = a + tau * (b - a)
    fc = evaluate(c)
    fd = evaluate(d)
    history = []
    iterations = 0
    while True:
        if eps_x is not None and b - a <= 2 * eps_x:
            break
        a_before, b_before = a, b
        c_test, d_test, fc_test, fd_test = c, d, fc, fd
        keep_left = fc <= fd
        if keep_left:
            b = d
            d, fd = c, fc
        else:
            a = c
            c, fc = d, fd
        history.append(make_history_step(
            a_before, b_before, c_test, d_test,
            fc_test, fd_test, a, b
        ))
        iterations += 1
        if eps_x is not None:
            if b - a > 2 * eps_x:
                if keep_left:
                    c = a + (1 - tau) * (b - a)
                    fc = evaluate(c)
                else:
                    d = a + tau * (b - a)
                    fd = evaluate(d)
            continue
        if count() + 1 > max_evals - 1:
            break
        if keep_left:
            c = a + (1 - tau) * (b - a)
            fc = evaluate(c)
        else:
            d = a + tau * (b - a)
            fd = evaluate(d)
    return make_result(a, b, evaluate, count, iterations, history, stop_reason)


def fibonacci_search(f, a, b, eps_x=None, max_evals=None):
    validate_interval(a, b)
    if (eps_x is None) == (max_evals is None):
        raise ValueError("Укажите eps_x или max_evals")
    if eps_x is not None:
        validate_accuracy(eps_x)
        target = (b - a) / eps_x
        stop_reason = "достигнута точность"
        if b - a <= 2 * eps_x:
            evaluate, count = make_counter(f)
            evaluate(a)
            evaluate(b)
            return make_result(a, b, evaluate, count, 0, [], stop_reason)
    else:
        if max_evals < 6:
            raise ValueError("Бюджет слишком мал")
        target = None
        stop_reason = "достигнут бюджет вычислений"
    evaluate, count = make_counter(f)
    evaluate(a)
    evaluate(b)
    fib = [0, 1]
    if max_evals is None:
        while fib[-1] < target:
            fib.append(fib[-1] + fib[-2])
        m = len(fib) - 1
    else:
        m = max_evals - 1
        while len(fib) <= m:
            fib.append(fib[-1] + fib[-2])
    c = a + fib[m - 2] / fib[m] * (b - a)
    d = a + fib[m - 1] / fib[m] * (b - a)
    fc = evaluate(c)
    fd = evaluate(d)
    history = []
    iterations = 0
    while m > 3:
        a_before, b_before, m_before = a, b, m
        c_test, d_test, fc_test, fd_test = c, d, fc, fd
        if fc <= fd:
            b = d
            d, fd = c, fc
            m -= 1
            if m > 3:
                c = a + fib[m - 2] / fib[m] * (b - a)
                fc = evaluate(c)
        else:
            a = c
            c, fc = d, fd
            m -= 1
            if m > 3:
                d = a + fib[m - 1] / fib[m] * (b - a)
                fd = evaluate(d)
        history.append(make_history_step(
            a_before, b_before, c_test, d_test,
            fc_test, fd_test, a, b,
            m_before=m_before, m_after=m
        ))
        iterations += 1
    return make_result(a, b, evaluate, count, iterations, history, stop_reason)


METHODS = [
    ("Сеточный поиск", grid_search),
    ("Дихотомия", dichotomy),
    ("Золотое сечение", golden_section),
    ("Фибоначчи", fibonacci_search),
]


def run_with_accuracy(method, f, a, b, eps_x, delta=None):
    """Запускает метод по точности; delta используется только дихотомией."""
    if method is dichotomy:
        return method(f, a, b, eps_x=eps_x, delta=delta)
    return method(f, a, b, eps_x=eps_x)


def test_function(x):
    return (x - 0.37) ** 2


def analyze_intervals(result):
    history = result["history"]
    lengths = [history[0]["b_before"] - history[0]["a_before"]]
    lengths.extend(step["b_after"] - step["a_after"] for step in history)
    lengths = np.asarray(lengths, dtype=float)
    ratios = lengths[1:] / lengths[:-1]
    return lengths, ratios


a, b = -2, 2
eps_x = 1e-6
delta = eps_x / 2

shrinkage_methods = [
    ("Дихотомия", dichotomy(test_function, a, b, eps_x, delta)),
    ("Золотое сечение", golden_section(test_function, a, b, eps_x)),
    ("Фибоначчи", fibonacci_search(test_function, a, b, eps_x)),
]

shrinkage_data = []
for method_name, result in shrinkage_methods:
    lengths, ratios = analyze_intervals(result)
    shrinkage_data.append((method_name, lengths, ratios))
    print(method_name)
    print("Итераций:", result["iterations"])
    print("Вычислений:", result["Nf"])
    print("Длина последнего интервала:", result["length"])
    print()


plt.figure(figsize=(9, 5))
for method_name, lengths, ratios in shrinkage_data:
    plt.plot(np.arange(len(lengths)), lengths, marker="o", label=method_name)
plt.yscale("log")
plt.xlabel("Номер итерации k")
plt.ylabel("Длина интервала Lk")
plt.title("Изменение длины интервала неопределенности")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


plt.figure(figsize=(9, 5))
for method_name, lengths, ratios in shrinkage_data:
    plt.plot(np.arange(len(ratios)), ratios, marker="o", label=method_name)
plt.xlabel("Номер итерации k")
plt.ylabel("Коэффициент сокращения rk")
plt.title("Изменение коэффициента сокращения интервала")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


CENTER = 0.37
RADIUS = 0.4


def f0(x):
    return 1.0


def f1(x):
    return x


def f2(x):
    return -x


def f3(x):
    return (x - CENTER) ** 2


def f4(x):
    return abs(x - CENTER)


def f5(x):
    return (x - CENTER) ** 4


def f6(x):
    return max(abs(x - CENTER) - RADIUS, 0) ** 2


def f7(x):
    return (x - 2) ** 2


functions = {
    "f0": f0,
    "f1": f1,
    "f2": f2,
    "f3": f3,
    "f4": f4,
    "f5": f5,
    "f6": f6,
    "f7": f7,
}


reference = {
    "f0": (1.0, (-2.0, 2.0)),
    "f1": (-2.0, (-2.0, -2.0)),
    "f2": (-2.0, (2.0, 2.0)),
    "f3": (0.0, (CENTER, CENTER)),
    "f4": (0.0, (CENTER, CENTER)),
    "f5": (0.0, (CENTER, CENTER)),
    "f6": (0.0, (CENTER - RADIUS, CENTER + RADIUS)),
    "f7": (0.0, (2.0, 2.0)),
}


def calculate_errors(result, function_name):
    f_star, (x_left, x_right) = reference[function_name]
    x_hat = result["x_hat"]
    if x_hat < x_left:
        e_x = x_left - x_hat
    elif x_hat > x_right:
        e_x = x_hat - x_right
    else:
        e_x = 0.0
    return e_x, result["f_x_hat"] - f_star


def make_result_record(function_name, method_name, parameter_name, parameter_value, result):
    e_x, e_f = calculate_errors(result, function_name)
    return {
        "Функция": function_name,
        "Метод": method_name,
        parameter_name: parameter_value,
        "Nf": result["Nf"],
        "Длина интервала": result["length"],
        "x_hat": result["x_hat"],
        "E_x": e_x,
        "E_f": e_f,
        "Причина остановки": result["stop_reason"],
    }


a, b = -2, 2
eps_values = [1e-2, 1e-4, 1e-6]
budget = 100_000
accuracy_records = []

for function_name in ("f1", "f2", "f3", "f4", "f5", "f6"):
    func = functions[function_name]
    for eps_x in eps_values:
        for method_name, method in METHODS:
            if method is grid_search:
                required_nodes = int(np.ceil((b - a) / eps_x)) + 1
                if required_nodes + 1 > budget:
                    accuracy_records.append({
                        "Функция": function_name,
                        "Метод": method_name,
                        "Точность": eps_x,
                        "Nf": required_nodes,
                        "Длина интервала": np.nan,
                        "x_hat": np.nan,
                        "E_x": np.nan,
                        "E_f": np.nan,
                        "Причина остановки": "Превышен бюджет",
                    })
                    continue
            result = run_with_accuracy(
                method, func, a, b, eps_x,
                delta=eps_x / 2 if method is dichotomy else None,
            )
            accuracy_records.append(make_result_record(
                function_name, method_name, "Точность", eps_x, result
            ))


df_results = pd.DataFrame(accuracy_records)
print("\nСравнение методов по требуемой точности:")
print(df_results.to_string(index=False))


special_records = []
for function_name in ("f0", "f7"):
    func = functions[function_name]
    for method_name, method in METHODS:
        result = run_with_accuracy(
            method, func, a, b, 1e-4, delta=5e-5 if method is dichotomy else None,
        )
        special_records.append(make_result_record(
            function_name, method_name, "Точность", 1e-4, result
        ))

df_special = pd.DataFrame(special_records)
print("\nПроверка постоянной функции и минимума на границе:")
print(df_special.to_string(index=False))


budget_values = [10, 20, 40]
budget_records = []
for function_name in ("f3", "f6"):
    func = functions[function_name]
    for max_evals in budget_values:
        for method_name, method in METHODS:
            result = method(func, a, b, max_evals=max_evals)
            budget_records.append(make_result_record(
                function_name, method_name, "Бюджет", max_evals, result
            ))

df_budget = pd.DataFrame(budget_records).sort_values(["Функция", "Бюджет", "Метод"])
print("\nСравнение методов при ограниченном бюджете:")
print(df_budget.to_string(index=False))



plot_styles = ["o-", "s--", "^:", "x-."]

completed = df_results.dropna(subset=["Длина интервала"])

fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True)

for ax, function_name in zip(axes.flat, ("f1", "f2", "f3", "f4", "f5", "f6")):
    function_rows = completed[completed["Функция"] == function_name]

    for (method_name, _), style in zip(METHODS, plot_styles):
        rows = function_rows[function_rows["Метод"] == method_name]
        rows = rows.sort_values("Точность")
        ax.plot(rows["Точность"], rows["Nf"], style, label=method_name)

    ax.set_title(function_name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1e-6, 1e-4, 1e-2])
    ax.grid(alpha=0.3)

fig.supxlabel(r"Заданная точность $\varepsilon_x$")
fig.supylabel(r"Число вычислений $N_f$")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4)
fig.tight_layout(rect=(0.03, 0.03, 1, 0.91))
fig.savefig("graph3.png", dpi=240)
plt.show()


budget_plots = [
    ("graph4.png", [("Длина интервала", r"Итоговая длина $L$", None)]),
    ("graph5.png", [
        ("E_x", r"Ошибка по аргументу $E_x$", 1e-6),
        ("E_f", r"Ошибка по значению функции $E_f$", 1e-10),
    ]),
]

for filename, metrics in budget_plots:
    fig, axes = plt.subplots(
        len(metrics), 2, figsize=(10, 4 * len(metrics)), squeeze=False
    )
    for row_index, (column, ylabel, linear_threshold) in enumerate(metrics):
        for ax, function_name in zip(axes[row_index], ("f3", "f6")):
            function_rows = df_budget[df_budget["Функция"] == function_name]
            for (method_name, _), style in zip(METHODS, plot_styles):
                rows = function_rows[function_rows["Метод"] == method_name]
                rows = rows.sort_values("Nf")
                ax.plot(rows["Nf"], rows[column], style, label=method_name)
            ax.set(
                title=function_name,
                xlabel=r"Фактическое число вычислений $N_f$",
                ylabel=ylabel,
            )
            if linear_threshold is None:
                ax.set_yscale("log")
            else:
                ax.set_yscale("symlog", linthresh=linear_threshold)
            ax.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.90 if len(metrics) == 1 else 0.95))
    fig.savefig(filename, dpi=240)
    plt.show()

def g(x):
    return np.minimum((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15)


x_full = np.linspace(-2, 2, 1000)
x_restricted = np.linspace(0.5, 2, 1000)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(x_full, g(x_full))
axes[0].axvline(-0.8, linestyle="--", label="Локальный минимум")
axes[0].axvline(0.1625, linestyle=":", label="Точка пересечения")
axes[0].axvline(1.2, linestyle="--", label="Глобальный минимум")
axes[0].set(title="Интервал [-2, 2]", xlabel="x", ylabel="g(x)")
axes[0].grid()
axes[0].legend()

axes[1].plot(x_restricted, g(x_restricted))
axes[1].axvline(1.2, linestyle="--", label="Глобальный минимум")
axes[1].set(title="Интервал [0.5, 2]", xlabel="x", ylabel="g(x)")
axes[1].grid()
axes[1].legend()

plt.tight_layout()
plt.show()


EPS_G = 1e-4
intervals_g = {"[-2, 2]": (-2.0, 2.0), "[0.5, 2]": (0.5, 2.0)}

g_results = []
g_records = []

for interval_name, (left, right) in intervals_g.items():
    for method_name, method in METHODS:
        result = run_with_accuracy(
            method, g, left, right, EPS_G,
            delta=EPS_G / 10 if method is dichotomy else None,
        )
        g_results.append((interval_name, method_name, result))
        g_records.append({
            "Интервал": interval_name,
            "Метод": method_name,
            "x_hat": result["x_hat"],
            "f(x_hat)": result["f_x_hat"],
            "Длина интервала": result["length"],
            "Nf": result["Nf"],
            "Итерации": result["iterations"],
            "Причина остановки": result["stop_reason"],
            "E_x": abs(result["x_hat"] - 1.2),
            "E_f": result["f_x_hat"],
        })

df_g = pd.DataFrame(g_records)
print("\nРезультаты поиска минимума функции g:")
print(df_g.to_string(index=False))


sequential_names = ("Дихотомия", "Золотое сечение", "Фибоначчи")
fig, axes = plt.subplots(1, 3, figsize=(16, 6))

for ax, method_name in zip(axes, sequential_names):
    result = next(
        result for interval_name, name, result in g_results
        if interval_name == "[-2, 2]" and name == method_name
    )
    history = result["history"]
    ax.hlines(0, -2, 2, linewidth=3, label="Начальный интервал")
    for iteration, step in enumerate(history, start=1):
        ax.hlines(iteration, step["a_after"], step["b_after"], linewidth=2)
    ax.axvline(-0.8, color="tab:orange", linestyle=":", label="Локальный минимум")
    ax.axvline(1.2, color="tab:green", linestyle="--", label="Глобальный минимум")
    ax.set_title(method_name)
    ax.set_xlabel("x")
    ax.set_ylabel("Номер итерации")
    ax.set_xlim(-2, 2)
    ax.set_yticks(range(len(history) + 1))
    ax.grid(True)
    ax.invert_yaxis()
    ax.legend()

plt.suptitle("Изменение интервалов при поиске минимума функции g(x)")
plt.tight_layout()
plt.show()


def first_different_step(history_ref, history_test):
    common_length = min(len(history_ref), len(history_test))
    for i in range(common_length):
        ref = history_ref[i]
        test = history_test[i]
        ref_bounds = (ref["a_after"], ref["b_after"])
        test_bounds = (test["a_after"], test["b_after"])
        if not np.allclose(ref_bounds, test_bounds, rtol=0, atol=1e-14):
            return i + 1
    if len(history_ref) != len(history_test):
        return common_length + 1
    return None


EPS_SCALE = 1e-6
SCALE_INTERVAL = (-2.0, 2.0)
SCALE_PARAMETERS = (
    (1e-12, 0.0),
    (1.0, 0.0),
    (1e12, 0.0),
    (1e-12, 1e16),
    (1.0, 1e16),
    (1e12, 1e16),
)

scale_records = []

for function_name in ("f3", "f5"):
    func = functions[function_name]
    baseline = golden_section(func, *SCALE_INTERVAL, eps_x=EPS_SCALE)
    for scale, shift in SCALE_PARAMETERS:
        transformed_func = (
            lambda x, original=func, factor=scale, offset=shift:
            factor * original(x) + offset
        )
        result = golden_section(transformed_func, *SCALE_INTERVAL, eps_x=EPS_SCALE)
        difference_step = first_different_step(baseline["history"], result["history"])
        scale_records.append({
            "Функция": function_name,
            "A": scale,
            "B": shift,
            "x_hat": result["x_hat"],
            "Длина интервала": result["length"],
            "Nf": result["Nf"],
            "Итерации": result["iterations"],
            "E_x": abs(result["x_hat"] - CENTER),
            "f(x_hat) исходной": func(result["x_hat"]),
            "Отклонение x_hat": abs(result["x_hat"] - baseline["x_hat"]),
            "Первое отличие": difference_step,
        })
        if shift == 0 or difference_step is None:
            continue
        step = result["history"][difference_step - 1]
        reference_step = baseline["history"][difference_step - 1]
        x_c, x_d = step["c"], step["d"]
        original_fc, original_fd = func(x_c), func(x_d)
        transformed_fc = scale * original_fc + shift
        transformed_fd = scale * original_fd + shift
        original_choice = (
            "левая часть" if reference_step["fc"] <= reference_step["fd"]
            else "правая часть"
        )
        transformed_choice = (
            "левая часть" if step["fc"] <= step["fd"]
            else "правая часть"
        )
        print(f"\nФункция {function_name}: A={scale:.0e}, B={shift:.0e}")
        print("Первая отличающаяся итерация:", difference_step)
        print(f"c = {x_c:.17g}; d = {x_d:.17g}")
        print(f"f(c) = {original_fc:.17g}")
        print(f"f(d) = {original_fd:.17g}")
        print(f"f_tilde(c) = {transformed_fc:.17g}")
        print(f"f_tilde(d) = {transformed_fd:.17g}")
        print("Разность =", transformed_fc - transformed_fd)
        print("Решение исходного алгоритма:", original_choice)
        print("Решение преобразованного алгоритма:", transformed_choice)
        print("Шаг между представимыми числами около B:", np.spacing(float(shift)))


df_scale = pd.DataFrame(scale_records)
print("\nРезультаты исследования масштабирования:")
print(df_scale.to_string(index=False))


def quadratic_interpolation_vertex(x1, f1, x2, f2, x3, f3_value):
    points = sorted(((float(x1), float(f1)),(float(x2), float(f2)),(float(x3), float(f3_value))))
    (x1, f1), (x2, f2), (x3, f3_value) = points
    min_separation = 10 * np.finfo(float).eps * max(1.0, abs(x1), abs(x2), abs(x3))
    if x2 - x1 <= min_separation or x3 - x2 <= min_separation:
        return None
    slope_12 = (f2 - f1) / (x2 - x1)
    slope_23 = (f3_value - f2) / (x3 - x2)
    qa = (slope_23 - slope_12) / (x3 - x1)
    if not np.isfinite(qa) or qa <= 0:
        return None
    qb = slope_12 - qa * (x1 + x2)
    vertex = -qb / (2 * qa)
    if not np.isfinite(vertex):
        return None
    return vertex, qa, qb


def make_result_at_point(a, b, x_hat, f_x_hat, count,
                         iterations, history, stop_reason):
    """Результат для метода, возвращающего лучшую уже вычисленную точку."""
    return {
        "x_hat": float(x_hat),
        "f_x_hat": float(f_x_hat),
        "interval": (a, b),
        "length": b - a,
        "iterations": iterations,
        "Nf": count(),
        "stop_reason": stop_reason,
        "history": history,
    }


def brent_method(f, a, b, eps_x, max_iterations=500):
    """Метод Брента с проверяемым параболическим шагом и золотым fallback."""
    validate_interval(a, b)
    validate_accuracy(eps_x)
    if max_iterations <= 0:
        raise ValueError("Максимальное число итераций должно быть положительным")
    evaluate, count = make_counter(f)
    evaluate(a)
    evaluate(b)
    golden_fraction = (3 - np.sqrt(5)) / 2
    x = a + golden_fraction * (b - a)
    fx = evaluate(x)
    w = v = x
    fw = fv = fx
    previous_step = 0.0
    history = []
    iterations = 0
    machine_epsilon = np.finfo(float).eps
    stop_reason = "достигнута заданная точность"
    while iterations < max_iterations:
        midpoint = (a + b) / 2
        tol1 = eps_x / 2 + 2 * machine_epsilon * abs(x)
        tol2 = 2 * tol1
        if abs(x - midpoint) <= tol2 - (b - a) / 2:
            break
        parabolic_candidate = None
        quadratic_a = None
        quadratic_b = None
        rejection_reason = "недостаточно различных точек"
        step_type = "золотое сечение"
        if abs(previous_step) > tol1:
            interpolation = quadratic_interpolation_vertex(x, fx, w, fw, v, fv)
            if interpolation is None:
                rejection_reason = "повторяющиеся точки или невыпуклая парабола"
            else:
                vertex, quadratic_a, quadratic_b = interpolation
                parabolic_candidate = vertex
                step = vertex - x
                inside_interval = a + tol1 < vertex < b - tol1
                large_enough = abs(step) >= tol1
                sufficient_contraction = abs(step) < 0.5 * abs(previous_step)
                if inside_interval and large_enough and sufficient_contraction:
                    trial_x = vertex
                    step_type = "параболическая интерполяция"
                    rejection_reason = "параболический шаг принят"
                elif not inside_interval:
                    rejection_reason = "вершина вне безопасной части интервала"
                elif not large_enough:
                    rejection_reason = "параболический шаг слишком мал"
                else:
                    rejection_reason = "недостаточное сокращение шага"
        if step_type == "золотое сечение":
            direction = b - x if x < midpoint else a - x
            golden_step = golden_fraction * direction
            if abs(golden_step) < tol1:
                golden_step = np.copysign(tol1, direction)
            trial_x = x + golden_step
        if trial_x <= a:
            trial_x = np.nextafter(a, b)
        elif trial_x >= b:
            trial_x = np.nextafter(b, a)
        if trial_x == x or not a < trial_x < b:
            stop_reason = "достигнута машинная точность"
            break
        trial_f = evaluate(trial_x)
        a_before, b_before = a, b
        x_before, fx_before = x, fx
        if trial_f <= fx:
            if trial_x < x:
                b = x
            else:
                a = x
            v, fv = w, fw
            w, fw = x, fx
            x, fx = trial_x, trial_f
        else:
            if trial_x < x:
                a = trial_x
            else:
                b = trial_x
            if trial_f <= fw or w == x:
                v, fv = w, fw
                w, fw = trial_x, trial_f
            elif trial_f <= fv or v == x or v == w:
                v, fv = trial_x, trial_f
        previous_step = trial_x - x_before
        history.append({
            "a_before": a_before,
            "b_before": b_before,
            "x_before": x_before,
            "f_before": fx_before,
            "trial_x": trial_x,
            "trial_f": trial_f,
            "a_after": a,
            "b_after": b,
            "x_after": x,
            "f_after": fx,
            "step_type": step_type,
            "parabolic_candidate": parabolic_candidate,
            "quadratic_a": quadratic_a,
            "quadratic_b": quadratic_b,
            "rejection_reason": rejection_reason,
        })
        iterations += 1
    else:
        stop_reason = "достигнут предел итераций"
    return make_result_at_point(a, b, x, fx, count, iterations, history, stop_reason)


brent_eps_values = (1e-4, 1e-6)
brent_functions = ("f3", "f4", "f5")
brent_records = []
brent_results = {}

for function_name in brent_functions:
    func = functions[function_name]
    for eps_x in brent_eps_values:
        for method_name, method in (
            ("Золотое сечение", golden_section),
            ("Метод Брента", brent_method),
        ):
            result = method(func, -2, 2, eps_x)
            brent_results[(function_name, eps_x, method_name)] = result
            record = make_result_record(function_name, method_name, "Точность", eps_x, result)
            record["Параболические шаги"] = sum(
                step.get("step_type") == "параболическая интерполяция"
                for step in result["history"]
            )
            record["Шаги золотого сечения"] = (result["iterations"] - record["Параболические шаги"])
            brent_records.append(record)


df_brent = pd.DataFrame(brent_records)
print("\nСравнение метода Брента с золотым сечением:")
print(df_brent.to_string(index=False))


print("\nИспользование параболических и золотых шагов:")
for function_name in brent_functions:
    for eps_x in brent_eps_values:
        result = brent_results[(function_name, eps_x, "Метод Брента")]
        parabolic_steps = sum(
            step["step_type"] == "параболическая интерполяция"
            for step in result["history"]
        )
        golden_steps = result["iterations"] - parabolic_steps
        print(
            f"{function_name}, eps={eps_x:g}: "
            f"параболических шагов = {parabolic_steps}, "
            f"золотых шагов = {golden_steps}, "
            f"остановка = {result['stop_reason']}"
        )