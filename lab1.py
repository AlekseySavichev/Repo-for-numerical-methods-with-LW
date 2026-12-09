import time
import matplotlib.pyplot as plt


def count_naive(a, b, c):
    count = 0
    for y in range(b):
        residue = 1
        for x in range(y):
            residue = (residue * a) % b
        if residue == c:
            count += 1
    return count


def count_fastpow(a, b, c):
    count = 0
    for y in range(b):
        residue = pow(a, y, b)
        if residue == c:
            count += 1
    return count


def count_iter(a, b, c):
    count = 0
    residue = 1
    for y in range(b):
        if residue == c:
            count += 1
        residue = (residue * a) % b
    return count


print("6.1. Проверочная таблица")
print("a\tb\tc\tN\tcount_naive\tcount_fastpow\tcount_iter")
check_cases = [
    (2, 7, 4, 2),
    (2, 7, 3, 0),
    (3, 11, 1, 3),
    (0, 7, 0, 6),
    (0, 7, 1, 1),
]
for a, b, c, expected in check_cases:
    naive = count_naive(a, b, c)
    fast = count_fastpow(a, b, c)
    iterative = count_iter(a, b, c)
    print(a, b, c, expected, naive, fast, iterative, sep="\t")
    assert naive == fast == iterative == expected, (a, b, c)


def time_counter(func, a, b, c, repeats=3):
    times = []
    for x in range(repeats):
        start = time.perf_counter()
        func(a, b, c)
        end = time.perf_counter()
        times.append(end - start)
    sorted_times = sorted(times)
    return sorted_times[1]


b_values = [100, 300, 1000, 3000, 10000]

functions = {
    "count_naive": count_naive,
    "count_fastpow": count_fastpow,
    "count_iter": count_iter
}

times = {"count_naive": [], "count_fastpow": [], "count_iter": []}

for b in b_values:
    for name, func in functions.items():
        current_time = time_counter(func, 2, b, 1)
        times[name].append(current_time)
    print(f"b = {b}:")
    for name in functions:
        print(f"  {name}: {times[name][-1]:.6f} сек.")

for name, values in times.items():
    plt.plot(b_values, values, marker="o", label=name)
plt.xscale("log")
plt.yscale("log")
plt.xlabel("b")
plt.ylabel("Время выполнения (секунды)")
plt.title("Сравнение времени выполнения алгоритмов")
plt.legend()
plt.grid(True)
plt.show()

b_values = [7, 11, 13, 17]
a_values = [2, 3, 5]

changes = []

for b in b_values:
    print(f"\nb = {b}")
    print("| a | b | c | N(a,b,c) | N(a,b,(c+1)%b) |")
    print("|---:|---:|---:|---:|---:|")
    for a in a_values:
        for c in range(b):
            result_1 = count_iter(a, b, c)
            c_next = (c + 1) % b
            result_2 = count_iter(a, b, c_next)
            print(
                f"| {a} | {b} | {c} | "
                f"{result_1} | {result_2} |"
            )
            if result_1 != result_2:
                changes.append((a, b, c, c_next, result_1, result_2))

print("\nСлучаи изменения количества решений:")
for change in changes:
    a, b, c, c_next, result_1, result_2 = change
    print(
        f"(a={a}, b={b}, c={c}): "
        f"{result_1} -> {result_2} "
        f"при переходе к c={c_next}"
    )

a_changes = []

print(
    "a\tb\tc\tN(a,b,c)\t"
    "N((a+1)%b,b,c)\tN((a-1)%b,b,c)"
)

for b in [7, 11, 13, 17]:
    for a in [2, 3, 5]:
        for c in range(b):
            a_plus = (a + 1) % b
            a_minus = (a - 1) % b
            result = count_iter(a, b, c)
            result_plus = count_iter(a_plus, b, c)
            result_minus = count_iter(a_minus, b, c)
            print(
                f"{a}\t{b}\t{c}\t"
                f"{result}\t{result_plus}\t{result_minus}"
            )
            if result != result_plus:
                a_changes.append((a, b, c, a_plus, result, result_plus))
            if result != result_minus:
                a_changes.append((a, b, c, a_minus, result, result_minus))

print("\nСлучаи изменения количества решений:")
for change in a_changes:
    a, b, c, a_new, old, new = change
    print(
        f"(a={a}, b={b}, c={c}): "
        f"{old} -> {new} при переходе к a={a_new}"
    )


b_changes_plus = 0
b_changes_minus = 0


print(
    "a\tb\tc\tN(a,b,c)\t"
    "N(a%(b+1),b+1,c%(b+1))\t"
    "N(a%(b-1),b-1,c%(b-1))"
)


for b in [7, 11, 13, 17]:
    for a in [2, 3, 5]:
        for c in range(b):
            result = count_iter(a, b, c)
            b_plus = b + 1
            a_plus = a % b_plus
            c_plus = c % b_plus
            result_plus = count_iter(
                a_plus, b_plus, c_plus
            )
            b_minus = b - 1
            a_minus = a % b_minus
            c_minus = c % b_minus
            result_minus = count_iter(
                a_minus, b_minus, c_minus
            )
            print(
                f"{a}\t{b}\t{c}\t{result}\t"
                f"{result_plus}\t{result_minus}"
            )
            if result != result_plus:
                b_changes_plus += 1
            if result != result_minus:
                b_changes_minus += 1
print("\nКоличество случаев изменения результата:")
print(f"При увеличении b: {b_changes_plus}")
print(f"При уменьшении b: {b_changes_minus}")


def calculate_sensitivity(a, b, c, a_new, b_new, c_new):
    old_result = count_iter(a, b, c)
    new_result = count_iter(a_new, b_new, c_new)
    output_change = abs(new_result - old_result) / max(old_result, 1)
    parameter_change = max(
        abs(a_new - a) / max(abs(a), 1),
        abs(b_new - b) / max(abs(b), 1),
        abs(c_new - c) / max(abs(c), 1)
    )
    if parameter_change == 0:
        return None
    return output_change / parameter_change


points = [
    (2, 7, 0),
    (2, 7, 1),
    (3, 7, 3),
    (2, 11, 4),
    (3, 11, 2),
    (5, 11, 5),
    (2, 13, 2),
    (3, 13, 1),
    (2, 17, 0),
    (3, 17, 9)
]

print(
    "a\tb\tc\tN\tS(a+)\tS(a-)\t"
    "S(c+)\tS(c-)\tS(b+)\tS(b-)\tkappa_lab"
)

for a, b, c in points:
    perturbations = [
        ((a + 1) % b, b, c),
        ((a - 1) % b, b, c),
        (a, b, (c + 1) % b),
        (a, b, (c - 1) % b),
        (a % (b + 1), b + 1, c % (b + 1)),
        (a % (b - 1), b - 1, c % (b - 1))
    ]
    values = []
    for a_new, b_new, c_new in perturbations:
        value = calculate_sensitivity(
            a, b, c, a_new, b_new, c_new
        )
        values.append(value)
    valid_values = [v for v in values if v is not None]
    kappa = max(valid_values, default=0)
    result = count_iter(a, b, c)
    formatted = [
        "-" if v is None else f"{v:.4f}"
        for v in values
    ]
    print(
        f"{a}\t{b}\t{c}\t{result}\t"
        + "\t".join(formatted)
        + f"\t{kappa:.4f}"
    )


print("\nЧувствительность при переходе из N = 0 в N > 0:")
print("p\tp'\tN(p)\tN(p')\tСтрогая S\tРегуляризованная S")
zero_transitions = [
    ((1, 3, 2), (2, 3, 2)),
    ((1, 4, 2), (1, 4, 1)),
    ((2, 4, 3), (3, 4, 3)),
]
for point, neighbor in zero_transitions:
    old_result = count_iter(*point)
    new_result = count_iter(*neighbor)
    sensitivity = calculate_sensitivity(*point, *neighbor)
    print(point, neighbor, old_result, new_result, "+∞", f"{sensitivity:g}", sep="\t")


def get_perturbations(a, b, c):
    perturbations = [
        ("a+", ((a + 1) % b, b, c)),
        ("a-", ((a - 1) % b, b, c)),
        ("c+", (a, b, (c + 1) % b)),
        ("c-", (a, b, (c - 1) % b)),
        ("b+", (a % (b + 1), b + 1, c % (b + 1)))
    ]
    if b - 1 >= 2:
        perturbations.append(("b-", (a % (b - 1), b - 1, c % (b - 1))))
    return perturbations


def sensitivity_from_results(a, b, c, a_new, b_new, c_new, old_result, new_result):
    output_change = abs(new_result - old_result) / max(old_result, 1)
    parameter_change = max(
        abs(a_new - a) / max(abs(a), 1),
        abs(b_new - b) / max(abs(b), 1),
        abs(c_new - c) / max(abs(c), 1)
    )
    return output_change / parameter_change


histogram = {}
zero_count = 0
two_or_more_count = 0
max_kappa = -1
max_point = None
max_details = None
stable_point = None
fractions_by_b = []

for b in range(2, 51):
    changed_points = 0
    for a in range(b):
        for c in range(b):
            old_result = count_iter(a, b, c)
            histogram[old_result] = histogram.get(old_result, 0) + 1
            if old_result == 0:
                zero_count += 1
            if old_result >= 2:
                two_or_more_count += 1
            details = []
            has_change = False
            for name, (a_new, b_new, c_new) in get_perturbations(a, b, c):
                new_result = count_iter(a_new, b_new, c_new)
                sensitivity = sensitivity_from_results(
                    a, b, c,
                    a_new, b_new, c_new,
                    old_result, new_result
                )
                details.append(
                    (name, (a_new, b_new, c_new),
                     new_result, sensitivity)
                )
                if new_result != old_result:
                    has_change = True
            kappa = max(item[3] for item in details)
            if kappa > max_kappa:
                max_kappa = kappa
                max_point = (a, b, c)
                max_details = details
            if not has_change and stable_point is None:
                stable_point = (a, b, c, old_result)
            if has_change:
                changed_points += 1
    fraction = changed_points / (b * b)
    fractions_by_b.append((b, fraction))

print("Всего точек:", sum(histogram.values()))
print("Количество точек с N = 0:", zero_count)
print("Количество точек с N >= 2:", two_or_more_count)
print("Максимальная kappa_lab:", max_kappa)
print("Точка с максимальной чувствительностью:", max_point)
print("\nВозмущения точки с максимальной чувствительностью:")
for name, new_point, new_result, sensitivity in max_details:
    print(
        name,
        "p' =", new_point,
        "N(p') =", new_result,
        "S =", round(sensitivity, 4)
    )
print("\nПример устойчивой точки:", stable_point)

values = sorted(histogram.keys())
counts = [histogram[n] for n in values]
plt.figure(figsize=(10, 5))
plt.bar(values, counts)
plt.xlabel("Количество решений N")
plt.ylabel("Количество наборов параметров")
plt.title("Распределение N(a, b, c) при b <= 50")
plt.xticks(values)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

b_values = [item[0] for item in fractions_by_b]
fractions = [item[1] * 100 for item in fractions_by_b]
plt.figure(figsize=(10, 5))
plt.plot(b_values, fractions, marker="o")
plt.xlabel("Модуль b")
plt.ylabel("Доля точек с изменением N, %")
plt.title("Зависимость доли изменяющихся точек от b")
plt.ylim(0, 100)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

K = 500


def get_sparse_exponents(b):
    return {
        i * (b - 1) // (K - 1)
        for i in range(K)
    }


def count_sp_naive(a, b, c):
    count = 0
    for y in get_sparse_exponents(b):
        residue = 1
        for x in range(y):
            residue = (residue * a) % b
        if residue == c:
            count += 1
    return count


def count_sp_fastpow(a, b, c):
    count = 0
    for y in get_sparse_exponents(b):
        residue = pow(a, y, b)
        if residue == c:
            count += 1
    return count


def count_sp_iter(a, b, c):
    count = 0
    residue = 1
    sparse_exponents = get_sparse_exponents(b)
    for y in range(b):
        if y in sparse_exponents and residue == c:
            count += 1
        residue = (residue * a) % b
    return count


print("\nПроверка разреженной модели:")
print("a\tb\tc\tcount_sp_naive\tcount_sp_fastpow\tcount_sp_iter")
checked = 0
for b in [7, 11, 499, 500, 501, 1000, 10**5]:
    for a, c in [(2, 0), (3, 1), (b - 1, b - 1)]:
        naive = count_sp_naive(a, b, c)
        fast = count_sp_fastpow(a, b, c)
        iterative = count_sp_iter(a, b, c)
        print(a, b, c, naive, fast, iterative, sep="\t")
        assert naive == fast == iterative, (a, b, c)
        checked += 1
print(f"Результаты совпали на всех {checked} наборах.")


def measure_time(function, a, b, c, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = function(a, b, c)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
    times.sort()
    return result, times[len(times) // 2]


B_VALUES = [10 ** 3, 10 ** 5, 10 ** 7, 10 ** 9, 10 ** 12, 10 ** 15]

A = 2
C = 1
LIMIT = 60


def benchmark_linear(function):
    results = {}
    previous_b = None
    previous_time = None
    for b in B_VALUES:
        if previous_b is not None:
            estimate = previous_time * b / previous_b
            if estimate > LIMIT:
                results[b] = f"не выполнять (оценка {estimate:.6g} с)"
                continue
        repeats = 3 if b <= 10 ** 5 else 1
        result, elapsed = measure_time(function, A, b, C, repeats)
        if elapsed > LIMIT:
            results[b] = f"не выполнять (замер {elapsed:.2f} с)"
        else:
            results[b] = f"{elapsed:.6f}"
        previous_b = b
        previous_time = elapsed
    return results


def benchmark_fastpow():
    results = {}
    for b in B_VALUES:
        result, elapsed = measure_time(count_sp_fastpow, A, b, C, 3)
        results[b] = elapsed
    return results


naive_times = benchmark_linear(count_sp_naive)
fastpow_times = benchmark_fastpow()
iter_times = benchmark_linear(count_sp_iter)


print("\nВремя на разреженном наборе, с:")
print("b\tcount_sp_naive\tcount_sp_fastpow\tcount_sp_iter")
for b in B_VALUES:
    print(b, naive_times[b], f"{fastpow_times[b]:.6f}", iter_times[b], sep="\t")


def get_sparse_perturbations(a, b, c):
    return [
        ("a+", ((a + 1) % b, b, c)),
        ("a-", ((a - 1) % b, b, c)),
        ("b+", (a % (b + 1), b + 1, c % (b + 1))),
        ("b-", (a % (b - 1), b - 1, c % (b - 1))),
        ("c+", (a, b, (c + 1) % b)),
        ("c-", (a, b, (c - 1) % b))
    ]


def calculate_sparse_sensitivity(a, b, c, a_new, b_new, c_new, old_result):
    new_result = count_sp_fastpow(a_new, b_new, c_new)
    output_change = (abs(new_result - old_result) / max(old_result, 1))
    parameter_change = max(
        abs(a_new - a) / max(abs(a), 1),
        abs(b_new - b) / max(abs(b), 1),
        abs(c_new - c) / max(abs(c), 1)
    )
    sensitivity = output_change / parameter_change
    return new_result, sensitivity


B_VALUES = [10 ** 6, 10 ** 9, 10 ** 12]

A = 2
C = 1

print("b\tN_sp\tS(a+)\tS(a-)\tS(b+)\tS(b-)\tS(c+)\tS(c-)\tkappa_lab")

for b in B_VALUES:
    old_result = count_sp_fastpow(A, b, C)
    values = []
    for name, (a_new, b_new, c_new) in get_sparse_perturbations(A, b, C):
        new_result, sensitivity = calculate_sparse_sensitivity(A, b, C,a_new, b_new, c_new,old_result)
        values.append((name, new_result, sensitivity))
    kappa = max(item[2] for item in values)
    print(
        f"{b}\t{old_result}\t"
        + "\t".join(f"{item[2]:.4f}" for item in values)
        + f"\t{kappa:.4f}"
    )
    for name, new_result, sensitivity in values:
        print(
            f"  {name}: N_sp'={new_result}, "
            f"S={sensitivity:.4f}"
        )


print("\nПроверка единственности решения при b = 10¹² и c = 1:")
for a in [2, 1]:
    result = count_sp_fastpow(a, 10**12, 1)
    print(f"a = {a}: N_sp = {result}")
