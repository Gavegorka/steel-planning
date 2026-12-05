import json
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import pandas as pd
import pyomo.environ as pyo

from model import build_model


def validate_solution(model, tolerance=1e-6):
    max_violation = 0.0
    for constraint in model.component_data_objects(pyo.Constraint, active=True):
        value = pyo.value(constraint.body)
        if constraint.has_lb():
            max_violation = max(max_violation, pyo.value(constraint.lower) - value)
        if constraint.has_ub():
            max_violation = max(max_violation, value - pyo.value(constraint.upper))

    for variable in model.component_data_objects(pyo.Var, active=True):
        value = pyo.value(variable)
        if variable.has_lb():
            max_violation = max(max_violation, pyo.value(variable.lb) - value)
        if variable.has_ub():
            max_violation = max(max_violation, value - pyo.value(variable.ub))

    if max_violation > tolerance:
        raise RuntimeError(f"Нарушение ограничений {max_violation:.6g} т")
    return max_violation


def solve_model(model, solver):
    start = perf_counter()
    results = solver.solve(model, tee=False, load_solutions=False)
    elapsed = perf_counter() - start
    if results.solver.termination_condition != pyo.TerminationCondition.optimal:
        raise RuntimeError(
            f"CPLEX завершил решение со статусом {results.solver.termination_condition}"
        )
    model.solutions.load_from(results)
    max_violation = validate_solution(model)
    return results, elapsed, max_violation


def print_plan(model):
    monthly_rows = []
    shipment_rows = []
    stock_rows = []
    months = list(model.months)

    for month in months:
        periods = [
            t for t in model.periods
            if pyo.value(model.period_to_month[t]) == month
        ]
        last_period = periods[-1]
        row = {"Месяц": month}
        for mill in model.mills_M:
            row[f"{mill}, т"] = sum(
                pyo.value(model.produce[mill, t]) for t in periods
            )
        row["Спрос, т"] = sum(
            pyo.value(model.demand[node, t])
            for node in model.points_N
            for t in periods
        )
        row["Запас на конец, т"] = sum(
            pyo.value(model.stock[node, last_period]) for node in model.points_N
        )
        monthly_rows.append(row)

        for origin, destination in model.routes_A:
            shipment_rows.append({
                "Маршрут": f"{origin} → {destination}",
                "Месяц": month,
                "Тонн": sum(
                    pyo.value(model.transfer[origin, destination, t]) for t in periods
                ),
            })

        for node in model.points_N:
            tons = pyo.value(model.stock[node, last_period])
            if tons > 1e-6:
                stock_rows.append({"Месяц": month, "Узел": node, "Запас, т": tons})

    print("\nВыпуск, спрос и запасы")
    print(pd.DataFrame(monthly_rows).round(3).to_string(index=False))

    shipments = pd.DataFrame(shipment_rows).pivot(
        index="Маршрут", columns="Месяц", values="Тонн"
    )
    print("\nПеревозки по маршрутам, т")
    print(shipments[months].round(3).to_string())

    print("\nПоложительные запасы на конец месяца")
    stocks = pd.DataFrame(stock_rows, columns=["Месяц", "Узел", "Запас, т"])
    print(stocks.round(3).to_string(index=False))
    print(f"\nПеревозки {pyo.value(model.transport_cost):.5f} $")
    print(f"Хранение {pyo.value(model.holding_cost):.5f} $")


def capacity_analysis(model):
    rows = []
    for mill in model.mills_M:
        for period in model.periods:
            constraint = model.mill_capacity_limit[mill, period]
            production = pyo.value(model.produce[mill, period])
            capacity = pyo.value(constraint.upper)
            slack = capacity - production
            rows.append({
                "Завод": mill,
                "Период": period,
                "Месяц": pyo.value(model.period_to_month[period]),
                "Выпуск, т": production,
                "Мощность, т": capacity,
                "Запас мощности, т": slack,
                "На пределе": abs(slack) <= 1e-6,
                "Оценка, $/т": model.dual[constraint],
            })
    return pd.DataFrame(rows).sort_values(["Оценка, $/т", "Завод", "Период"])


def sensitivity_analysis(model, solver):
    base_cost = pyo.value(model.total_cost)
    extra_capacity = 1.0
    experiments = [
        ("Youngstown", "mill_capacity_limit", ("Youngstown", 13)),
        ("Youngstown → Albany", "route_capacity_limit", ("Youngstown", "Albany", 36)),
        ("Pittsburgh → Gary", "route_capacity_limit", ("Pittsburgh", "Gary", 36)),
    ]
    rows = []
    for label, component_name, index in experiments:
        constraint = getattr(model, component_name)[index]
        dual_price = model.dual[constraint]
        original_limit = pyo.value(constraint.upper)
        original_volume = pyo.value(constraint.body)
        scenario = model.clone()

        if component_name == "mill_capacity_limit":
            scenario.mill_capacity[index] = original_limit + extra_capacity
        else:
            scenario.route_capacity_limit[index].set_value(
                scenario.transfer[index] <= original_limit + extra_capacity
            )

        solve_model(scenario, solver)
        new_cost = pyo.value(scenario.total_cost)
        new_volume = pyo.value(getattr(scenario, component_name)[index].body)
        rows.append({
            "Ограничение": label,
            "Период": index[-1],
            "Добавлено, т": extra_capacity,
            "Оценка, $/т": dual_price,
            "Прогноз экономии, $": -dual_price * extra_capacity,
            "Экономия, $": base_cost - new_cost,
            "Объём до, т": original_volume,
            "Объём после, т": new_volume,
            "Стоимость, $": new_cost,
        })
    return pd.DataFrame(rows)


def main():
    data_path = Path(__file__).with_name("american_steel_lp.json")
    with data_path.open(encoding="utf-8") as file:
        data = json.load(file)

    solver = pyo.SolverFactory("cplex_direct")
    if not solver.available(exception_flag=False):
        raise RuntimeError("CPLEX недоступен. Проверьте установку пакета cplex.")

    print(f"Python {sys.version.split()[0]}")
    print(f"Pyomo {version('pyomo')}, CPLEX Python API {version('cplex')}")
    print(f"CPLEX {'.'.join(str(part) for part in solver.version())}, pandas {version('pandas')}")

    model = build_model(data)
    results, elapsed, max_violation = solve_model(model, solver)
    print(f"\nПеременных {model.nvariables()}, ограничений {model.nconstraints()}")
    print(f"Статус {results.solver.termination_condition}")
    print(f"Минимальная стоимость {pyo.value(model.total_cost):.5f} $")
    print(f"Время вызова solve {elapsed:.3f} с")
    print(f"Максимальное нарушение ограничений {max_violation:.3g} т")
    print_plan(model)

    capacities = capacity_analysis(model)
    nonzero = capacities["Оценка, $/т"].abs() > 1e-6
    print("\nНенулевые двойственные оценки мощностей заводов")
    print(capacities.loc[nonzero].round(6).to_string(index=False))
    print(f"\nВсего ограничений мощности {len(capacities)}")
    print(f"На пределе {int(capacities['На пределе'].sum())}")
    print(f"С ненулевой оценкой {int(nonzero.sum())}")

    print("\nЧувствительность к увеличению лимита на одну тонну")
    print(sensitivity_analysis(model, solver).round(6).to_string(index=False))


if __name__ == "__main__":
    main()
