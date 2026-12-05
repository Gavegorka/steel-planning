import pyomo.environ as pyo


def build_model(data):
    model = pyo.ConcreteModel(name="Steel planning")
    periods_per_month = data["calendar_rules"]["periods_per_month"]
    initial_stock = data["calendar_rules"]["initial_stock_t_each_node"]
    final_stock = data["calendar_rules"]["final_stock_t_each_node"]

    model.mills_M = pyo.Set(initialize=data["mills"])
    model.points_N = pyo.Set(
        initialize=data["mills"]
        + data["regional_warehouses"]
        + data["customer_warehouses"]
    )
    model.routes_A = pyo.Set(
        dimen=2,
        initialize=[
            (route["origin"], route["destination"])
            for route in data["routes"]
        ],
    )
    model.periods = pyo.Set(
        initialize=[period["period"] for period in data["periods"]],
        ordered=True,
    )
    model.months = pyo.Set(initialize=list(data["monthly_source_data"]))

    model.tariffs = pyo.Param(
        model.routes_A,
        initialize={
            (route["origin"], route["destination"]): route["shipping_usd_per_1000t"]
            for route in data["routes"]
        },
    )
    model.holding_costs = pyo.Param(
        model.points_N,
        initialize=data["holding_usd_per_1000t_month"],
    )
    model.period_to_month = pyo.Param(
        model.periods,
        initialize={period["period"]: period["month"] for period in data["periods"]},
        within=pyo.Any,
    )

    def multiplier_rule(model, origin, destination, period):
        surcharge = data["june_shipping_surcharge"]
        month = pyo.value(model.period_to_month[period])
        if origin == surcharge["origin"] and month == "June":
            return surcharge["multiplier"]
        return 1.0

    model.shipping_multiplier = pyo.Param(
        model.routes_A, model.periods, initialize=multiplier_rule
    )
    model.demand = pyo.Param(
        model.points_N,
        model.periods,
        initialize={
            (warehouse, period_data["period"]): amount
            for period_data in data["periods"]
            for warehouse, amount in period_data["demand_t"].items()
        },
        default=0,
    )

    mill_capacity = {}
    for period_data in data["periods"]:
        period = period_data["period"]
        month = period_data["month"]
        for mill in data["mills"]:
            monthly_capacity = data["monthly_source_data"][month]["mill_capacity_t"][mill]
            mill_capacity[mill, period] = monthly_capacity / periods_per_month

    model.mill_capacity = pyo.Param(
        model.mills_M,
        model.periods,
        initialize=mill_capacity,
        mutable=True,
    )
    model.contract_min_t_month = pyo.Param(
        model.routes_A,
        initialize={
            (route["origin"], route["destination"]): route["contract_min_t_month"]
            for route in data["routes"]
        },
    )
    model.capacity_t_month = pyo.Param(
        model.routes_A,
        initialize={
            (route["origin"], route["destination"]): route["capacity_t_month"]
            for route in data["routes"]
        },
    )

    model.produce = pyo.Var(model.mills_M, model.periods, domain=pyo.NonNegativeReals)
    model.transfer = pyo.Var(model.routes_A, model.periods, domain=pyo.NonNegativeReals)
    model.stock = pyo.Var(model.points_N, model.periods, domain=pyo.NonNegativeReals)

    model.transport_cost = pyo.Expression(
        expr=sum(
            model.tariffs[i, j]
            * model.shipping_multiplier[i, j, t]
            * model.transfer[i, j, t]
            / 1000
            for i, j in model.routes_A
            for t in model.periods
        )
    )
    model.holding_cost = pyo.Expression(
        expr=sum(
            model.holding_costs[i] * model.stock[i, t] / 1000 / periods_per_month
            for i in model.points_N
            for t in model.periods
        )
    )
    model.total_cost = pyo.Objective(
        expr=model.transport_cost + model.holding_cost,
        sense=pyo.minimize,
    )

    def balance_rule(model, node, period):
        previous_stock = (
            initial_stock
            if period == model.periods.first()
            else model.stock[node, model.periods.prev(period)]
        )
        incoming = sum(
            model.transfer[origin, destination, period]
            for origin, destination in model.routes_A
            if destination == node
        )
        outgoing = sum(
            model.transfer[origin, destination, period]
            for origin, destination in model.routes_A
            if origin == node
        )
        production = model.produce[node, period] if node in model.mills_M else 0
        return (
            previous_stock + incoming + production
            == outgoing + model.demand[node, period] + model.stock[node, period]
        )

    model.balance = pyo.Constraint(model.points_N, model.periods, rule=balance_rule)

    def mill_capacity_rule(model, mill, period):
        return model.produce[mill, period] <= model.mill_capacity[mill, period]

    model.mill_capacity_limit = pyo.Constraint(
        model.mills_M, model.periods, rule=mill_capacity_rule
    )

    def route_capacity_rule(model, origin, destination, period):
        return (
            model.transfer[origin, destination, period]
            <= model.capacity_t_month[origin, destination] / periods_per_month
        )

    model.route_capacity_limit = pyo.Constraint(
        model.routes_A, model.periods, rule=route_capacity_rule
    )

    def contract_min_rule(model, origin, destination, month):
        minimum = model.contract_min_t_month[origin, destination]
        if pyo.value(minimum) == 0:
            return pyo.Constraint.Skip
        monthly_transfer = sum(
            model.transfer[origin, destination, period]
            for period in model.periods
            if pyo.value(model.period_to_month[period]) == month
        )
        return monthly_transfer >= minimum

    model.contract_minimum = pyo.Constraint(
        model.routes_A, model.months, rule=contract_min_rule
    )

    def final_stock_rule(model, node):
        return model.stock[node, model.periods.last()] == final_stock

    model.final_stock_limit = pyo.Constraint(model.points_N, rule=final_stock_rule)
    model.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    return model
