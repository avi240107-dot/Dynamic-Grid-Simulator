"""IOE 5.0 research dashboard (Stage 2).

Preserves the Stage 1 GridSimulation engine and adds a research-oriented UI,
strategy benchmarking, export, and consistent chart styling.
"""
from __future__ import annotations

import io
import pandas as pd
import dash
from dash import dcc, html, dash_table, Input, Output, State, no_update
import plotly.graph_objects as go
import plotly.express as px
import dash_bootstrap_components as dbc

from simulation import GridSimulation

# Local demonstration app: one active simulation per server process.
state = {"simulation": None, "last_results": None, "benchmark": None}

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    title="IOE 5.0 | Dynamic Grid Power Management",
    assets_folder="assets",
    update_title="Updating IOE 5.0...",
    suppress_callback_exceptions=False,
)

NAVY = "#10243A"
BLUE = "#2878B5"
TEAL = "#139C91"
GREEN = "#2B9B70"
AMBER = "#E5A43B"
RED = "#D95757"
MUTED = "#66788A"
GRID = "#E8EEF4"


def metric_card(label: str, value: str, detail: str, accent: str = BLUE):
    return dbc.Card(
        dbc.CardBody([
            html.Div(label.upper(), className="metric-label"),
            html.Div(value, className="metric-value"),
            html.Div(detail, className="metric-detail"),
        ]),
        className="metric-card h-100",
        style={"borderTop": f"4px solid {accent}"},
    )


def base_figure(title: str, x_title: str = "Hour of day", y_title: str = "Power (MW)"):
    fig = go.Figure()
    fig.update_layout(
        title={"text": title, "x": 0.02, "xanchor": "left"},
        template="plotly_white",
        font={"family": "Arial, sans-serif", "size": 12, "color": NAVY},
        title_font={"size": 16, "color": NAVY},
        xaxis_title=x_title,
        yaxis_title=y_title,
        margin={"l": 48, "r": 24, "t": 62, "b": 48},
        paper_bgcolor="white",
        plot_bgcolor="white",
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.12, "x": 0, "font": {"size": 10}},
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    return fig


def blank_figure(title: str, x_title: str = "Hour of day", y_title: str = "Power (MW)"):
    return base_figure(title, x_title, y_title)

def make_3d_grid_figure(df: pd.DataFrame):
    fig = go.Figure()

    # Main grid nodes
    nodes = {
        "Substation": (0, 0, 0),
        "Solar Farm": (-5, 4, 1),
        "Wind Farm": (-5, -4, 2),
        "Power Plant": (5, 4, 1),
        "Battery": (5, -4, 2),
        "City Load": (0, 0, 5),
    }

    colors = {
        "Substation": "#F4A62A",
        "Solar Farm": "#FFD166",
        "Wind Farm": "#4CC9F0",
        "Power Plant": "#EF476F",
        "Battery": "#06D6A0",
        "City Load": "#118AB2",
    }

    # Transmission connections
    connections = [
        ("Substation", "Solar Farm"),
        ("Substation", "Wind Farm"),
        ("Substation", "Power Plant"),
        ("Substation", "Battery"),
        ("Substation", "City Load"),
    ]

    for start, end in connections:
        x1, y1, z1 = nodes[start]
        x2, y2, z2 = nodes[end]

        fig.add_trace(go.Scatter3d(
            x=[x1, x2],
            y=[y1, y2],
            z=[z1, z2],
            mode="lines",
            line={"color": "#5B6B7A", "width": 7},
            hoverinfo="skip",
            showlegend=False,
        ))

    # Grid components
    for name, (x, y, z) in nodes.items():
        fig.add_trace(go.Scatter3d(
            x=[x],
            y=[y],
            z=[z],
            mode="markers+text",
            text=[name],
            textposition="top center",
            marker={
                "size": 18,
                "color": colors[name],
                "line": {"color": "white", "width": 2},
            },
            name=name,
            hovertemplate=f"{name}<extra></extra>",
        ))

    fig.update_layout(
        title="3D Digital Twin Grid View",
        template="plotly_dark",
        height=600,
        margin={"l": 0, "r": 0, "t": 55, "b": 0},
        showlegend=False,
        scene={
            "xaxis": {"title": "Grid X", "showbackground": False},
            "yaxis": {"title": "Grid Y", "showbackground": False},
            "zaxis": {"title": "Power/Level", "showbackground": False},
            "camera": {
                "eye": {"x": 1.6, "y": 1.6, "z": 1.2}
            },
        },
    )

    return fig
def make_live_figures(df: pd.DataFrame):
    supply = base_figure("Live supply and demand", "Hour of day", "Power (MW)")
    supply.add_trace(go.Scatter(x=df.Hour, y=df.Supply_MW, name="Delivered supply",
                                mode="lines+markers", line={"color": BLUE, "width": 3},
                                marker={"size": 6}))
    supply.add_trace(go.Scatter(x=df.Hour, y=df.Demand_MW, name="Demand",
                                mode="lines+markers", line={"color": RED, "width": 2, "dash": "dash"},
                                marker={"size": 5}))

    latest = df.iloc[-1]
    mix = go.Figure(go.Pie(
        labels=["Solar + wind", "Dispatchable plant", "Battery discharge"],
        values=[max(0, latest.Renewable_MW), max(0, latest.Plant_MW), max(0, latest.Battery_Discharge_MW)],
        hole=0.62,
        marker={"colors": [TEAL, BLUE, AMBER]},
        textinfo="label+percent",
        sort=False,
    ))
    mix.update_layout(title={"text": "Current delivered generation mix", "x": 0.02},
                      template="plotly_white", font={"family": "Arial", "size": 11, "color": NAVY},
                      margin={"l": 15, "r": 15, "t": 62, "b": 20}, showlegend=False,
                      annotations=[{"text": "Current<br>hour", "x": 0.5, "y": 0.5,
                                     "showarrow": False, "font": {"size": 12, "color": MUTED}}])

    balance = base_figure("Grid balance before and after dispatch", "Hour of day", "Balance (MW)")
    balance.add_hline(y=0, line_dash="dot", line_color=MUTED)
    balance.add_trace(go.Scatter(x=df.Hour, y=df.Pre_Dispatch_Balance_MW, name="Before dispatch",
                                 mode="lines+markers", line={"color": AMBER, "width": 2}))
    balance.add_trace(go.Scatter(x=df.Hour, y=df.Post_Dispatch_Balance_MW, name="After dispatch",
                                 mode="lines+markers", line={"color": GREEN, "width": 2}))

    battery = base_figure("Battery state of charge", "Hour of day", "SOC (%)")
    battery.add_trace(go.Scatter(x=df.Hour, y=df.Battery_SOC_pct, name="Battery SOC",
                                 mode="lines+markers", line={"color": TEAL, "width": 3},
                                 fill="tozeroy", fillcolor="rgba(19,156,145,0.12)"))
    battery.update_yaxes(range=[0, 100])
    return supply, mix, balance, battery


def make_forecast_figure(df: pd.DataFrame):
    fig = base_figure("Actual demand and one-step-ahead forecast", "Simulation hour", "Demand (MW)")
    fig.add_trace(go.Scatter(x=df.Hour, y=df.Demand_MW, name="Observed demand",
                             mode="lines+markers", line={"color": BLUE, "width": 3}))
    # Forecast_Next_Hour_MW is generated at hour t for t+1; shift its x coordinate.
    forecast_x = [int(h) + 1 for h in df.Hour]
    fig.add_trace(go.Scatter(x=forecast_x, y=df.Forecast_Next_Hour_MW,
                             name="Forecast made one hour earlier", mode="lines+markers",
                             line={"color": AMBER, "width": 2, "dash": "dash"}))
    fig.update_xaxes(range=[0, 24], dtick=2)
    return fig


def run_benchmark():
    strategy_names = ["Simple", "Prioritize Renewables", "Predictive Optimization"]
    rows = []
    for name in strategy_names:
        result = GridSimulation(name, seed=7).run()
        rows.append({
            "Strategy": name,
            "Unmet energy (MWh)": result.Unmet_Demand_MW.sum(),
            "Renewable share (%)": 100 * result.Renewable_MW.sum() / max(result.Supply_MW.sum(), 1.0),
            "Curtailment (MWh)": result.Curtailed_MW.sum(),
            "Operating cost proxy": result.Operating_Cost_Proxy.sum(),
            "CO2 proxy (t)": result.CO2_Proxy_t.sum(),
            "Mean forecast MAE (MW)": result.Forecast_MAE_MW.mean(),
            "Mean forecast RMSE (MW)": result.Forecast_RMSE_MW.mean(),
        })
    return pd.DataFrame(rows)


# ------------------------------- Layout ------------------------------------
header = dbc.Row([
    dbc.Col([
        html.Div("IOE 5.0", className="brand-kicker"),
        html.H1("Dynamic Grid Power Management", className="page-title"),
        html.P("Predictive forecasting · constrained dispatch · renewable integration",
               className="page-subtitle"),
    ], md=9),
    dbc.Col(html.Div([html.Span("RESEARCH PROTOTYPE", className="prototype-pill"),
                      html.Div("24-hour simulation", className="header-note")],
                     className="text-md-end pt-2"), md=3),
], className="align-items-center page-header")

app.layout = dbc.Container([
    header,
    dbc.Tabs([
        dbc.Tab(label="Live operations", tab_id="tab-live", children=[
            dbc.Card(dbc.CardBody([
                dbc.Row([
                    dbc.Col([html.Label("Dispatch strategy", className="control-label"),
                             dcc.Dropdown(id="strategy-dropdown", clearable=False,
                                 value="Predictive Optimization", searchable=False,
                                 options=[
                                     {"label": "Predictive optimization · XGBoost + LP", "value": "Predictive Optimization"},
                                     {"label": "Renewable-first dispatch", "value": "Prioritize Renewables"},
                                     {"label": "Simple balancing baseline", "value": "Simple"},
                                 ])], md=8),
                    dbc.Col(dbc.Button([html.Span("▶", className="button-icon"), " Start / Reset"],
                                       id="start-button", color="primary", className="w-100 action-button"),
                            md=2, className="d-flex align-items-end"),
                    dbc.Col(dbc.Button("Export CSV", id="export-button", color="secondary",
                                       outline=True, className="w-100 action-button"),
                            md=2, className="d-flex align-items-end"),
                ], className="g-3 align-items-end"),
            ]), className="control-panel mb-3"),
            dbc.Row(id="kpi-row", className="g-3 mb-3"),
            dbc.Row([
                dbc.Col(dbc.Card(dbc.CardBody(dcc.Graph(id="live-graph", config={"displaylogo": False})),
                                 className="chart-card h-100"), lg=8),
                dbc.Col(dbc.Card(dbc.CardBody(dcc.Graph(id="pie-chart", config={"displaylogo": False})),
                                 className="chart-card h-100"), lg=4),
            ], className="g-3 mb-3"),
            dbc.Row([
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            dcc.Graph(
                                id="digital-twin-3d-graph",
                                config={
                                    "displaylogo": False,
                                    "responsive": True,
                                },
                            )
                        ),
                        className="chart-card h-100",
                    ),
                    lg=12,
                ),
            ], className="g-3 mb-3"),
            dbc.Row([
                dbc.Col(dbc.Card(dbc.CardBody(dcc.Graph(id="balance-graph", config={"displaylogo": False})),
                                 className="chart-card h-100"), lg=6),
                dbc.Col(dbc.Card(dbc.CardBody(dcc.Graph(id="battery-graph", config={"displaylogo": False})),
                                 className="chart-card h-100"), lg=6),
            ], className="g-3 mb-3"),
            dbc.Card([dbc.CardHeader("Dispatch and event log"),
                      dbc.CardBody(dash_table.DataTable(
                          id="log-table", columns=[{"name": c, "id": c} for c in
                          ["Time", "Status", "Balance (MW)", "Action"]],
                          page_size=8, style_table={"overflowX": "auto"},
                          style_cell={"fontFamily": "Arial", "fontSize": 12, "padding": "9px",
                                      "textAlign": "left", "whiteSpace": "normal", "height": "auto"},
                          style_header={"fontWeight": "700", "backgroundColor": "#F1F5F9",
                                        "color": NAVY, "border": "none"},
                          style_data={"borderColor": GRID},
                          style_data_conditional=[
                              {"if": {"filter_query": '{Status} = "DEFICIT"', "column_id": "Status"},
                               "color": RED, "fontWeight": "bold"},
                              {"if": {"filter_query": '{Status} = "SURPLUS"', "column_id": "Status"},
                               "color": GREEN, "fontWeight": "bold"},
                          ],
                      ))], className="chart-card"),
        ], label_style={"fontWeight": "600"}),

        dbc.Tab(label="Forecast & analytics", tab_id="tab-analytics", children=[
            dbc.Row(id="research-kpis", className="g-3 my-3"),
            dbc.Card(dbc.CardBody(dcc.Graph(id="forecast-graph", config={"displaylogo": False})),
                     className="chart-card mb-3"),
            dbc.Row([
                dbc.Col(dbc.Card(dbc.CardBody(dcc.Graph(id="energy-graph", config={"displaylogo": False})),
                                 className="chart-card h-100"), lg=6),
                dbc.Col(dbc.Card(dbc.CardBody(dcc.Graph(id="cost-graph", config={"displaylogo": False})),
                                 className="chart-card h-100"), lg=6),
            ], className="g-3 mb-3"),
            html.Div("Hourly experimental data", className="section-heading"),
            dash_table.DataTable(id="results-table", page_size=12, sort_action="native",
                filter_action="native", export_format="csv", style_table={"overflowX": "auto"},
                style_cell={"fontFamily": "Arial", "fontSize": 11, "padding": "7px",
                            "minWidth": "105px", "width": "130px", "maxWidth": "220px"},
                style_header={"fontWeight": "bold", "backgroundColor": "#F1F5F9", "color": NAVY},
                style_data={"borderColor": GRID}),
        ]),

        dbc.Tab(label="Strategy benchmark", tab_id="tab-benchmark", children=[
            dbc.Row([
                dbc.Col([html.Div("Reproducible strategy comparison", className="section-heading"),
                         html.P("All strategies use the same synthetic weather seed and 24-hour demand profile. "
                                "Values are simulation outputs, not field measurements.", className="helper-text")], md=9),
                dbc.Col(dbc.Button("Run benchmark", id="benchmark-button", color="primary",
                                   className="w-100 action-button"), md=3,
                        className="d-flex align-items-center"),
            ], className="my-3"),
            dbc.Row(id="benchmark-kpis", className="g-3 mb-3"),
            dbc.Card(dbc.CardBody(dcc.Graph(id="benchmark-graph", config={"displaylogo": False})),
                     className="chart-card mb-3"),
            dash_table.DataTable(id="benchmark-table", page_size=5,
                style_table={"overflowX": "auto"},
                style_cell={"fontFamily": "Arial", "fontSize": 12, "padding": "10px"},
                style_header={"fontWeight": "bold", "backgroundColor": "#F1F5F9", "color": NAVY}),
        ]),

        dbc.Tab(label="System workflow", tab_id="tab-workflow", children=[
            dbc.Card(dbc.CardBody([
                html.Div("IOE 5.0 simulation architecture", className="section-heading text-center"),
                html.Img(src=app.get_asset_url("workflow.svg"), className="workflow-image"),
                dbc.Row([
                    dbc.Col(dbc.Alert([html.Strong("Forecasting. "),
                        "XGBoost estimates next-hour demand from historical load and time features."], color="light"), md=6),
                    dbc.Col(dbc.Alert([html.Strong("Optimization. "),
                        "A six-hour receding-horizon linear program schedules dispatchable generation, "
                        "battery charging/discharging, unmet load and renewable curtailment subject to "
                        "power-balance, ramp-rate and battery state-of-charge limits."], color="light"), md=6),
                ], className="mt-3"),
                html.Div("Research assumptions", className="section-heading mt-2"),
                html.Ul([
                    html.Li("The live dashboard uses the synthetic grid forecaster. The CLI also supports --research-scenario to replay held-out UCI XGBoost household forecasts after explicit scaling; this is not grid-level validation."),
                    html.Li("The network is represented as a simplified single-bus grid."),
                    html.Li("Operating cost and CO₂ values are proxies, not verified tariff or lifecycle values."),
                    html.Li("Forecast evaluation and strategy benchmarking must be repeated on documented real datasets before publication."),
                ], className="assumption-list"),
            ]), className="chart-card my-3"),
        ]),
    ], active_tab="tab-live", className="research-tabs"),
    dcc.Interval(id="interval-component", interval=1500, n_intervals=0, disabled=True),
    dcc.Download(id="download-results"),
    html.Footer("IOE 5.0 · Research prototype · Synthetic-data results must not be represented as field validation",
                className="app-footer"),
], fluid=True, className="app-shell")


# ------------------------------- Callbacks ---------------------------------
@app.callback(
    Output("live-graph", "figure"), Output("kpi-row", "children"), Output("pie-chart", "figure"),
    Output("balance-graph", "figure"), Output("battery-graph", "figure"),
    Output("digital-twin-3d-graph", "figure"),
    Output("log-table", "data"),
    Output("interval-component", "disabled"),
    Output("forecast-graph", "figure"), Output("research-kpis", "children"),
    Output("results-table", "data"), Output("results-table", "columns"),
    Output("energy-graph", "figure"), Output("cost-graph", "figure"),
    Input("interval-component", "n_intervals"), Input("start-button", "n_clicks"),
    State("strategy-dropdown", "value"),
)
def update_dashboard(n_intervals, start_clicks, strategy_name):
    triggered = dash.callback_context.triggered_id
    if triggered == "start-button":
        state["simulation"] = GridSimulation(strategy_name)
        state["last_results"] = None
        return (
            blank_figure("Live supply and demand"), [], blank_figure("Current generation mix"),
            blank_figure("Grid balance before and after dispatch"),
            blank_figure("Battery state of charge", y_title="SOC (%)"),
            blank_figure("3D Digital Twin Grid View"),
            [], False, blank_figure("Actual demand and one-step-ahead forecast"), [], [], [],
            blank_figure("Energy performance", y_title="Energy (MWh)"),
            blank_figure("Operating cost and emissions", y_title="Cumulative proxy"),
        )

    sim = state["simulation"]
    if triggered != "interval-component" or sim is None:
        return (no_update,) * 14
    row = sim.step()
    if row is None:
        return (no_update, no_update, no_update, no_update, no_update, no_update, True,
                no_update, no_update, no_update, no_update, no_update, no_update,no_update)

    df = pd.DataFrame(sim.history)
    state["last_results"] = df.copy()
    supply_fig, mix_fig, balance_fig, battery_fig = make_live_figures(df)
    twin_3d_fig = make_3d_grid_figure(df)
    forecast_fig = make_forecast_figure(df)

    kpis = dbc.Row([
        dbc.Col(metric_card("Delivered supply", f"{row['Supply_MW']:.1f} MW", "Current delivered generation", GREEN), md=4, xl=2),
        dbc.Col(metric_card("Electricity demand", f"{row['Demand_MW']:.1f} MW", "Current simulated load", BLUE), md=4, xl=2),
        dbc.Col(metric_card("Post-dispatch balance", f"{row['Post_Dispatch_Balance_MW']:.2f} MW", "Balance after dispatch", GREEN), md=4, xl=2),
        dbc.Col(metric_card("Consumer satisfaction", f"{row['Satisfaction_pct']:.1f}%", "Average simulated satisfaction", AMBER), md=4, xl=2),
        dbc.Col(metric_card("Battery SOC", f"{row['Battery_SOC_pct']:.1f}%", "Available stored energy", TEAL), md=4, xl=2),
        dbc.Col(metric_card("Unmet demand", f"{row['Unmet_Demand_MW']:.2f} MW", "Load not served", RED), md=4, xl=2),
    ], className="g-3")

    renewable_share = 100 * df.Renewable_MW.sum() / max(df.Supply_MW.sum(), 1.0)
    research_kpis = dbc.Row([
        dbc.Col(metric_card("Renewable share", f"{renewable_share:.1f}%", "Share of delivered supply", TEAL), md=6, xl=3),
        dbc.Col(metric_card("Unmet energy", f"{df.Unmet_Demand_MW.sum():.2f} MWh", "Cumulative unserved energy", RED), md=6, xl=3),
        dbc.Col(metric_card("Renewable curtailment", f"{df.Curtailed_MW.sum():.2f} MWh", "Energy not utilized", AMBER), md=6, xl=3),
        dbc.Col(metric_card("CO₂ emissions proxy", f"{df.CO2_Proxy_t.sum():.2f} t", "Model-based estimate", MUTED), md=6, xl=3),
    ], className="g-3")

    energy_fig = base_figure("Hourly energy components", "Hour of day", "Energy per one-hour interval (MWh)")
    energy_fig.add_trace(go.Bar(x=df.Hour, y=df.Renewable_MW, name="Renewable", marker_color=TEAL))
    energy_fig.add_trace(go.Bar(x=df.Hour, y=df.Plant_MW, name="Dispatchable plant", marker_color=BLUE))
    energy_fig.add_trace(go.Bar(x=df.Hour, y=df.Battery_Discharge_MW, name="Battery discharge", marker_color=AMBER))
    energy_fig.update_layout(barmode="stack")

    cost_fig = base_figure("Cumulative operating cost and CO₂ proxy", "Hour of day", "Cumulative value")
    cost_fig.add_trace(go.Scatter(x=df.Hour, y=df.Operating_Cost_Proxy.cumsum(), name="Operating cost proxy",
                                  mode="lines+markers", line={"color": BLUE, "width": 2}))
    cost_fig.add_trace(go.Scatter(x=df.Hour, y=df.CO2_Proxy_t.cumsum(), name="CO₂ proxy (t)",
                                  mode="lines+markers", line={"color": GREEN, "width": 2}, yaxis="y2"))
    cost_fig.update_layout(yaxis2={"title": "CO₂ proxy (t)", "overlaying": "y", "side": "right",
                                   "showgrid": False})

    results = df.round(3).to_dict("records")
    columns = [{"name": c.replace("_", " "), "id": c} for c in df.columns]
    return (
        supply_fig,
        kpis,
        mix_fig,
        balance_fig,
        battery_fig,
        twin_3d_fig,
        sim.logs[:100],
        sim.hour >= 24,
        forecast_fig,
        research_kpis,
        results,
        columns,
        energy_fig,
        cost_fig,
    )


@app.callback(
    Output("benchmark-graph", "figure"), Output("benchmark-table", "data"),
    Output("benchmark-table", "columns"), Output("benchmark-kpis", "children"),
    Input("benchmark-button", "n_clicks"), prevent_initial_call=True,
)
def update_benchmark(n_clicks):
    comparison = run_benchmark()
    state["benchmark"] = comparison.copy()
    fig = base_figure("Strategy comparison: unmet energy and renewable share", "Strategy", "Value")
    fig.add_trace(go.Bar(x=comparison.Strategy, y=comparison["Unmet energy (MWh)"],
                         name="Unmet energy (MWh)", marker_color=RED))
    fig.add_trace(go.Bar(x=comparison.Strategy, y=comparison["Renewable share (%)"],
                         name="Renewable share (%)", marker_color=TEAL, yaxis="y2"))
    fig.update_layout(barmode="group", yaxis2={"title": "Renewable share (%)", "overlaying": "y",
                                               "side": "right", "showgrid": False})
    best_unmet = comparison.loc[comparison["Unmet energy (MWh)"].idxmin(), "Strategy"]
    best_renewable = comparison.loc[comparison["Renewable share (%)"].idxmax(), "Strategy"]
    cards = dbc.Row([
        dbc.Col(metric_card("Lowest unmet energy", best_unmet, "Best result for this seed", GREEN), md=6),
        dbc.Col(metric_card("Highest renewable share", best_renewable, "Best result for this seed", TEAL), md=6),
    ], className="g-3")
    return fig, comparison.round(3).to_dict("records"), [{"name": c, "id": c} for c in comparison.columns], cards


@app.callback(
    Output("download-results", "data"), Input("export-button", "n_clicks"),
    prevent_initial_call=True,
)
def export_results(n_clicks):
    df = state.get("last_results")
    if df is None or df.empty:
        return no_update
    return dcc.send_data_frame(df.to_csv, "ioe5_grid_simulation_results.csv", index=False)


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
