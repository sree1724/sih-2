from fastapi import Request, Query
from fastapi.templating import Jinja2Templates
import sqlite3
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

DB_PATH = "bank.db"
templates = Jinja2Templates(directory="templates")


def get_transactions(user_id: int):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        """
        SELECT t.*, u.name as receiver_name
        FROM transactions t
        LEFT JOIN users u ON t.receiver_id = u.id
        WHERE t.sender_id=? OR t.receiver_id=?
        """,
        conn, params=(user_id, user_id)
    )
    conn.close()

    if not df.empty:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['month'] = df['timestamp'].dt.to_period('M').astype(str)
        df['week'] = df['timestamp'].dt.strftime("%Y-W%U")
        df['year'] = df['timestamp'].dt.year.astype(str)
        df['category'] = "Other"
        df['receiver_name'] = df['receiver_name'].fillna("Unknown")
    return df


def create_animated_pie(df, user_id, group_key):
    outgoing = df[df['sender_id'] == user_id]
    if outgoing.empty:
        return "<div style='color:#aaa;text-align:center;'>No outgoing transactions.</div>"

    periods = sorted(outgoing[group_key].unique())
    frames = []
    for p in periods:
        df_period = outgoing[outgoing[group_key] == p].groupby('receiver_name')['amount'].sum().reset_index()
        frames.append(go.Frame(
            data=[go.Pie(
                labels=df_period['receiver_name'],
                values=df_period['amount'],
                hole=0.4,
                pull=[0.05]*len(df_period),
                marker=dict(colors=px.colors.diverging.RdYlGn[:len(df_period)])
            )],
            name=str(p)
        ))

    # Initial data
    first_period = periods[0]
    df_first = outgoing[outgoing[group_key] == first_period].groupby('receiver_name')['amount'].sum().reset_index()
    fig = go.Figure(
        data=[go.Pie(
            labels=df_first['receiver_name'],
            values=df_first['amount'],
            hole=0.4,
            pull=[0.05]*len(df_first),
            marker=dict(colors=px.colors.diverging.RdYlGn[:len(df_first)])
        )],
        frames=frames
    )

    fig.update_layout(
        title_text="Top 5 Recipients Over Time",
        paper_bgcolor="white",
        plot_bgcolor="white",
        updatemenus=[dict(
            type="buttons",
            buttons=[
                dict(label="Play",
                     method="animate",
                     args=[None, {"frame": {"duration": 1000, "redraw": True}, "fromcurrent": True}]),
                dict(label="Pause",
                     method="animate",
                     args=[[None], {"frame": {"duration": 0, "redraw": False},
                                    "mode": "immediate",
                                    "transition": {"duration": 0}}])
            ]
        )]
    )

    fig.update_traces(textinfo="percent+label")
    fig.update_layout(margin=dict(t=50, b=50, l=50, r=50), width=500, height=500)
    return pio.to_html(fig, full_html=False)


def analytical_page(
    request: Request,
    user_id: int,
    selected_month: str = Query(None),
    period: str = Query("month")
):
    df = get_transactions(user_id)

    # ---------- Build month list ----------
    if not df.empty:
        full_range = pd.period_range(df['timestamp'].min(), df['timestamp'].max(), freq='M')
        all_months = [p.strftime('%Y-%m') for p in full_range]
    else:
        all_months = [pd.Timestamp.now().strftime('%Y-%m')]

    # Filter by selected month
    if selected_month and selected_month != "all":
        df_filtered = df[df['month'] == selected_month] if not df.empty else pd.DataFrame(columns=df.columns)
    else:
        df_filtered = df.copy()

    # ---------- Summary Metrics ----------
    outgoing = df_filtered[df_filtered['sender_id'] == user_id]
    total_sent = outgoing['amount'].sum() if not outgoing.empty else 0
    total_received = df_filtered[df_filtered['receiver_id'] == user_id]['amount'].sum() if not df_filtered.empty else 0
    avg_tx = df_filtered['amount'].mean() if not df_filtered.empty else 0
    net_balance = total_received - total_sent
    largest_tx = df_filtered['amount'].max() if not df_filtered.empty else 0
    tx_count = len(df_filtered)

    # ---------- Group key ----------
    if period == "month":
        group_key = "month"
        x_label = "Month"
    elif period == "week":
        group_key = "week"
        x_label = "Week"
    elif period == "year":
        group_key = "year"
        x_label = "Year"
    else:
        group_key = "month"
        x_label = "Month"

    # ---------- Earned vs Spent + Net Balance Line Chart ----------
    if not df_filtered.empty:
        sent_group = df_filtered[df_filtered['sender_id'] == user_id].groupby(group_key)['amount'].sum()
        recv_group = df_filtered[df_filtered['receiver_id'] == user_id].groupby(group_key)['amount'].sum()
        compare_df = pd.DataFrame({x_label: sorted(set(sent_group.index) | set(recv_group.index))})
        compare_df['Spent'] = compare_df[x_label].map(sent_group).fillna(0)
        compare_df['Earned'] = compare_df[x_label].map(recv_group).fillna(0)
        compare_df['Net Balance'] = compare_df['Earned'] - compare_df['Spent']

        line_fig = px.line(
            compare_df,
            x=x_label,
            y=['Earned','Spent','Net Balance'],
            markers=True,
            title=f"Earned vs Spent & Net Balance ({x_label})",
            labels={x_label: x_label, "value": "Amount (₹)", "variable": "Type"},
            template="plotly_white",
            color_discrete_map={"Earned":"#00E676","Spent":"#FF3D00","Net Balance":"#33C3FF"}
        )
        line_fig.update_traces(line=dict(width=3), marker=dict(size=8), textposition="top center", texttemplate='%{y:.2f}')
        line_fig.update_layout(width=1190, height=450, margin=dict(l=40,r=50,t=50,b=50))
        line_html = pio.to_html(line_fig, full_html=False)
    else:
        line_html = "<div style='color:#aaa;text-align:center;'>No transactions to display.</div>"

    # ---------- Animated Pie Chart ----------
    pie_html = create_animated_pie(df_filtered, user_id, group_key)

    # ---------- Category Chart ----------
    if not df_filtered.empty:
        cat_group = df_filtered.groupby('category')['amount'].sum().reset_index()
        cat_fig = px.pie(
            cat_group,
            names='category',
            values='amount',
            title="Spending by Category",
            color_discrete_sequence=px.colors.sequential.Viridis,
            template="plotly_white",
            hole=0.4
        )
        cat_fig.update_traces(textinfo='percent+label', pull=[0.05]*len(cat_group))
        cat_fig.update_layout(width=600, height=450, margin=dict(l=50,r=50,t=50,b=50))
        cat_html = pio.to_html(cat_fig, full_html=False)
    else:
        cat_html = "<div style='color:#aaa;text-align:center;'>No data available.</div>"

    # ---------- Top 5 Recipients Table ----------
    if not outgoing.empty:
        top_recipients_df = outgoing.groupby('receiver_name')['amount'].agg(['sum','count']).reset_index()
        top_recipients_df['avg'] = (top_recipients_df['sum'] / top_recipients_df['count']).round(2)
        top_recipients = top_recipients_df.sort_values('sum', ascending=False).head(5).to_dict('records')
    else:
        top_recipients = []

    return templates.TemplateResponse("analytics.html", {
        "request": request,
        "line_chart": line_html,
        "pie_chart": pie_html,
        "category_chart": cat_html,
        "total_sent": total_sent,
        "total_received": total_received,
        "avg_tx": round(avg_tx,2),
        "net_balance": net_balance,
        "largest_tx": largest_tx,
        "tx_count": tx_count,
        "top_recipients": top_recipients,
        "user_id": user_id,
        "month_options": all_months,
        "selected_month": selected_month or "all",
        "period": period
    })
