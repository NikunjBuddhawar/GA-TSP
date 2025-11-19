import streamlit as st
import numpy as np
import random
import matplotlib.pyplot as plt
import io
import pandas as pd

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors

# -------------------------------------------------------
# Initialize session state
# -------------------------------------------------------
if "ga_ran" not in st.session_state:
    st.session_state.ga_ran = False

# -------------------------------------------------------
# GA FUNCTIONS
# -------------------------------------------------------

def calculate_total_distance(route, coords):
    distance = 0.0
    for i in range(len(route)):
        city_a = coords[route[i]]
        city_b = coords[route[(i + 1) % len(route)]]
        distance += np.linalg.norm(city_a - city_b)
    return distance

def tournament_selection(population, coords, k=3):
    selected = random.sample(population, k)
    selected.sort(key=lambda r: calculate_total_distance(r, coords))
    return selected[0]

def order_crossover(parent1, parent2):
    size = len(parent1)
    start, end = sorted(random.sample(range(size), 2))
    child = [-1] * size
    child[start:end] = parent1[start:end]

    idx = 0
    for i in range(size):
        if child[i] == -1:
            while parent2[idx] in child:
                idx += 1
            child[i] = parent2[idx]

    return child

def mutate(route, mutation_rate=0.05):  # fixed 5%
    route = route.copy()
    if random.random() < mutation_rate:
        a, b = random.sample(range(len(route)), 2)
        route[a], route[b] = route[b], route[a]
    return route

def run_ga(coords, population_size, generations):
    n = len(coords)
    population = [random.sample(range(n), n) for _ in range(population_size)]
    best_route = None
    best_distance = float("inf")
    history = []

    for _ in range(generations):
        new_pop = []
        for _ in range(population_size):
            p1 = tournament_selection(population, coords)
            p2 = tournament_selection(population, coords)
            child = order_crossover(p1, p2)
            child = mutate(child)
            new_pop.append(child)

        population = new_pop

        for r in population:
            dist = calculate_total_distance(r, coords)
            if dist < best_distance:
                best_distance = dist
                best_route = r

        history.append(best_distance)

    return best_route, best_distance, history


# -------------------------------------------------------
# STREAMLIT UI
# -------------------------------------------------------

st.set_page_config(page_title="GA for TSP", layout="wide")
st.title("Genetic Algorithm — Travelling Salesman Problem")
st.write("The Travelling Salesman Problem (TSP) aims to find the shortest route that visits all cities exactly once and then returns back to the initial state.")
st.write("The mutation rate is fixed at **5%** to balance exploration and stability.")

# Sidebar controls
st.sidebar.header("Algorithm input parameters")
num_cities = st.sidebar.slider("Number of Cities", 5, 50, 20)
population_size = st.sidebar.slider("Population Size", 10, 300, 100)
generations = st.sidebar.slider("Generations", 10, 500, 200)

# Reproducibility controls
use_fixed_seed = st.sidebar.checkbox("Fixed Seed", value=False, help="The Coordinates do not change on each run when enabled")
seed = st.sidebar.number_input("Seed value", 0, 10_000, 42, help="Only used if 'Fixed Seed' is checked.")

run_button = st.sidebar.button("Run GA", key="run_ga")
export_pdf_btn = st.sidebar.button("Export Report (PDF)", key="export_btn")

# -------------------------------------------------------
# RUN GA
# -------------------------------------------------------
if run_button:
    # Completely wipe previous GA results so no old coords are reused
    reset_keys = ["coords", "best_route", "best_distance", "history", "fig", "fig2"]
    for key in reset_keys:
        if key in st.session_state:
            del st.session_state[key]

    st.session_state.ga_ran = False


# Now run GA fresh
if run_button:

    # Conditionally seed for reproducibility; otherwise let RNG use entropy
    if use_fixed_seed:
        random.seed(seed)
        np.random.seed(seed)
    else:
        random.seed()          # system time / OS entropy
        np.random.seed(None)   # use unpredictable seed

    # Generate NEW random coordinates every time
    coords = np.random.rand(num_cities, 2) * 100

    best_route, best_distance, history = run_ga(coords, population_size, generations)

    # Save to session state
    st.session_state.ga_ran = True
    st.session_state.coords = coords
    st.session_state.best_route = best_route
    st.session_state.best_distance = best_distance
    st.session_state.history = history

# -------------------------------------------------------
# SHOW RESULTS
# -------------------------------------------------------

if st.session_state.ga_ran:

    coords = st.session_state.coords
    best_route = st.session_state.best_route
    best_distance = st.session_state.best_distance
    history = st.session_state.history

    st.subheader("Best Route Found")

    # ================= Route Plot =====================
    fig, ax = plt.subplots()
    ordered_coords = coords[best_route + [best_route[0]]]
    ax.plot(ordered_coords[:, 0], ordered_coords[:, 1], marker='o')
    for idx, (x, y) in enumerate(coords):
        ax.text(x, y, str(idx), fontsize=9, ha='center')
    ax.set_title("Best Route")
    st.pyplot(fig)
    st.session_state.fig = fig

    # Distance metric
    st.metric("Shortest Distance", f"{best_distance:.3f}")

    # ================= Fitness Curve =====================
    st.subheader("Distance Over Generations")
    fig2, ax2 = plt.subplots()
    ax2.plot(history)
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Best Distance")
    st.pyplot(fig2)
    st.session_state.fig2 = fig2

    # ================= Centered Table in App =====================
    st.subheader("City Coordinates That were used")

    # Build a clean table with explicit columns so header shows City, X, Y in one row
    df_coords = pd.DataFrame({
        "City": list(range(len(coords))),
        "X": coords[:, 0],
        "Y": coords[:, 1]
    })

    centered_html = df_coords.to_html(classes="centered-table", float_format="%.3f", index=False)

    st.markdown("""
    <style>
    .centered-table {
        margin-left: auto;
        margin-right: auto;
        text-align: center;
    }
    .centered-table th {
        text-align: center !important;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown(centered_html, unsafe_allow_html=True)


# -------------------------------------------------------
# EXPORT PDF
# -------------------------------------------------------

if export_pdf_btn:

    if not st.session_state.ga_ran:
        st.sidebar.warning("⚠ Run GA first before exporting!")
    else:
        coords = st.session_state.coords
        best_route = st.session_state.best_route
        best_distance = st.session_state.best_distance
        fig = st.session_state.fig
        fig2 = st.session_state.fig2

        # Save route plot
        route_buf = io.BytesIO()
        fig.savefig(route_buf, format="png", dpi=150, bbox_inches='tight')
        route_buf.seek(0)

        # Save fitness curve
        fitness_buf = io.BytesIO()
        fig2.savefig(fitness_buf, format="png", dpi=150, bbox_inches='tight')
        fitness_buf.seek(0)

        # Build PDF
        pdf_buffer = io.BytesIO()
        doc = SimpleDocTemplate(pdf_buffer, pagesize=A4)
        styles = getSampleStyleSheet()
        story = []

        # ---------- Title ----------
        story.append(Paragraph("<b>Genetic Algorithm — TSP Report</b>", styles["Title"]))
        story.append(Spacer(1, 12))

        story.append(Paragraph(f"<b>Shortest Distance:</b> {best_distance:.3f}", styles["Normal"]))
        story.append(Spacer(1, 8))

        best_path_str = " → ".join(map(str, best_route + [best_route[0]]))
        story.append(Paragraph(f"<b>Best Path:</b> {best_path_str}", styles["Normal"]))
        story.append(Spacer(1, 12))

        # ---------- City Coordinates Table ----------
        story.append(Paragraph("<b>City Coordinates:</b>", styles["Heading2"]))
        story.append(Spacer(1, 6))

        table_data = [["City", "X", "Y"]]
        for idx, (x, y) in enumerate(coords):
            table_data.append([str(idx), f"{x:.3f}", f"{y:.3f}"])

        table = Table(table_data, colWidths=[50, 120, 120])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 0.25, colors.grey),
        ]))
        story.append(table)
        story.append(Spacer(1, 12))

        # ---------- Plots ----------
        story.append(Paragraph("<b>Best Route Plot:</b>", styles["Heading2"]))
        story.append(Image(route_buf, width=400, height=300))
        story.append(Spacer(1, 12))

        story.append(Paragraph("<b>Fitness Curve:</b>", styles["Heading2"]))
        story.append(Image(fitness_buf, width=400, height=300))
        story.append(Spacer(1, 12))

        # Build PDF
        doc.build(story)
        pdf_buffer.seek(0)

        st.sidebar.download_button(
            label="Download GA-TSP Report (PDF)",
            data=pdf_buffer.getvalue(),
            file_name="GA_TSP_Report.pdf",
            mime="application/pdf"
        )
