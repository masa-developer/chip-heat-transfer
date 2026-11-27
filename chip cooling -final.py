# -*- coding: utf-8 -*-
"""
Created on Wed Oct  8 09:21:38 2025

@author: VK
"""
# chip cooling final
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ------------------------------
# User inputs (geometry & materials)
# ------------------------------
# Chip
chip_w = 0.020            # m (20 mm)
chip_l = 0.020            # m (20 mm)
A_chip = chip_w * chip_l  # m^2

# Base & fins
t_base = 0.003            # m (3 mm)
fin_L = 0.015             # m (15 mm) - fin length outward from base surface
fin_t = 0.0002            # m (0.2 mm) - fin thickness
N_fins = 11               # number of fins
fin_span = chip_l         # m (fin span into page = chip length)

k_al = 180.0              # W/m-K (aluminium)

# Thermal contact (glue) area-specific resistance
Rpp_glue = 2e-6           # m^2 K / W

# Operating / convection (default)
h_default = 100.0         # W/m^2-K for Study A
Tin_list_C = np.array([0, 10, 20, 30, 40])  # °C

# Study B: vary h at fixed Tin = 20 °C
h_list = np.array([25.0, 50.0, 75.0, 100.0])
Tin_fixed_C = 20.0

# Air properties (approx at ~20 °C)
rho_air = 1.204           # kg/m^3
nu_air = 15.11e-6         # m^2/s
k_air = 0.0257            # W/m-K
cp_air = 1005.0           # J/kg-K
Pr_air = cp_air * nu_air / k_air

# Chip temperature limit
T_chip_max_C = 85.0
T_chip_max_K = T_chip_max_C + 273.15

# tiny to avoid divide by zero
eps = 1e-30

# ------------------------------
# Derived geometry
# ------------------------------
# clear spacing between fins
if N_fins > 1:
    s = (chip_w - N_fins * fin_t) / (N_fins - 1)
else:
    s = chip_w
if s <= 0:
    raise ValueError("Fin spacing <= 0; reduce N_fins or fin_thickness.")

# geometric fin areas (per fin: two sides + tip)
A_fin_sides_per = 2.0 * fin_L * fin_span      # both sides
A_fin_tip_per = fin_t * fin_span
A_fin_geo_per = A_fin_sides_per + A_fin_tip_per
A_fins_geo_total = N_fins * A_fin_geo_per

# base area exposed between fins
A_base_exposed = max(0.0, (N_fins - 1) * s * fin_span)
# If you prefer to include entire chip top area, adjust accordingly.
# Here we treat base exposed as the area between fins; chip contact area is separate.

# ------------------------------
# Functions
# ------------------------------
def fin_efficiency(h, k=k_al, t=fin_t, L=fin_L, H=fin_span):
    """
    Straight rectangular fin (both sides convecting), adiabatic tip approx:
    m = sqrt(2*h/(k*t)); eta = tanh(mL)/(mL)
    """
    m = np.sqrt(2.0 * h / (k * t) + eps)
    denom = m * L + eps
    eta = np.tanh(denom) / denom
    return float(eta)

def effective_conv_area(h):
    """
    Compute effective convective area: A_base_exposed + eta * A_fins_geo_total
    """
    eta = fin_efficiency(h)
    A_fin_eff_total = eta * A_fins_geo_total
    A_total = A_base_exposed + A_fin_eff_total
    return float(A_total), float(eta), float(A_fin_eff_total)

def resistances(h):
    """
    Return dictionary with R_contact (under chip), R_base (1D), R_conv and R_total,
    and areas / fin efficiency.
    R_contact uses area = A_chip (chip footprint).
    """
    A_total, eta, A_fin_eff = effective_conv_area(h)
    R_conv = 1.0 / (h * A_total + eps)
    R_base = t_base / (k_al * A_chip + eps)  # 1D vertical conduction under chip footprint
    R_contact = Rpp_glue / (A_chip + eps)    # contact area-specific converted to K/W
    R_total = R_contact + R_base + R_conv
    return {
        'R_total': float(R_total),
        'R_contact': float(R_contact),
        'R_base': float(R_base),
        'R_conv': float(R_conv),
        'A_total': float(A_total),
        'eta_fin': float(eta),
        'A_fin_eff_total': float(A_fin_eff)
    }

def estimate_u_mdot_from_h(h):
    """
    Estimate mean velocity between fins and mass flow using inversion of Nu correlation.
    Channel hydraulic diameter approx Dh = 2*s for parallel-plate.
    Use Nu = 0.023 Re^0.8 Pr^0.4 (Dittus-like) to estimate Re, then u = Re*nu/Dh.
    Flow cross-sectional area between fins = (N_fins-1) * s * fin_span.
    Return u (m/s), mdot (kg/s), A_flow (m^2)
    """
    Dh = max(1e-6, 2.0 * s)
    Nu_target = h * Dh / (k_air + eps)
    # guard
    if Nu_target <= 0:
        Re_est = 1.0
    else:
        Re_est = (Nu_target / (0.023 * (Pr_air**0.4) + eps)) ** (1.0 / 0.8)
    u = Re_est * nu_air / (Dh + eps)
    A_flow = max(1e-12, (N_fins - 1) * s * fin_span)
    mdot = rho_air * u * A_flow
    return float(u), float(mdot), float(A_flow)

def compute_Qmax_and_outlet(Tin_C, h):
    """
    Compute Q_max (W) such that chip temp <= 85 C, and the outlet air temp (C),
    estimated u between fins (m/s) and mdot (kg/s).
    """
    R = resistances(h)
    TinK = Tin_C + 273.15
    Qmax = (T_chip_max_K - TinK) / (R['R_total'] + eps)   # W
    u, mdot, A_flow = estimate_u_mdot_from_h(h)
    mdot = max(mdot, 1e-12)
    ToutK = TinK + Qmax / (mdot * cp_air + eps)
    return {
        'Q_max_W': float(Qmax),
        'T_out_C': float(ToutK - 273.15),
        'u_between_fins_m_s': float(u),
        'mdot_kg_s': float(mdot),
        'A_flow_m2': float(A_flow),
        'A_total_conv_m2': float(R['A_total']),
        'fin_efficiency': float(R['eta_fin']),
        'R_total': float(R['R_total']),
        'R_components': R
    }

# ------------------------------
# Study A: vary inlet air temperature (h fixed = 100)
# ------------------------------
results_A = []
for Tin in Tin_list_C:
    res = compute_Qmax_and_outlet(Tin, h_default)
    row = {
        'T_in_C': Tin,
        'Q_max_W': res['Q_max_W'],
        'T_out_C': res['T_out_C'],
        'u_m_s': res['u_between_fins_m_s'],
        'mdot_kg_s': res['mdot_kg_s'],
        'A_total_conv_m2': res['A_total_conv_m2'],
        'fin_eff': res['fin_efficiency'],
        'R_total': res['R_total']
    }
    results_A.append(row)
dfA = pd.DataFrame(results_A)

# ------------------------------
# Study B: vary h at Tin=20 C
# ------------------------------
results_B = []
for hh in h_list:
    res = compute_Qmax_and_outlet(Tin_fixed_C, hh)
    row = {
        'h_W_m2K': hh,
        'Q_max_W': res['Q_max_W'],
        'T_out_C': res['T_out_C'],
        'u_m_s': res['u_between_fins_m_s'],
        'mdot_kg_s': res['mdot_kg_s'],
        'A_total_conv_m2': res['A_total_conv_m2'],
        'fin_eff': res['fin_efficiency'],
        'R_total': res['R_total']
    }
    results_B.append(row)
dfB = pd.DataFrame(results_B)

# ------------------------------
# Table: fin efficiency vs h (include also h_default)
# ------------------------------
h_table = np.unique(np.concatenate((h_list, [h_default])))
fin_eff_table = [(hh, fin_efficiency(hh)) for hh in h_table]
df_fin_eff = pd.DataFrame(fin_eff_table, columns=['h_W_m2K', 'fin_efficiency'])

# ------------------------------
# Print results tables (clear)
# ------------------------------
pd.set_option('display.float_format', '{:,.2f}'.format)
print("\n=== Study A: Q_max vs inlet air temperature (h = {:.0f} W/m²K) ===".format(h_default))
print(dfA[['T_in_C','Q_max_W','T_out_C','u_m_s','mdot_kg_s','A_total_conv_m2','fin_eff','R_total']].to_string(index=False))

print("\n=== Study B: Q_max vs heat transfer coefficient (Tin = {:.0f} °C) ===".format(Tin_fixed_C))
print(dfB[['h_W_m2K','Q_max_W','T_out_C','u_m_s','mdot_kg_s','A_total_conv_m2','fin_eff','R_total']].to_string(index=False))

print("\n=== Fin efficiency vs h ===")
print(df_fin_eff.to_string(index=False))

# ------------------------------
# Plots
# ------------------------------
plt.figure(figsize=(8,5))
plt.plot(dfA['T_in_C'], dfA['Q_max_W'], marker='o', lw=2)
for i,row in dfA.iterrows():
    plt.annotate(f"{row['Q_max_W']:.0f} W", (row['T_in_C'], row['Q_max_W']), textcoords="offset points", xytext=(0,6), ha='center', fontsize=8)
plt.xlabel("Cooling air inlet temperature (°C)")
plt.ylabel("Q_max (W)")
plt.title("Study A: Maximum chip power vs inlet air temperature (h = 100 W/m²K)")
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,5))
plt.plot(dfB['h_W_m2K'], dfB['Q_max_W'], marker='s', lw=2)
for i,row in dfB.iterrows():
    plt.annotate(f"{row['Q_max_W']:.0f} W", (row['h_W_m2K'], row['Q_max_W']), textcoords="offset points", xytext=(0,6), ha='center', fontsize=8)
plt.xlabel("Heat transfer coefficient h (W/m²K)")
plt.ylabel("Q_max (W)")
plt.title("Study B: Maximum chip power vs heat transfer coefficient (Tin = 20 °C)")
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,4))
plt.plot(df_fin_eff['h_W_m2K'], df_fin_eff['fin_efficiency'], marker='d')
plt.xlabel("h (W/m²K)")
plt.ylabel("Fin efficiency (-)")
plt.title("Fin efficiency vs convection coefficient h")
plt.grid(True)
plt.tight_layout()
plt.show()

# ------------------------------
# Simple 2D schematic sketch (matplotlib)
# ------------------------------
def draw_schematic():
    fig, ax = plt.subplots(figsize=(8,4))
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
    ax.set_title("Schematic: Chip on glued base with rectangular fins (not to scale)")

    # base
    bx, by, bw, bh = 0.12, 0.46, 0.76, 0.12
    ax.add_patch(plt.Rectangle((bx,by), bw, bh, facecolor='#bfe0ff', edgecolor='k'))
    ax.text(bx + bw/2, by + bh/2, "Aluminium base\n3 mm", ha='center', va='center', fontsize=9)

    # chip on top center
    cw = bw * 0.25; ch = bh * 0.7
    cx = bx + (bw-cw)/2; cy = by + bh
    ax.add_patch(plt.Rectangle((cx, cy), cw, ch, facecolor='#ffd7b0', edgecolor='k'))
    ax.text(cx + cw/2, cy + ch/2, "Chip\n20×20 mm\nTmax=85°C", ha='center', va='center', fontsize=9)

    # glue
    ax.add_patch(plt.Rectangle((cx, cy-0.01), cw, 0.01, facecolor='#fff0cc', edgecolor='k'))
    ax.text(cx + cw/2, cy-0.014, "Glue R''=2e-6 m²K/W", ha='center', va='top', fontsize=8)

    # fins under base (draw N_fins thin rectangles)
    fin_zone_x = bx + 0.05*bw
    fin_zone_w = 0.90*bw
    for i in range(N_fins):
        x_i = fin_zone_x + i * (fin_zone_w / N_fins)
        fin_w_plot = 0.006
        ax.add_patch(plt.Rectangle((x_i, by - 0.20), fin_w_plot, 0.20, facecolor='#d0d0d0', edgecolor='k'))
    ax.text(bx + bw/2, by - 0.24, f"{N_fins} fins: L={fin_L*1000:.0f} mm, t={fin_t*1000:.1f} mm", ha='center', va='top', fontsize=9)
    ax.annotate("Air flow (between fins)\nh = 25–100 W/m²K", xy=(0.95, by-0.10), xytext=(0.95, by-0.10),
                arrowprops=dict(arrowstyle="->"), fontsize=9, ha='left')

    plt.show()

draw_schematic()

# ------------------------------
# Save tables to CSV (optional)
# ------------------------------
# dfA.to_csv("studyA_Qmax_vs_Tin.csv", index=False)
# dfB.to_csv("studyB_Qmax_vs_h.csv", index=False)
# df_fin_eff.to_csv("fin_eff_vs_h.csv", index=False)
