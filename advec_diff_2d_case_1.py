import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

# ==========================================
# Configuration
# ==========================================

SR_EXPRESSION = "((((x3 + x0) + (x3 + x3)) * sech(x2)) + (-0.13542566779556442 * (~(x3) + (x1 + 7.994536))))".replace("~","-")  # Insert your SR expression here

x_min, x_max = 0, 2
y_min, y_max = -1, 1
t_min, t_max = 0, 20

Nx, Ny = 200, 200
Nt = 300
fps = 25

output_file = "case1_sr_solution.mp4"

# ==========================================
# Parse symbolic regression expression
# ==========================================

x0, x1, x2, x3 = sp.symbols("x0 x1 x2 x3")

expr = sp.sympify(SR_EXPRESSION.replace("^", "**"))

F = sp.lambdify((x0, x1, x2, x3), expr, modules="numpy")

# ==========================================
# Spatial and temporal grids
# ==========================================

x = np.linspace(x_min, x_max, Nx)
y = np.linspace(y_min, y_max, Ny)
times = np.linspace(t_min, t_max, Nt)

X, Y = np.meshgrid(x, y)

X0 = np.sin(np.pi * X)
X1 = np.cos(np.pi * Y)
X3 = np.cos(np.pi * X)

# ==========================================
# Initial condition
# ==========================================

I = (1 / 0.08) * np.exp(
    -(2 / np.pi**2) * (1 + np.cos(np.pi * X))
    -(2 / np.pi**2) * (1 - np.cos(np.pi * Y))
)

# ==========================================
# Full hard-constrained SR solution
# ==========================================

def T(t):
    if t == 0:
        return I.copy()

    with np.errstate(all="ignore"):
        return I + t * F(X0, X1, t, X3)

# ==========================================
# Animation
# ==========================================

fig, ax = plt.subplots(figsize=(8, 7))

im = ax.imshow(
    T(0),
    extent=[x_min, x_max, y_min, y_max],
    origin="lower",
    cmap="inferno",
    vmin=0,
    vmax=I.max(),
    aspect="equal",
    interpolation="bilinear",
)

fig.colorbar(im, ax=ax, label=r"$T(x,y,t)$")

ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$y$")

title = ax.set_title(r"$T(x,y,t),\quad t=0$")

def update(frame):
    t = times[frame]
    print(
        f"t = {t:.3f}, "
        f"min = {np.nanmin(T(t)):.6f}, "
        f"max = {np.nanmax(T(t)):.6f}, "
        f"mean = {np.nanmean(T(t)):.6f}"
    )
    im.set_data(T(t))
    title.set_text(
        rf"Case 1: SR solution, $t={t:.3f}$"
    )
    return im, title

ani = FuncAnimation(
    fig,
    update,
    frames=Nt,
    interval=1000 / fps,
    blit=True,
)

plt.tight_layout()

ani.save(
    output_file,
    writer=FFMpegWriter(fps=fps),
    dpi=150,
)

print(f"Saved movie to {output_file}")
