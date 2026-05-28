import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ============================================================
# FDTD 2D TEz : Ez, Hx, Hy
# Version : titane rugueux avec axes en micromètres
# Correction principale :
# - l'ancienne "PML" amortissait surtout Ez via sigma_total ;
# - ici on ajoute une couche absorbante numérique qui amortit Ez, Hx et Hy,
#   avec une absorption renforcée à droite pour supprimer la réflexion visible.
# ============================================================

eps0 = 8.854187817e-12
mu0 = 4 * np.pi * 1e-7
c0 = 1 / np.sqrt(eps0 * mu0)

Nx, Ny = 420, 260
dx = dy = 25e-9
dt = 0.45 * dx / c0

total_frames = 1800

# Couche absorbante
pml_thickness = 70          # plus épais que 50 pour mieux absorber à droite
pml_order = 4
pml_strength = 18.0         # absorption générale
left_pml_factor = 4.0       # absorption renforcée côté gauche pour supprimer la réflexion
right_pml_factor = 2.8      # absorption renforcée côté droit

lambda0 = 1e-6
f0 = c0 / lambda0
omega0 = 2 * np.pi * f0

pulse_duration = 100
pulse_spacing = 360
pulse_amplitude = 10.0
tau = 18 * dt

epsilon_ti = 1.0
mu_ti = 1.0001
rho_ti = 0.55e-6
sigma_ti = 1 / rho_ti

delta_ti = np.sqrt(2 / (omega0 * mu0 * mu_ti * sigma_ti))
visible_delta_cells = max(3, int(np.ceil(delta_ti / dx)))

Ez = np.zeros((Nx, Ny))
Hx = np.zeros((Nx, Ny))
Hy = np.zeros((Nx, Ny))

absorbed_energy = np.zeros((Nx, Ny))
transmitted_field = np.zeros((Nx, Ny))

# Titane rugueux : interface avant variable selon y
# Unités : dx = dy = 25 nm. La rugosité est volontairement augmentée.
ti_start = 175
ti_thickness = 1e-6
ti_width = int(round(ti_thickness / dx))

roughness_rms = 12          # amplitude aléatoire typique en cellules, soit 300 nm
roughness_peak = 18         # amplitude sinusoidale en cellules, soit 450 nm
roughness_smooth_passes = 9 # lissage pour obtenir une surface rugueuse mais continue
roughness_seed = 7          # reproductible

metal_mask = np.zeros((Nx, Ny), dtype=bool)
skin_mask = np.zeros((Nx, Ny), dtype=bool)
front_profile = np.zeros(Ny, dtype=int)
back_profile = np.zeros(Ny, dtype=int)

rng = np.random.default_rng(roughness_seed)
y_idx = np.arange(Ny)
random_part = rng.normal(0.0, roughness_rms, Ny)
for _ in range(roughness_smooth_passes):
    random_part = 0.25 * np.roll(random_part, 1) + 0.50 * random_part + 0.25 * np.roll(random_part, -1)

sin_part = (
    roughness_peak * np.sin(2 * np.pi * y_idx / 58.0)
    + 0.55 * roughness_peak * np.sin(2 * np.pi * y_idx / 23.0 + 1.1)
)
roughness_cells = np.rint(random_part + sin_part).astype(int)

# On garde le titane loin de la source et des PML.
front_profile[:] = np.clip(ti_start + roughness_cells, pml_thickness + 35, Nx - pml_thickness - ti_width - 8)

# Rugosité plus faible sur la face arrière pour éviter une épaisseur négative ou trop irrégulière.
back_roughness = np.rint(0.35 * random_part).astype(int)
back_profile[:] = np.clip(front_profile + ti_width + back_roughness, front_profile + 8, Nx - pml_thickness - 4)

for j in range(Ny):
    metal_mask[front_profile[j]:back_profile[j], j] = True

initial_metal_cells = np.count_nonzero(metal_mask)

epsilon_r = np.ones((Nx, Ny))
mu_r = np.ones((Nx, Ny))
sigma_e = np.zeros((Nx, Ny))

def rebuild_materials():
    epsilon_r[:, :] = 1.0
    mu_r[:, :] = 1.0
    sigma_e[:, :] = 0.0

    epsilon_r[metal_mask] = epsilon_ti
    mu_r[metal_mask] = mu_ti
    sigma_e[metal_mask] = sigma_ti

def rebuild_skin_mask():
    skin_mask[:, :] = False
    for j in range(Ny):
        idx = np.where(metal_mask[:, j])[0]
        if idx.size == 0:
            continue
        front = idx[0]
        back = idx[-1]
        skin_mask[front:min(front + visible_delta_cells, back + 1), j] = True

def make_absorbing_masks():
    """
    Masques multiplicatifs appliqués aux champs après chaque pas de temps.
    Ils amortissent aussi les champs Hx et Hy, ce qui réduit fortement
    la réflexion artificielle au bord droit.
    """
    damp_e = np.ones((Nx, Ny))
    damp_hx = np.ones((Nx, Ny))
    damp_hy = np.ones((Nx, Ny))

    # profils 1D
    sx = np.zeros(Nx)
    sy = np.zeros(Ny)

    for i in range(pml_thickness):
        d = (pml_thickness - i) / pml_thickness
        base = d ** pml_order

        # gauche renforcée
        sx[i] = max(sx[i], pml_strength * left_pml_factor * base)

        # droite renforcée
        sx[Nx - 1 - i] = max(sx[Nx - 1 - i], pml_strength * right_pml_factor * base)

        # bas / haut
        sy[i] = max(sy[i], pml_strength * base)
        sy[Ny - 1 - i] = max(sy[Ny - 1 - i], pml_strength * base)

    s2d = sx[:, None] + sy[None, :]

    # exp(-s) donne une décroissance lisse et stable.
    # Le facteur 0.025 règle l'intensité effective par pas de temps.
    damp = np.exp(-0.025 * s2d)

    damp_e[:, :] = damp
    damp_hx[:, :] = damp
    damp_hy[:, :] = damp

    return damp_e, damp_hx, damp_hy

damp_Ez, damp_Hx, damp_Hy = make_absorbing_masks()

def rebuild_coefficients():
    # Ici on garde la conductivité physique du titane dans Ez.
    # La frontière absorbante est traitée séparément par damp_Ez/Hx/Hy.
    sigma_total = sigma_e
    eps = eps0 * epsilon_r
    mu = mu0 * mu_r

    Ca = (1 - sigma_total * dt / (2 * eps)) / (1 + sigma_total * dt / (2 * eps))
    Cb = (dt / eps) / (1 + sigma_total * dt / (2 * eps))

    Db = dt / mu[:, :-1]
    Eb = dt / mu[:-1, :]

    return Ca, Cb, Db, Eb

rebuild_materials()
rebuild_skin_mask()
Ca, Cb, Db, Eb = rebuild_coefficients()

source_x = Nx // 5
source_y = Ny // 2
sigma_source = 28

y = np.arange(Ny)
gaussian_profile = np.exp(-((y - source_y) ** 2) / (2 * sigma_source ** 2))
gaussian_profile /= np.max(gaussian_profile)

material_display = np.zeros((Nx, Ny, 4))
skin_display = np.zeros((Nx, Ny, 4))
absorbed_display = np.zeros((Nx, Ny, 4))
transmitted_display = np.zeros((Nx, Ny, 4))

def update_material_display():
    material_display[:, :, :] = 0.0
    material_display[metal_mask] = [0, 0, 0, 0.90]

def update_skin_display():
    skin_display[:, :, :] = 0.0
    skin_display[skin_mask] = [1, 1, 0, 0.40]

def update_absorbed_display():
    absorbed_display[:, :, :] = 0.0
    local = absorbed_energy.copy()
    local[~skin_mask] = 0.0
    m = np.max(local)

    if m > 0:
        alpha = np.clip(local / m, 0, 0.95)
        absorbed_display[:, :, 0] = 1.0
        absorbed_display[:, :, 1] = 0.45
        absorbed_display[:, :, 2] = 0.0
        absorbed_display[:, :, 3] = alpha

def update_transmitted_display():
    transmitted_display[:, :, :] = 0.0
    local = transmitted_field.copy()
    local[:int(np.max(back_profile)) + 2, :] = 0.0

    # Ne pas afficher dans la PML droite : cela évite de confondre
    # onde absorbée et onde réfléchie.
    local[Nx - pml_thickness:, :] = 0.0

    m = np.max(np.abs(local))
    if m > 0:
        alpha = np.clip(4.0 * np.abs(local) / m, 0, 1.0)
        transmitted_display[:, :, 0] = 0.0
        transmitted_display[:, :, 1] = 1.0
        transmitted_display[:, :, 2] = 0.0
        transmitted_display[:, :, 3] = alpha

def reset_fields_before_next_pulse():
    Ez[:, :] = 0.0
    Hx[:, :] = 0.0
    Hy[:, :] = 0.0
    transmitted_field[:, :] = 0.0

update_material_display()
update_skin_display()

# Axes en micromètres pour une lecture physique directe.
x_um = np.arange(Nx) * dx * 1e6
y_um = np.arange(Ny) * dy * 1e6
extent_um = [0, (Nx - 1) * dx * 1e6, 0, (Ny - 1) * dy * 1e6]

fig, ax = plt.subplots(figsize=(10, 7))

im = ax.imshow(Ez.T, cmap="RdBu", origin="lower", vmin=-2, vmax=2, extent=extent_um, aspect="auto")

metal_im = ax.imshow(material_display.transpose(1, 0, 2), origin="lower", zorder=3, extent=extent_um, aspect="auto")
skin_im = ax.imshow(skin_display.transpose(1, 0, 2), origin="lower", zorder=4, extent=extent_um, aspect="auto")
absorbed_im = ax.imshow(absorbed_display.transpose(1, 0, 2), origin="lower", zorder=5, extent=extent_um, aspect="auto")
transmitted_im = ax.imshow(transmitted_display.transpose(1, 0, 2), origin="lower", zorder=6, extent=extent_um, aspect="auto")

plt.colorbar(im, ax=ax, label="Ez [V/m]")

legend_text = ax.text(
    0.20,
    0.20,
    "Noir = titane rugueux\nJaune = profondeur peau\nOrange = absorption\nVert vif = onde transmise\nAxes en µm\nBords gauche/droit = couches absorbantes",
    color="white",
    fontsize=9,
    weight="bold",
    bbox=dict(facecolor="black", alpha=0.7),
    zorder=10
)

text_info = ax.text(
    0.20,
    extent_um[3] - 2.45,
    "",
    color="yellow",
    fontsize=10,
    weight="bold",
    zorder=10
)

# lignes indiquant les zones absorbantes gauche et droite
ax.axvline(pml_thickness * dx * 1e6, color="lime", linestyle="--", linewidth=1.0, alpha=0.8)
ax.axvline((Nx - pml_thickness) * dx * 1e6, color="lime", linestyle="--", linewidth=1.0, alpha=0.8)

ax.set_title("Titane rugueux 1 µm - conditions absorbantes gauche/droite")
ax.set_xlabel("x [µm]")
ax.set_ylabel("y [µm]")

ablation_fraction = 0.04
max_ablation_per_pulse = 1
current_pulse = 0

def perform_ablation():
    local_energy = absorbed_energy.copy()
    local_energy[~skin_mask] = 0.0

    max_energy = np.max(local_energy)
    if max_energy <= 0:
        return 0

    threshold = ablation_fraction * max_energy
    removed = 0

    for j in range(Ny):
        idx = np.where(metal_mask[:, j])[0]
        if idx.size == 0:
            continue

        front = idx[0]
        zone = np.arange(front, min(front + visible_delta_cells, Nx))
        if zone.size == 0:
            continue

        values = local_energy[zone, j]
        if np.max(values) > threshold:
            x_remove = zone[np.argmax(values)]
            x_end = min(x_remove + max_ablation_per_pulse, Nx)
            metal_mask[x_remove:x_end, j] = False
            removed += x_end - x_remove

    return removed

# Coefficient Mur 1er ordre pour une frontière sortante.
# Cela évite le mur Ez=0 qui renvoyait l'onde vers la droite.
mur_x = (c0 * dt - dx) / (c0 * dt + dx)
mur_y = (c0 * dt - dy) / (c0 * dt + dy)

def apply_absorbing_boundaries(
    Ez_left_old, Ez_left1_old,
    Ez_right_old, Ez_right1_old,
    Ez_bottom_old, Ez_bottom1_old,
    Ez_top_old, Ez_top1_old
):
    # 1) Amortissement progressif dans les couches absorbantes.
    Ez[:, :] *= damp_Ez
    Hx[:, :] *= damp_Hx
    Hy[:, :] *= damp_Hy

    # 2) Condition sortante de Mur sur Ez.
    # Gauche : remplace Ez[0,:]=0, qui créait une réflexion artificielle.
    Ez[0, 1:-1] = Ez_left1_old[1:-1] + mur_x * (Ez[1, 1:-1] - Ez_left_old[1:-1])

    # Droite
    Ez[-1, 1:-1] = Ez_right1_old[1:-1] + mur_x * (Ez[-2, 1:-1] - Ez_right_old[1:-1])

    # Bas
    Ez[1:-1, 0] = Ez_bottom1_old[1:-1] + mur_y * (Ez[1:-1, 1] - Ez_bottom_old[1:-1])

    # Haut
    Ez[1:-1, -1] = Ez_top1_old[1:-1] + mur_y * (Ez[1:-1, -2] - Ez_top_old[1:-1])

    # Coins : moyenne simple des voisins sortants.
    Ez[0, 0] = 0.5 * (Ez[1, 0] + Ez[0, 1])
    Ez[0, -1] = 0.5 * (Ez[1, -1] + Ez[0, -2])
    Ez[-1, 0] = 0.5 * (Ez[-2, 0] + Ez[-1, 1])
    Ez[-1, -1] = 0.5 * (Ez[-2, -1] + Ez[-1, -2])

    # 3) Pour H, ne pas imposer zéro. On prolonge les valeurs voisines
    # afin d'éviter une discontinuité dure au bord.
    Hx[0, :] = Hx[1, :]
    Hx[-1, :] = Hx[-2, :]
    Hx[:, 0] = Hx[:, 1]
    Hx[:, -1] = Hx[:, -2]

    Hy[0, :] = Hy[1, :]
    Hy[-1, :] = Hy[-2, :]
    Hy[:, 0] = Hy[:, 1]
    Hy[:, -1] = Hy[:, -2]

def update(frame):
    global Ca, Cb, Db, Eb
    global current_pulse
    global transmitted_field

    pulse_phase = frame % pulse_spacing

    # Sauvegarde nécessaire pour la condition sortante de Mur.
    Ez_left_old = Ez[0, :].copy()
    Ez_left1_old = Ez[1, :].copy()
    Ez_right_old = Ez[-1, :].copy()
    Ez_right1_old = Ez[-2, :].copy()
    Ez_bottom_old = Ez[:, 0].copy()
    Ez_bottom1_old = Ez[:, 1].copy()
    Ez_top_old = Ez[:, -1].copy()
    Ez_top1_old = Ez[:, -2].copy()

    if pulse_phase < pulse_duration:
        t_local = pulse_phase * dt
        pulse = (
            pulse_amplitude
            * np.exp(-((t_local - 35 * dt) / tau) ** 2)
            * np.sin(2 * np.pi * f0 * t_local)
        )
        Ez[source_x, :] += pulse * gaussian_profile

    # Mise à jour des champs H
    Hx[:, :-1] -= Db * (Ez[:, 1:] - Ez[:, :-1]) / dy
    Hy[:-1, :] += Eb * (Ez[1:, :] - Ez[:-1, :]) / dx

    # Mise à jour du champ Ez
    curl_H = (
        (Hy[1:, 1:] - Hy[:-1, 1:]) / dx
        -
        (Hx[1:, 1:] - Hx[1:, :-1]) / dy
    )

    Ez[1:, 1:] = Ca[1:, 1:] * Ez[1:, 1:] + Cb[1:, 1:] * curl_H

    # Conditions absorbantes gauche/droite corrigées
    apply_absorbing_boundaries(
        Ez_left_old, Ez_left1_old,
        Ez_right_old, Ez_right1_old,
        Ez_bottom_old, Ez_bottom1_old,
        Ez_top_old, Ez_top1_old
    )

    absorbed_energy[skin_mask] += sigma_ti * Ez[skin_mask] ** 2 * dt

    transmitted_field *= 0.985
    right_side = np.zeros_like(Ez)
    right_cut = int(np.max(back_profile)) + 2
    right_side[right_cut:Nx - pml_thickness, :] = Ez[right_cut:Nx - pml_thickness, :]
    transmitted_field += 35.0 * right_side

    if pulse_phase == pulse_spacing - 1:
        removed = perform_ablation()

        rebuild_materials()
        rebuild_skin_mask()
        Ca, Cb, Db, Eb = rebuild_coefficients()

        update_material_display()
        update_skin_display()

        absorbed_energy[:, :] = 0.0
        reset_fields_before_next_pulse()

        current_pulse += 1
        print(f"Impulsion {current_pulse} : {removed} cellules ablatées")

    update_absorbed_display()
    update_transmitted_display()

    max_ez = np.max(np.abs(Ez[:Nx - pml_thickness, :]))
    if max_ez > 0:
        im.set_clim(-max(2, max_ez), max(2, max_ez))

    im.set_array(Ez.T)
    metal_im.set_data(material_display.transpose(1, 0, 2))
    skin_im.set_data(skin_display.transpose(1, 0, 2))
    absorbed_im.set_data(absorbed_display.transpose(1, 0, 2))
    transmitted_im.set_data(transmitted_display.transpose(1, 0, 2))

    remaining_cells = np.count_nonzero(metal_mask)
    ablated_cells = initial_metal_cells - remaining_cells

    rough_min_um = (np.min(front_profile) - ti_start) * dx * 1e6
    rough_max_um = (np.max(front_profile) - ti_start) * dx * 1e6
    rough_ptp_um = np.ptp(front_profile) * dx * 1e6

    text_info.set_text(
        f"Titane rugueux : épaisseur moyenne ≈ 1 µm\n"
        f"Interface avant : x = {np.min(front_profile)*dx*1e6:.2f} à {np.max(front_profile)*dx*1e6:.2f} µm\n"
        f"Rugosité crête-à-crête ≈ {rough_ptp_um:.2f} µm\n"
        f"Déviation interface = {rough_min_um:.2f} à {rough_max_um:.2f} µm\n"
        f"Impulsion = {current_pulse}\n"
        f"Cellules ablatées = {ablated_cells}\n"
        f"PML gauche finit à x = {pml_thickness*dx*1e6:.2f} µm\n"
        f"PML droite commence à x = {(Nx - pml_thickness)*dx*1e6:.2f} µm"
    )

    ax.set_title(f"Titane rugueux 1 µm - axes en µm - frame {frame}")

    return im, metal_im, skin_im, absorbed_im, transmitted_im, text_info, legend_text

ani = FuncAnimation(
    fig,
    update,
    frames=total_frames,
    interval=25,
    blit=False,
    cache_frame_data=False
)

plt.show()
