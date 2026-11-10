import numpy as np
import matplotlib.pyplot as plt
import customtkinter as ctk

def ket(n, alpha, N):
    cell = np.zeros((N, 1)); cell[n % N] = 1
    site = np.array([[1], [0]]) if alpha == "A" else np.array([[0], [1]])
    return np.kron(cell, site)

def Hamiltonian(N, t1, t2, boundary_condition="obc"):
    H = np.zeros((2*N, 2*N))
    for n in range(N):
        hopping_inside_each_cell = t1 * ket(n, "B", N) @ ket(n, "A", N).conj().T
        H += hopping_inside_each_cell + hopping_inside_each_cell.conj().T
    n_inter = N if boundary_condition == "pbc" else N - 1
    for n in range(n_inter):
        hopping_between_neighbouring_cells = t2 * ket(n+1, "A", N) @ ket(n, "B", N).conj().T
        H += hopping_between_neighbouring_cells + hopping_between_neighbouring_cells.conj().T
    return H

def eigenvalue_solver(Matrix):
    eigenvalues, eigenvectors = np.linalg.eigh(Matrix)
    return eigenvalues, eigenvectors

def Numerical_energy_spectrum(N, t1, t2, boundary_condition): return eigenvalue_solver(Hamiltonian(N, t1, t2, boundary_condition))[0]

def Analytical_energy_spectrum(N, t1, t2):
    k = 2*np.pi*np.arange(N)/N
    E = np.abs(t1 + t2*np.exp(1j*k))
    return np.sort(np.concatenate([-E, E]))

def Hermitian_checker(Matrix): return np.allclose(Matrix, Matrix.conj().T)

def chiral_operator(N): return np.diag(np.tile([1, -1], N))

def has_chiral_symmetry(H):
    G = chiral_operator(H.shape[0] // 2)
    return np.allclose(G @ H @ G, -H)

def add_staggered_potential(H, m): return H + m * chiral_operator(H.shape[0] // 2)


def spectrum_error(N, t1, t2, tol=1e-10):
    max_error = np.max(np.abs(Analytical_energy_spectrum(N, t1, t2) - Numerical_energy_spectrum(N, t1, t2, "pbc")))
    return max_error, max_error < tol

def dimer_limits_test(N=20, t=1.0):
    E1 = Numerical_energy_spectrum(N, t, 0.0, "obc")
    E2 = Numerical_energy_spectrum(N, 0.0, t, "obc")
    E3 = Numerical_energy_spectrum(N, 0.0, t, "pbc")
    test1 = np.allclose(np.abs(E1), t)
    test2 = np.sum(np.isclose(E2, 0)) == 2 and np.sum(np.isclose(np.abs(E2), t)) == 2*N - 2
    test3 = np.allclose(np.abs(E3), t)
    return test1 and test2 and test3

def winding_number(t1, t2, n_k=1001):
    k = np.linspace(0, 2*np.pi, n_k)
    h = t1 + t2*np.exp(1j*k)
    dlnh = np.log(h[1:] / h[:-1])
    return (np.sum(dlnh) / (2*np.pi*1j)).real

def test_winding_number(): return np.isclose(winding_number(0.5, 1.0), 1) and np.isclose(winding_number(1.5, 1.0), 0)


def edge_states(N, t1, t2):
    E, psi = eigenvalue_solver(Hamiltonian(N, t1, t2, "obc"))
    pair = psi[:, np.argsort(np.abs(E))[:2]]          # the two states closest to E = 0
    M = pair[0::2, :].conj().T @ pair[0::2, :]        # 2x2 matrix of weights on the A sites
    weights, c = np.linalg.eigh(M)
    left = pair @ c[:, 1]                             # combination with the most weight on A
    right = pair @ c[:, 0]                            # the other one: most weight on B
    return left, right


def edge_states_per_end(N, t1, t2):
    E = Numerical_energy_spectrum(N, t1, t2, "obc")
    count = 0
    for i in range(len(E)):
        if np.abs(E[i]) < 0.5*np.abs(t1 - t2):
            count += 1
    return count / 2

def bulk_boundary_correspondence(N, t1, t2):
    nu = round(winding_number(t1, t2))
    n_edge = edge_states_per_end(N, t1, t2)
    return nu, n_edge, nu == n_edge

def ask_parameters():
    """Ask for N, t1, t2 and the boundary condition, then return them.

    N must be a whole number from 10 to 100 (the box starts at 20).
    t1 must be from 0.0 to 2.0, and t2 from above 0.0 up to 2.0 (t1/t2 needs t2 > 0).
    The boundary condition must be "obc" or "pbc".
    """
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")

    app = ctk.CTk()
    app.title("SSH chain")
    app.configure(fg_color="#16181d")
    chosen = {}

    header = ctk.CTkFrame(app, fg_color="#1F6AA5", corner_radius=0, height=96)
    header.pack(fill="x")
    header.pack_propagate(False)
    ctk.CTkLabel(header, text="SSH chain", text_color="white",
                 font=ctk.CTkFont(size=26, weight="bold")).pack(anchor="w", padx=28, pady=(20, 0))
    ctk.CTkLabel(header, text="Checks print in the terminal, then the plots open", text_color="#D6E9F8",
                 font=ctk.CTkFont(size=13)).pack(anchor="w", padx=28)

    card = ctk.CTkFrame(app, corner_radius=16, fg_color="#22262e")
    card.pack(fill="x", padx=18, pady=18)

    def add_field(title, hint, default):
        ctk.CTkLabel(card, text=title, anchor="w",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(fill="x", padx=22, pady=(14, 0))
        entry = ctk.CTkEntry(card, height=38, corner_radius=8)
        entry.insert(0, default)
        entry.pack(fill="x", padx=22, pady=(6, 0))
        ctk.CTkLabel(card, text=hint, anchor="w", text_color="#8B9BB4",
                     font=ctk.CTkFont(size=12)).pack(fill="x", padx=22, pady=(3, 0))
        return entry

    n_entry = add_field("Unit cells   N", "Whole number from 10 to 100", "20")
    t1_entry = add_field("Intracell hopping   t\u2081", "Number from 0.0 to 2.0", "0.4")
    t2_entry = add_field("Intercell hopping   t\u2082", "Number above 0.0, up to 2.0", "1.0")

    ctk.CTkLabel(card, text="Boundary condition", anchor="w",
                 font=ctk.CTkFont(size=14, weight="bold")).pack(fill="x", padx=22, pady=(14, 0))
    boundary = ctk.CTkSegmentedButton(card, values=["obc", "pbc"], height=36,
                                      font=ctk.CTkFont(size=14))
    boundary.set("obc")
    boundary.pack(fill="x", padx=22, pady=(6, 0))
    ctk.CTkLabel(card, text="obc   open ends          pbc   periodic ring", anchor="w",
                 text_color="#8B9BB4", font=ctk.CTkFont(size=12)).pack(fill="x", padx=22, pady=(3, 0))

    message = ctk.CTkLabel(card, text="", text_color="#FF6B6B", height=32, wraplength=360,
                           font=ctk.CTkFont(size=13))
    message.pack(fill="x", padx=22, pady=(8, 0))

    def submit():
        message.configure(text="")
        try:
            N = float(n_entry.get().strip())
            if not N.is_integer():
                raise ValueError
            N = int(N)
        except ValueError:
            message.configure(text="N must be a whole number from 10 to 100.")
            return
        if not 10 <= N <= 100:
            message.configure(text="N must be from 10 to 100.")
            return

        try:
            t1 = float(t1_entry.get().strip())
        except ValueError:
            message.configure(text="t\u2081 must be a number from 0.0 to 2.0.")
            return
        if not 0.0 <= t1 <= 2.0:
            message.configure(text="t\u2081 must be from 0.0 to 2.0.")
            return

        try:
            t2 = float(t2_entry.get().strip())
        except ValueError:
            message.configure(text="t\u2082 must be a number above 0.0, up to 2.0.")
            return
        if not 0.0 < t2 <= 2.0:
            message.configure(text="t\u2082 must be above 0.0 and at most 2.0.")
            return

        boundary_condition = boundary.get().strip().lower()
        if boundary_condition not in ("obc", "pbc"):
            message.configure(text='Boundary condition must be "obc" or "pbc".')
            return

        chosen["values"] = (N, t1, t2, boundary_condition)
        app.destroy()

    ctk.CTkButton(card, text="Run checks and plot", height=44, corner_radius=10, command=submit,
                  font=ctk.CTkFont(size=15, weight="bold")).pack(fill="x", padx=22, pady=(4, 18))

    app.bind("<Return>", lambda event: submit())
    app.protocol("WM_DELETE_WINDOW", app.destroy)
    app.update_idletasks()
    width, height = max(420, app.winfo_reqwidth()), app.winfo_reqheight()
    x = max((app.winfo_screenwidth() - width) // 2, 0)
    y = max((app.winfo_screenheight() - height) // 2, 0)
    app.geometry(f"{width}x{height}+{x}+{y}")
    app.resizable(False, False)
    app.mainloop()

    if "values" not in chosen:
        raise SystemExit
    return chosen["values"]

def print_summary(N, t1, t2, boundary_condition):

    def yn(flag):
        return "yes" if flag else "no"

    def show(title, headers, rows):
        print(f"\n{title}", flush=True)
        rows = [tuple(row) for row in rows]
        widths = [max(len(str(cell)) for cell in col) for col in zip(*([headers] + rows))]
        line = lambda row: "  ".join(str(cell).ljust(w) for cell, w in zip(row, widths))
        print(line(headers), flush=True)
        print("  ".join("-" * w for w in widths), flush=True)
        for row in rows:
            print(line(row), flush=True)

    print("\nSSH summary", flush=True)
    print(f"N = {N},  t1 = {t1:g},  t2 = {t2:g},  boundary = {boundary_condition}", flush=True)
    if not 0 < t1 < t2:
        print("Edge-state plots skipped: t1 is not between 0 and t2.", flush=True)

    # ---------- Hermitian and chiral symmetry, OBC and PBC ----------
    hoppings = [(0.0, 1.0), (0.4, 1.0), (1.0, 1.0), (1.6, 1.0), (t1, t2)]
    seen = []
    for a, b in hoppings:
        key = (round(a, 10), round(b, 10))
        if key not in seen:
            seen.append(key)
    symmetry = []
    for a, b in seen:
        for bc in ("obc", "pbc"):
            H = Hamiltonian(N, a, b, bc)
            symmetry.append((bc, f"{a:g}", f"{b:g}", yn(Hermitian_checker(H)), yn(has_chiral_symmetry(H))))
    show("Hermitian and chiral symmetry", ("bc", "t1", "t2", "Hermitian", "chiral"), symmetry)

    # ---------- Spectrum error, and the largest one ----------
    cases = [(n, a, 1.0) for n in (10, 20, 50, 100) for a in (0.4, 1.0, 1.6)]
    cases.append((N, t1, t2))
    unique, spectrum = [], []
    largest = 0.0
    for n, a, b in cases:
        key = (n, round(a, 10), round(b, 10))
        if key in unique:
            continue
        unique.append(key)
        err, ok = spectrum_error(n, a, b)
        largest = max(largest, err)
        spectrum.append((n, f"{a:g}", f"{b:g}", f"{err:.3e}", yn(ok)))
    show("Spectrum error (numerical PBC against the analytic spectrum)",
         ("N", "t1", "t2", "max error", "below 1e-10"), spectrum)
    print(f"Largest spectrum error: {largest:.3e}", flush=True)

    # ---------- Dimer limits, OBC and PBC ----------
    t = 1.0
    E1 = Numerical_energy_spectrum(N, t, 0.0, "obc")
    E2 = Numerical_energy_spectrum(N, 0.0, t, "obc")
    E3 = Numerical_energy_spectrum(N, 0.0, t, "pbc")
    obc_intra = np.allclose(np.abs(E1), t)
    obc_inter = np.sum(np.isclose(E2, 0)) == 2 and np.sum(np.isclose(np.abs(E2), t)) == 2*N - 2
    pbc_inter = np.allclose(np.abs(E3), t)
    show(f"Dimer limits at N = {N}, t = {t:g}",
         ("case", "boundary", "pass"),
         (("t1 = t, t2 = 0, all |E| = t", "obc", yn(obc_intra)),
          ("t1 = 0, t2 = t, two zero modes", "obc", yn(obc_inter)),
          ("t1 = 0, t2 = t, all |E| = t", "pbc", yn(pbc_inter)),
          ("dimer_limits_test()", "obc and pbc", yn(dimer_limits_test(N, t)))))

    # ---------- Bulk-boundary correspondence on both sides of t1/t2 = 1 ----------
    bbc = []
    for a in (0.2, 0.4, 0.6, 0.8, 1.2, 1.4, 1.6, 1.8):
        nu, n_edge, agree = bulk_boundary_correspondence(100, a, 1.0)
        bbc.append((f"{a:g}", "1", nu, f"{n_edge:g}", yn(agree)))
    show("Bulk-boundary correspondence, N = 100, t2 = 1 (away from 0.95–1.05)",
         ("t1", "t2", "winding", "edge states per end", "agree"), bbc)

    # ---------- Weight of each edge state on the wrong sublattice ----------
    weights = []
    points = [(N, t1, t2)] if 0 < t1 < t2 else []
    if not points or abs(t1 / t2 - 0.4) > 1e-9:
        points.append((N, 0.4 * t2, t2))
    for n, a, b in points:
        left, right = edge_states(n, a, b)
        on_B = np.sum(np.abs(left[1::2])**2)     # left edge state lives on A
        on_A = np.sum(np.abs(right[0::2])**2)    # right edge state lives on B
        weights.append((n, f"{a:g}", f"{b:g}", f"{on_B:.3e}", f"{on_A:.3e}"))
    show("Edge-state weight on the wrong sublattice (expect about 1e-24)",
         ("N", "t1", "t2", "left on B", "right on A"), weights)

    # ---------- Decay length, same ratios the plot uses ----------
    decay = []
    for a in np.arange(0.1, 0.95, 0.1) * t2:
        left, _ = edge_states(100, a, t2)
        amp_A = np.abs(left[0::2])
        n = np.arange(1, 101)
        keep = (amp_A > 1e-10) & (n <= 50)
        slope, _ = np.polyfit(n[keep], np.log(amp_A[keep]), 1)
        decay.append((f"{a/t2:.1f}", f"{-1/slope:.4f}", f"{1/np.log(t2/a):.4f}",
                      f"{amp_A[0]**2:.4f}", f"{1 - (a/t2)**2:.4f}"))
    show("Decay length of the left edge state (OBC, N = 100)",
         ("t1/t2", "xi fit", "xi theory", "|a_1|^2", "theory"), decay)

    # ---------- Edge-state splitting ----------
    if 0 < t1 < t2:
        N_list = np.arange(10, 31)
        theory = 2*(t2**2 - t1**2)/t2 * (t1/t2)**N_list
        N_list, theory = N_list[theory > 1e-13], theory[theory > 1e-13]
        if len(N_list) >= 2:
            splitting = []
            for N_i in N_list:
                E_i = Numerical_energy_spectrum(int(N_i), t1, t2, "obc")
                splitting.append(E_i[int(N_i)] - E_i[int(N_i) - 1])
            slope, _ = np.polyfit(N_list, np.log(splitting), 1)
            show("Edge-state splitting against N",
                 ("fitted slope", "theory ln(t1/t2)"),
                 ((f"{slope:.4f}", f"{np.log(t1/t2):.4f}"),))
        else:
            print("\nEdge-state splitting skipped: below rounding error for N >= 10.", flush=True)
    else:
        print("\nEdge-state splitting skipped: needs 0 < t1 < t2.", flush=True)

    print("\nWinding-number test: " + yn(test_winding_number()), flush=True)

# ---------- Parameters from the user interface ----------
N, t1, t2, boundary_condition = ask_parameters()
print_summary(N, t1, t2, boundary_condition)
topological = 0 < t1 < t2                 # edge-state plots only make sense here

ratios = np.linspace(0, 2, 500)            # t1/t2 values for the sweeps (brief: t from 0.0 to 2.0)

H = Hamiltonian(N, t1, t2, boundary_condition)
E, psi = eigenvalue_solver(H)
sites = np.arange(1, 2*N + 1)


# ---------- Energy spectrum ----------
state_index = np.arange(1, 2*N + 1)
plt.figure(figsize=(6, 4))
plt.plot(state_index[:N], E[:N], "o", color="tab:blue", label="Filled (below $E_F$)")
plt.plot(state_index[N:], E[N:], "o", mfc="none", color="tab:blue", label="Empty (above $E_F$)")
plt.axhline(0, color="r", linestyle="--", label="$E = 0$ (Fermi energy)")
plt.xlabel("State index")
plt.ylabel("Energy $E$")
plt.title(f"{boundary_condition.upper()}, $N={N}$, $t_1={t1}$, $t_2={t2}$")
plt.legend()
plt.tight_layout()
plt.show()


# ---------- Spectrum in the trivial phase, for contrast ----------
t1_triv, t2_triv = 1.6, 1.0
E_triv = Numerical_energy_spectrum(N, t1_triv, t2_triv, boundary_condition)
plt.figure(figsize=(6, 4))
plt.plot(state_index[:N], E_triv[:N], "o", color="tab:blue", label="Filled (below $E_F$)")
plt.plot(state_index[N:], E_triv[N:], "o", mfc="none", color="tab:blue", label="Empty (above $E_F$)")
plt.axhline(0, color="r", linestyle="--", label="$E = 0$ (Fermi energy)")
plt.xlabel("State index")
plt.ylabel("Energy $E$")
plt.title(f"Trivial phase, {boundary_condition.upper()}, $N={N}$, $t_1={t1_triv}$, $t_2={t2_triv}$")
plt.legend()
plt.tight_layout()
plt.show()


# ---------- Wavefunctions of the two states closest to zero energy ----------
closest = np.argsort(np.abs(E))[:2]        # indices of the two states nearest E = 0

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
for ax, i in zip(axes, closest):
    ax.bar(sites, np.abs(psi[:, i])**2, color="k")
    ax.set_title(f"$E = {E[i]:.2e}$")
    ax.set_xlabel("Site index $i$")
axes[0].set_ylabel(r"$|\psi_i|^2$")
fig.suptitle(f"{boundary_condition.upper()}, $N={N}$, $t_1={t1}$, $t_2={t2}$")
fig.tight_layout()
plt.show()


# ---------- Phase diagram: bulk gap against t1/t2 (PBC) ----------
N_pbc = 50                                 # even, so k = pi is sampled and the gap can close
gap = [2*np.min(np.abs(Numerical_energy_spectrum(N_pbc, r*t2, t2, "pbc"))) for r in ratios]

plt.figure(figsize=(6, 4))
plt.plot(ratios, gap, "k", label="Numerical (PBC)")
plt.plot(ratios, 2*np.abs(ratios - 1)*t2, "r--", label=r"$2|t_1 - t_2|$")
plt.axvline(1, color="grey", linestyle="-.", linewidth=0.5)
plt.xlabel("$t_1/t_2$")
plt.ylabel("Energy gap")
plt.legend()
plt.tight_layout()
plt.show()

# ---------- Phase transition: OBC spectrum and winding number against t1/t2 ----------
spectra = np.array([Numerical_energy_spectrum(N, r*t2, t2, "obc") for r in ratios])
winding = [winding_number(r*t2, t2) for r in ratios]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
ax1.plot(ratios, spectra, color="k", linewidth=0.5)
ax1.set_ylabel("Energy $E$")
ax1.set_title(f"OBC, $N={N}$")
ax2.plot(ratios, winding, "k")
ax2.set_ylabel(r"Winding number $\nu$")
ax2.set_yticks([0, 1])
ax2.set_xlabel("$t_1/t_2$")
for ax in (ax1, ax2):
    ax.axvline(1, color="grey", linestyle="-.", linewidth=0.5)
fig.tight_layout()
plt.show()


# ---------- Edge states resolved by sublattice ----------
if topological:
    combos = edge_states(N, t1, t2)              # (left, right), always OBC

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, phi, end in zip(axes, combos, ["Left", "Right"]):
        p = np.abs(phi)**2
        ax.bar(sites[0::2], p[0::2], color="tab:orange", label="Sublattice A")
        ax.bar(sites[1::2], p[1::2], color="tab:blue", label="Sublattice B")
        ax.set_title(f"{end} edge state")
        ax.set_xlabel("Site index $i$")
    axes[0].set_ylabel(r"$|\psi_i|^2$")
    axes[0].legend()
    fig.suptitle(f"OBC, $N={N}$, $t_1={t1}$, $t_2={t2}$")
    fig.tight_layout()
    plt.show()


# ---------- Breaking chiral symmetry ----------
if topological:
    m_list = np.linspace(0, 0.5, 51)
    H0 = Hamiltonian(N, t1, t2, "obc")
    edge_E = []
    for m in m_list:
        E_m = eigenvalue_solver(add_staggered_potential(H0, m))[0]
        edge_E.append(np.sort(E_m[np.argsort(np.abs(E_m))[:2]]))   # the two states closest to 0
    edge_E = np.array(edge_E)

    plt.figure(figsize=(6, 4))
    plt.plot(m_list, edge_E[:, 1], "o", color="tab:orange", label="Left edge state (A)")
    plt.plot(m_list, edge_E[:, 0], "o", color="tab:blue", label="Right edge state (B)")
    plt.plot(m_list, m_list, "k--", linewidth=0.8, label=r"$\pm m$")
    plt.plot(m_list, -m_list, "k--", linewidth=0.8)
    plt.axhline(0, color="grey", linewidth=0.5)
    plt.xlabel("Staggered potential $m$")
    plt.ylabel("Edge-state energy $E$")
    plt.title(f"OBC, $N={N}$, $t_1={t1}$, $t_2={t2}$")
    plt.legend()
    plt.tight_layout()
    plt.show()


# ---------- Edge-state splitting against N ----------
if topological:
    N_list = np.arange(10, 31)
    theory = 2*(t2**2 - t1**2)/t2 * (t1/t2)**N_list
    N_list, theory = N_list[theory > 1e-13], theory[theory > 1e-13]     # stay above the rounding floor

    if len(N_list) >= 2:                       # need at least two points for a fit
        splitting = []
        for N_i in N_list:
            E_i = Numerical_energy_spectrum(N_i, t1, t2, "obc")
            splitting.append(E_i[N_i] - E_i[N_i - 1])      # gap between the two middle states
        splitting = np.array(splitting)

        plt.figure(figsize=(6, 4))
        plt.semilogy(N_list, splitting, "o", label="Numerical (OBC)")
        plt.semilogy(N_list, theory, "r--", label=r"$2\frac{t_2^2 - t_1^2}{t_2}\left(\frac{t_1}{t_2}\right)^N$")
        plt.xlabel("Number of unit cells $N$")
        plt.ylabel(r"Edge-state splitting $\Delta E$")
        plt.title(f"$t_1={t1}$, $t_2={t2}$")
        plt.legend()
        plt.tight_layout()
        plt.show()
    else:
        print("Splitting plot skipped: the splitting is below rounding error for N >= 10.")


# ---------- Decay length of the left edge state ----------
N_xi = 100                                     # long chain, so N >> xi even near t1 = t2
t1_list = np.arange(0.1, 0.95, 0.1) * t2       # t1/t2 from 0.1 to 0.9: topological phase only
xi_fit, xi_theory = [], []

for t1_i in t1_list:
    left, right = edge_states(N_xi, t1_i, t2)
    amp_A = np.abs(left[0::2])                     # |a_n| on the A sites
    n = np.arange(1, N_xi + 1)
    keep = (amp_A > 1e-10) & (n <= N_xi//2)        # left half, above the rounding floor
    slope, _ = np.polyfit(n[keep], np.log(amp_A[keep]), 1)
    xi_fit.append(-1/slope)
    xi_theory.append(1/np.log(t2/t1_i))

ratio_fine = np.linspace(0.05, 0.95, 200)
plt.figure(figsize=(6, 4))
plt.plot(t1_list/t2, xi_fit, "o", label="Fit (OBC, $N=100$)")
plt.plot(ratio_fine, 1/np.log(1/ratio_fine), "r--", label=r"$\xi = 1/\ln(t_2/t_1)$")
plt.xlabel("$t_1/t_2$")
plt.ylabel(r"Decay length $\xi$ (unit cells)")
plt.legend()
plt.tight_layout()
plt.show()


# ---------- Disorder: symmetry-keeping vs symmetry-breaking ----------
if topological:
    H0 = Hamiltonian(N, t1, t2, "obc")
    rng = np.random.default_rng(1)                 # fixed seed, so the plot is reproducible
    W_list = np.linspace(0, 0.5*(t2 - t1), 16)     # disorder strength, kept well below the gap t2 - t1
    n_samples = 50                                 # random chains per disorder strength
    mask = (H0 != 0)                               # where the A-B bonds are

    hop_edge, site_edge = [], []
    for W in W_list:
        hop_vals, site_vals = [], []
        for _ in range(n_samples):
            R = np.triu(rng.uniform(-W, W, H0.shape) * mask)
            H_hop = H0 + R + R.T                                      # random bonds: chiral symmetry kept
            H_site = H0 + np.diag(rng.uniform(-W, W, 2*N))           # random on-site: chiral symmetry broken
            hop_vals.append(np.min(np.abs(eigenvalue_solver(H_hop)[0])))
            site_vals.append(np.min(np.abs(eigenvalue_solver(H_site)[0])))
        hop_edge.append(np.mean(hop_vals))
        site_edge.append(np.mean(site_vals))

    plt.figure(figsize=(6, 4))
    plt.semilogy(W_list[1:], hop_edge[1:], "o-", label="Random hoppings (chiral symmetry kept)")
    plt.semilogy(W_list[1:], site_edge[1:], "s-", label="Random on-site energies (chiral symmetry broken)")
    plt.xlabel("Disorder strength $W$")
    plt.ylabel(r"Mean edge-state energy $|E|$")
    plt.title(f"OBC, $N={N}$, $t_1={t1}$, $t_2={t2}$, {n_samples} samples")
    plt.legend()
    plt.tight_layout()
    plt.show()
